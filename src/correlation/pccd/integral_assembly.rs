//! Assembling pCCD's integrals from a four-index block source.
//!
//! Both integral backends want the same objects out of blocks with the same
//! index convention and differ only in how a block is produced. That difference
//! is a closure; everything else lives here once.
//!
//! # Physicist objects from chemist blocks
//!
//! QuAcK's `ERI(p,q,r,s)` is `<pq|rs>` in **physicist** notation -- settled by
//! its own Fock build, `H(mu,nu) += P(la,si) ERI(mu,la,nu,si)`, which is
//! `J = P(la,si)(mu nu|la si)` in chemists' notation. Behemoth's block
//! transforms return **chemists'** integrals. With `<pq|rs> = (pr|qs)`:
//!
//! ```text
//! gppqq(p,q)   = <pp|qq> = (pq|pq)     from block(P,Q,P,Q)[p,q,p,q]
//! gpqpq(p,q)   = <pq|pq> = (pp|qq)     from block(P,P,Q,Q)[p,p,q,q]
//! pair_hop(u,t,p) = <up|tp> = (ut|pp)  from block(all,all,P,P)[u,t,p,p]
//! pair_open(u,t,p) = <ut|pp> = (up|tp) from block(all,P,all,P)[u,p,t,p]
//! ```
//!
//! # Why the space is chunked
//!
//! A full `(all,all,all,all)` block is `N^4` for the `N^2` and `N^3` numbers
//! wanted, which is what forces QuAcK to allocate the whole MO tensor. Taking
//! one orbital at a time fixes the memory but not the work: under density
//! fitting each such call rebuilds the whole factor block.
//!
//! Chunking fixes both. For chunk `k` the two `N x N` matrices cost `(N/k)^2`
//! calls of `k^4` elements -- `N^2 k^2` elements and `2 N^2` factor rows,
//! **independent of `k`**. The two `N^3` tensors cost `N/k` calls of `N^2 k^2`,
//! so `N^3 k` elements. The chunk width trades call count against transient
//! size only.

use std::ops::Range;

use anyhow::Result;
use ndarray::{Array2, Array3, Array4};

use super::integral_set::PccdIntegralSet;

/// Default chunk width.
pub(super) const DEFAULT_CHUNK: usize = 16;

/// Three-index integrals the orbital gradient needs. Stage 3 only.
#[derive(Clone, Debug)]
pub struct PccdGradientIntegrals {
    /// `<up|tp>`, indexed `[u, t, p]`.
    pub pair_hop: Array3<f64>,
    /// `<ut|pp>`, indexed `[u, t, p]`.
    pub pair_open: Array3<f64>,
}

/// Iterates the tiles of an index range.
fn tiles(range: &Range<usize>, chunk: usize) -> Vec<(usize, Range<usize>)> {
    let width = chunk.clamp(1, range.len().max(1));
    let mut result = Vec::new();
    let mut offset = 0usize;
    while offset < range.len() {
        let this = width.min(range.len() - offset);
        result.push((offset, (range.start + offset)..(range.start + offset + this)));
        offset += this;
    }
    result
}

/// Builds `gppqq` and `gpqpq` over the active window.
pub(super) fn assemble_pair_matrices<F>(
    active: Range<usize>,
    occupied: usize,
    one_electron: Array2<f64>,
    chunk: usize,
    mut block: F,
) -> Result<PccdIntegralSet>
where
    F: FnMut(Range<usize>, Range<usize>, Range<usize>, Range<usize>) -> Result<Array4<f64>>,
{
    let n = active.len();
    let mut gppqq = Array2::<f64>::zeros((n, n));
    let mut gpqpq = Array2::<f64>::zeros((n, n));

    let layout = tiles(&active, chunk);
    for (first_offset, first) in &layout {
        for (second_offset, second) in &layout {
            // <pp|qq> = (pq|pq)
            let exchange = block(
                first.clone(),
                second.clone(),
                first.clone(),
                second.clone(),
            )?;
            // <pq|pq> = (pp|qq)
            let coulomb = block(
                first.clone(),
                first.clone(),
                second.clone(),
                second.clone(),
            )?;
            for p in 0..first.len() {
                for q in 0..second.len() {
                    gppqq[(first_offset + p, second_offset + q)] = exchange[(p, q, p, q)];
                    gpqpq[(first_offset + p, second_offset + q)] = coulomb[(p, p, q, q)];
                }
            }
        }
    }

    let set = PccdIntegralSet {
        one_electron,
        gppqq,
        gpqpq,
        occupied,
    };
    set.validate()?;
    Ok(set)
}

/// Builds the two three-index tensors the orbital gradient contracts.
pub(super) fn assemble_gradient_integrals<F>(
    active: Range<usize>,
    chunk: usize,
    mut block: F,
) -> Result<PccdGradientIntegrals>
where
    F: FnMut(Range<usize>, Range<usize>, Range<usize>, Range<usize>) -> Result<Array4<f64>>,
{
    let n = active.len();
    let mut pair_hop = Array3::<f64>::zeros((n, n, n));
    let mut pair_open = Array3::<f64>::zeros((n, n, n));

    for (offset, tile) in tiles(&active, chunk) {
        // <up|tp> = (ut|pp)
        let hop = block(active.clone(), active.clone(), tile.clone(), tile.clone())?;
        // <ut|pp> = (up|tp)
        let open = block(active.clone(), tile.clone(), active.clone(), tile.clone())?;
        for u in 0..n {
            for t in 0..n {
                for p in 0..tile.len() {
                    pair_hop[(u, t, offset + p)] = hop[(u, t, p, p)];
                    pair_open[(u, t, offset + p)] = open[(u, p, t, p)];
                }
            }
        }
    }

    Ok(PccdGradientIntegrals {
        pair_hop,
        pair_open,
    })
}
