//! Two-step pivoted Cholesky of the AO integrals (Aquilante/Folkestad; the
//! CFOUR implementation of Zhang, Gauss et al., arXiv:2609.00306 Sec. 3, Fig. 2).
//!
//! Step 1 only chooses the pivot pairs (the "Cholesky basis"). Starting from
//! the diagonal `D_p = (p|p)`, it repeatedly takes the pairs within a factor
//! `SPAN` of the current largest diagonal, computes their integral columns
//! against the still-significant rows, and runs Cholesky updates on that block,
//! stopping when the largest remaining diagonal is below `tau`. Only the rows
//! whose diagonal is still at least `tau` are ever carried (diagonals only
//! decrease), so the working set shrinks as it goes.
//!
//! Step 2 is density fitting with the pivot pairs as the auxiliary basis:
//!
//! ```text
//! L = A M^-T,   A[p, P] = (p|P),   M M^T = S,   S[P, Q] = (P|Q)
//! ```
//!
//! -- the operation RI whitening performs, but done here with a plain LAPACK
//! Cholesky of the pivot block (`dpotrf`) and a triangular solve (`dtrsm`).
//! The RI metric factorisation is deliberately not reused: it drops modes
//! whose scaled eigenvalue is below 1e-10 of the largest, which is right for
//! an auxiliary basis and wrong here -- the pivot block is positive definite
//! by construction (every pivot had a residual of at least `tau`), and
//! dropping its small modes broke the error bound at tau = 1e-8 (3.0e-8 on
//! water/cc-pVDZ). The result is the
//! same factor type as [`super::full_pivoted`] and satisfies the same bound
//! (every integral within `tau`), but never holds the `N_pair^2` supermatrix:
//! memory is the vectors plus one `|rows| x |block|` panel.
//!
//! Columns come from an [`IntegralColumns`] source: the packed exact integrals
//! today (validation and moderate sizes), shell quartets on the fly later.

use anyhow::{ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;

use super::factors::CholeskyFactors;
use crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed;
use std::os::raw::{c_char, c_int};
use crate::molecule_integrals::PackedAoEri;

extern "C" {
    fn dpotrf_(uplo: *const c_char, n: *const c_int, a: *mut f64, lda: *const c_int, info: *mut c_int);
    fn dtrsm_(
        side: *const c_char,
        uplo: *const c_char,
        transa: *const c_char,
        diag: *const c_char,
        m: *const c_int,
        n: *const c_int,
        alpha: *const f64,
        a: *const f64,
        lda: *const c_int,
        b: *mut f64,
        ldb: *const c_int,
    );
}

/// Candidates within this factor of the largest diagonal join a block
/// (MOLCAS/eT use about 1e-2).
const SPAN: f64 = 1.0e-2;
/// Largest number of pivots evaluated per block.
const MAX_BLOCK: usize = 100;

/// Where integral columns come from.
pub trait IntegralColumns: Sync {
    fn number_of_aos(&self) -> usize;
    /// `(p|p)` for every canonical pair.
    fn diagonal(&self) -> Vec<f64>;
    /// `(p|q)` for canonical pairs `p`, `q`.
    fn element(&self, p: usize, q: usize) -> f64;
    /// `(p|q)` for every canonical pair `p`: one column of the supermatrix.
    /// Sources that compute integrals on the fly override this, since they
    /// produce whole shell-pair columns at once.
    fn column(&self, q: usize) -> Vec<f64> {
        let n = self.number_of_aos();
        (0..n * (n + 1) / 2).map(|p| self.element(p, q)).collect()
    }
    /// Called before a parallel region that will ask for these columns, so
    /// an on-the-fly source can compute them (in parallel itself) up front
    /// rather than inside the region.
    fn prefetch(&self, _pairs: &[usize]) {}
    /// No more columns will be asked for; drop any cache.
    fn release(&self) {}
}

impl IntegralColumns for PackedAoEri {
    fn number_of_aos(&self) -> usize {
        PackedAoEri::number_of_aos(self)
    }
    fn diagonal(&self) -> Vec<f64> {
        let n = PackedAoEri::number_of_aos(self);
        (0..n * (n + 1) / 2).map(|p| self.pair_row(p)[p]).collect()
    }
    fn element(&self, p: usize, q: usize) -> f64 {
        if p >= q { self.pair_row(p)[q] } else { self.pair_row(q)[p] }
    }
}

/// Step 1: the pivot pairs.
///
/// The step-1 vectors live in one contiguous `k x rows` buffer, so updating a
/// block of candidate columns by every earlier vector is a single product
/// `G = A - L_cand^T L` (it was a scalar triple loop over separately stored
/// vectors: 27 s of a 27 s naphthalene/cc-pVDZ decomposition at 1e-8).
fn select_pivots(source: &dyn IntegralColumns, threshold: f64) -> Vec<usize> {
    let mut diagonal = source.diagonal();
    let n_pair = diagonal.len();
    // Rows still significant, and where each pair sits among them.
    let mut rows: Vec<usize> = (0..n_pair).filter(|&p| diagonal[p] >= threshold).collect();
    let mut position = vec![usize::MAX; n_pair];
    for (i, &p) in rows.iter().enumerate() {
        position[p] = i;
    }
    // vectors[k * rows.len() + i]
    let mut vectors: Vec<f64> = Vec::new();
    let mut n_vectors = 0usize;
    let mut pivots = Vec::new();
    loop {
        let largest = rows.iter().map(|&p| diagonal[p]).fold(0.0_f64, f64::max);
        if largest < threshold {
            break;
        }
        let mut candidates: Vec<usize> = rows.iter().copied().filter(|&p| diagonal[p] >= SPAN * largest).collect();
        candidates.sort_by(|&a, &b| diagonal[b].partial_cmp(&diagonal[a]).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(MAX_BLOCK);
        let n_rows = rows.len();
        let n_cand = candidates.len();
        // columns[c * n_rows + i] = (row_i | c) - sum_k L_k[row_i] L_k[c]
        source.prefetch(&candidates);
        let mut columns = vec![0.0; n_cand * n_rows];
        columns.par_chunks_mut(n_rows).zip(candidates.par_iter()).for_each(|(column, &c)| {
            let full = source.column(c);
            for (target, &p) in column.iter_mut().zip(&rows) {
                *target = full[p];
            }
        });
        if n_vectors > 0 {
            let mut gathered = vec![0.0; n_vectors * n_cand];
            for k in 0..n_vectors {
                for (c, &pair) in candidates.iter().enumerate() {
                    gathered[k * n_cand + c] = vectors[k * n_rows + position[pair]];
                }
            }
            let mut correction = vec![0.0; n_cand * n_rows];
            row_major_matrix_product_left_transposed(n_vectors, n_cand, n_rows, &gathered, &vectors, &mut correction);
            for (value, delta) in columns.iter_mut().zip(&correction) {
                *value -= delta;
            }
        }
        let mut remaining: Vec<usize> = (0..n_cand).collect();
        let mut created: Vec<Vec<f64>> = Vec::new();
        while !remaining.is_empty() {
            let (slot, &best) = remaining
                .iter()
                .enumerate()
                .max_by(|a, b| diagonal[candidates[*a.1]].partial_cmp(&diagonal[candidates[*b.1]]).unwrap())
                .unwrap();
            let pivot = candidates[best];
            let pivot_diagonal = diagonal[pivot];
            if pivot_diagonal < threshold {
                break;
            }
            let scale = 1.0 / pivot_diagonal.sqrt();
            let pp = position[pivot];
            let mut v: Vec<f64> = columns[best * n_rows..(best + 1) * n_rows].to_vec();
            for earlier in &created {
                let factor = earlier[pp];
                for (x, e) in v.iter_mut().zip(earlier) {
                    *x -= factor * e;
                }
            }
            for x in &mut v {
                *x *= scale;
            }
            for (i, &p) in rows.iter().enumerate() {
                diagonal[p] -= v[i] * v[i];
            }
            diagonal[pivot] = 0.0;
            pivots.push(pivot);
            created.push(v);
            remaining.remove(slot);
        }
        if created.is_empty() {
            break;
        }
        for v in &created {
            vectors.extend_from_slice(v);
        }
        n_vectors += created.len();
        // Drop rows that fell below the threshold, from the rows and the vectors.
        let keep: Vec<usize> = (0..n_rows).filter(|&i| diagonal[rows[i]] >= threshold).collect();
        if keep.len() < n_rows {
            let n_keep = keep.len();
            let mut compact = vec![0.0; n_vectors * n_keep];
            for k in 0..n_vectors {
                for (j, &i) in keep.iter().enumerate() {
                    compact[k * n_keep + j] = vectors[k * n_rows + i];
                }
            }
            vectors = compact;
            for &p in &rows {
                position[p] = usize::MAX;
            }
            rows = keep.iter().map(|&i| rows[i]).collect();
            for (i, &p) in rows.iter().enumerate() {
                position[p] = i;
            }
        }
    }
    pivots
}

/// Two-step Cholesky vectors of `source` to `threshold`.
pub fn cholesky_two_step(source: &dyn IntegralColumns, threshold: f64) -> Result<CholeskyFactors> {
    ensure!(threshold > 0.0, "Cholesky threshold must be positive");
    let n_ao = source.number_of_aos();
    let n_pair = n_ao * (n_ao + 1) / 2;
    let pivots = select_pivots(source, threshold);
    let m = pivots.len();
    ensure!(m > 0, "no integral diagonal above the Cholesky threshold");
    // Step 2: S = (P|Q) = M M^T, A = (p|P), L = A M^-T. Column-major throughout.
    source.prefetch(&pivots);
    let mut a = vec![0.0_f64; n_pair * m];
    a.par_chunks_mut(n_pair).zip(pivots.par_iter()).for_each(|(column, &pivot)| {
        column.copy_from_slice(&source.column(pivot));
    });
    // Every column is in `a` now; an on-the-fly source can drop its cache.
    source.release();
    let mut metric = vec![0.0_f64; m * m];
    for x in 0..m {
        for y in 0..m {
            metric[x + y * m] = a[y * n_pair + pivots[x]];
        }
    }
    let (mi, ni) = (m as c_int, n_pair as c_int);
    let mut info: c_int = 0;
    unsafe { dpotrf_(&(b'L' as c_char), &mi, metric.as_mut_ptr(), &mi, &mut info) };
    ensure!(info == 0, "Cholesky of the pivot block failed (DPOTRF INFO={info})");
    unsafe {
        dtrsm_(&(b'R' as c_char), &(b'L' as c_char), &(b'T' as c_char), &(b'N' as c_char), &ni, &mi, &1.0, metric.as_ptr(), &mi, a.as_mut_ptr(), &ni);
    }
    let vectors = Array2::from_shape_fn((n_pair, m), |(p, k)| a[p + k * n_pair]);
    Ok(CholeskyFactors {
        number_of_aos: n_ao,
        vectors,
        threshold,
        pivots,
        auxiliary_basis: None,
    })
}
