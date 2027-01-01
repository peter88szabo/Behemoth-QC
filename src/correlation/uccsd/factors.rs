//! Three-index factors of both spins, their T1 dressing and the Fock matrix
//! of the dressed Hamiltonian.
//!
//! `B^s[Q, p, q]` runs over all MOs of spin `s`, frozen core included, which
//! the Fock matrix needs. The T1-transformed Hamiltonian `exp(-T1) H exp(T1)`
//! has the factors `B~ = (1 - T) B (1 + T)` with `T[a, i] = t_i^a` (Koch et
//! al., JCP 100, 4393 (1994)): a row of a virtual creator loses
//! `t_i^a B[i, :]`, a column of an occupied annihilator gains `B[:, a] t_i^a`.
//! The occupied-virtual block is unchanged. Rows are creators, columns
//! annihilators, and the dressed integrals `(pq|rs) = sum_Q B~[Q,pq] B~[Q,rs]`
//! keep only the pair-exchange symmetry `(pq|rs) = (rs|pq)`.

use std::ops::Range;

use anyhow::Result;
use ndarray::Array2;
use rayon::prelude::*;

use super::spaces::SpinSpace;
use crate::integrals::mo_factors::MoFactors;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::tensor_contractions::row_major_gemm;

/// Factors of both spins over all MOs.
pub(super) struct SpinFactors {
    pub rank: usize,
    /// `[alpha, beta]`, each `[Q][p][q]`.
    pub full: [Vec<f64>; 2],
}

impl SpinFactors {
    pub fn new(factors: &CholeskyFactors, coefficients: &[Array2<f64>; 2]) -> Result<Self> {
        let nmo = coefficients[0].ncols();
        let all: Vec<usize> = (0..nmo).collect();
        let alpha = MoFactors::transform(factors, &coefficients[0], &all, &all)?.values;
        let beta = MoFactors::transform(factors, &coefficients[1], &all, &all)?.values;
        Ok(Self { rank: factors.rank(), full: [alpha.into_raw_vec(), beta.into_raw_vec()] })
    }

    /// `(1 - T) B (1 + T)` for every factor and both spins.
    pub fn dressed(&self, spaces: &[SpinSpace; 2], t1: [&Array2<f64>; 2]) -> [Vec<f64>; 2] {
        let _single = SingleThreadedBlas::acquire();
        let dress = |s: usize| {
            let n = spaces[s].nmo;
            let mut out = self.full[s].clone();
            let t = t1[s].as_slice().expect("standard layout");
            out.par_chunks_mut(n * n).for_each_init(Vec::new, |scratch, x| dress_matrix(x, &spaces[s], t, scratch));
            out
        };
        [dress(0), dress(1)]
    }
}

/// `(1 - T) X (1 + T)` in place for one `nmo x nmo` matrix of spin space
/// `space`, `t1` the `[o, v]` singles.
pub(super) fn dress_matrix(x: &mut [f64], space: &SpinSpace, t1: &[f64], scratch: &mut Vec<f64>) {
    let (n, o, v, nocc, frozen) = (space.nmo, space.o(), space.v(), space.nocc, space.frozen);
    if o == 0 || v == 0 {
        return;
    }
    // Rows: X[a, :] -= sum_i t_i^a X[i, :].
    let (top, bottom) = x.split_at_mut(nocc * n);
    row_major_gemm(true, false, v, n, o, -1.0, t1, v, &top[frozen * n..], n, 1.0, bottom, n);
    // Columns: X[:, i] += sum_a X[:, a] t_i^a (from the row-updated X).
    scratch.clear();
    scratch.resize(n * v, 0.0);
    for p in 0..n {
        scratch[p * v..(p + 1) * v].copy_from_slice(&x[p * n + nocc..(p + 1) * n]);
    }
    row_major_gemm(false, true, n, o, v, 1.0, scratch, v, t1, v, 1.0, &mut x[frozen..], n);
}

/// `[Q][r][c]` copy of rows `rows` and columns `cols` of `[Q][p][q]`
/// factors, as `[Q, (r, c)]`.
pub(super) fn block(full: &[f64], nmo: usize, rows: Range<usize>, cols: Range<usize>) -> Array2<f64> {
    let rank = full.len() / (nmo * nmo);
    let (nr, nc) = (rows.len(), cols.len());
    let mut out = Array2::<f64>::zeros((rank, nr * nc));
    out.as_slice_mut()
        .expect("standard layout")
        .par_chunks_mut((nr * nc).max(1))
        .zip(full.par_chunks(nmo * nmo))
        .for_each(|(target, source)| {
            for (r, p) in rows.clone().enumerate() {
                target[r * nc..(r + 1) * nc].copy_from_slice(&source[p * nmo + cols.start..p * nmo + cols.end]);
            }
        });
    out
}

/// The same block with rows and columns swapped: `[Q, (c, r)]`.
pub(super) fn block_swapped(full: &[f64], nmo: usize, rows: Range<usize>, cols: Range<usize>) -> Array2<f64> {
    let rank = full.len() / (nmo * nmo);
    let (nr, nc) = (rows.len(), cols.len());
    let mut out = Array2::<f64>::zeros((rank, nr * nc));
    out.as_slice_mut()
        .expect("standard layout")
        .par_chunks_mut((nr * nc).max(1))
        .zip(full.par_chunks(nmo * nmo))
        .for_each(|(target, source)| {
            for (r, p) in rows.clone().enumerate() {
                for (c, q) in cols.clone().enumerate() {
                    target[c * nr + r] = source[p * nmo + q];
                }
            }
        });
    out
}

/// The two-electron part `G^s = J - K^s` of the Fock matrices built from
/// factors `b` over all MOs: `J_pq = sum_Q B^s[Q,pq] sum_{k occ, both spins}
/// B[Q,kk]`, `K^s_pq = sum_Q sum_{k occ s} B^s[Q,pk] B^s[Q,kq]`.
pub(super) fn two_electron_fock(b: &[Vec<f64>; 2], spaces: &[SpinSpace; 2]) -> [Array2<f64>; 2] {
    let n = spaces[0].nmo;
    let rank = b[0].len() / (n * n);
    let mut density = vec![0.0; rank];
    for s in 0..2 {
        for (q, matrix) in b[s].chunks(n * n).enumerate() {
            density[q] += (0..spaces[s].nocc).map(|k| matrix[k * n + k]).sum::<f64>();
        }
    }
    let build = |s: usize| {
        let nocc = spaces[s].nocc;
        let mut g = Array2::<f64>::zeros((n, n));
        // J: one GEMV over the factor index.
        row_major_gemm(false, false, 1, n * n, rank, 1.0, &density, rank, &b[s], n * n, 0.0, g.as_slice_mut().unwrap(), n * n);
        // K: per factor B_Q[:, occ] B_Q[occ, :], summed over Q.
        let _single = SingleThreadedBlas::acquire();
        let exchange = b[s]
            .par_chunks(n * n)
            .fold(
                || vec![0.0; n * n],
                |mut acc, matrix| {
                    row_major_gemm(false, false, n, n, nocc, 1.0, matrix, n, matrix, n, 1.0, &mut acc, n);
                    acc
                },
            )
            .reduce(
                || vec![0.0; n * n],
                |mut x, y| {
                    x.iter_mut().zip(&y).for_each(|(p, q)| *p += q);
                    x
                },
            );
        g.as_slice_mut().unwrap().iter_mut().zip(&exchange).for_each(|(p, k)| *p -= k);
        g
    };
    [build(0), build(1)]
}
