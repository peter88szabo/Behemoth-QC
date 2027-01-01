//! MO integral blocks from the exact packed AO integrals.
//!
//! A dedicated two-step transform rather than one generic block call per
//! block. Step 1 turns every AO pair row `(mu nu|` of the packed integrals
//! into `(mu nu|pq)` for the three MO pair types the blocks need (`oo` and
//! `vv` triangular, `ov` full); step 2 turns each MO pair's AO-pair vector
//! into `(rs|pq)` over the bra pairs that block needs. Both steps are
//! `C^T M C` on one symmetric `nao x nao` matrix per row, run in parallel
//! with single-threaded BLAS. `(vv|vv)` comes out packed over `a >= b`,
//! `c >= d`, which is half the work of a full block and exactly the input of
//! the ladder.

use std::ops::Range;

use anyhow::Result;
use ndarray::{s, Array2};
use rayon::prelude::*;

use super::integrals::{CcsdIntegrals, RawBlocks};
use super::ladder::{pair_ge, Ladder, PackedLadder};
use super::tensor_ops::{build4, gemm};
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::blas_threads::SingleThreadedBlas;

/// Active orbital window of a CCSD calculation.
#[derive(Clone, Debug)]
pub(super) struct ActiveWindow {
    pub occupied: Range<usize>,
    pub virtuals: Range<usize>,
}

impl ActiveWindow {
    pub(super) fn nocc(&self) -> usize {
        self.occupied.len()
    }

    pub(super) fn nvir(&self) -> usize {
        self.virtuals.len()
    }
}

/// `C_act^T F C_act` over the active window.
pub(super) fn active_fock(coefficients: &Array2<f64>, ao_fock: &Array2<f64>, window: &ActiveWindow) -> Array2<f64> {
    let active = coefficients.slice(s![.., window.occupied.start..window.virtuals.end]);
    active.t().dot(ao_fock).dot(&active)
}

/// `C_left^T M_r C_right` for `rows` symmetric matrices, `[r, l, r']`.
///
/// `unpack(r, m)` writes the full `nao x nao` matrix of row `r` into `m`.
fn transform_symmetric_rows<F>(
    rows: usize,
    nao: usize,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
    unpack: F,
) -> Vec<f64>
where
    F: Fn(usize, &mut [f64]) + Sync,
{
    let (nl, nr) = (c_left.ncols(), c_right.ncols());
    let c_left = c_left.as_slice().expect("contiguous coefficients");
    let c_right = c_right.as_slice().expect("contiguous coefficients");
    let mut output = vec![0.0; rows * nl * nr];
    let _single = SingleThreadedBlas::acquire();
    output.par_chunks_mut((nl * nr).max(1)).enumerate().for_each_init(
        || (vec![0.0; nao * nao], vec![0.0; nao * nr]),
        |(matrix, half), (row, block)| {
            unpack(row, matrix);
            gemm(false, false, nao, nr, nao, 1.0, matrix, c_right, 0.0, half);
            gemm(true, false, nl, nr, nao, 1.0, c_left, half, 0.0, block);
        },
    );
    output
}

/// Fills a symmetric `nao x nao` matrix from a vector over canonical AO pairs.
fn unpack_ao_pairs(nao: usize, value: impl Fn(usize) -> f64, matrix: &mut [f64]) {
    for mu in 0..nao {
        for nu in 0..=mu {
            let x = value(mu * (mu + 1) / 2 + nu);
            matrix[mu * nao + nu] = x;
            matrix[nu * nao + mu] = x;
        }
    }
}

pub(super) fn exact_integrals(
    coefficients: &Array2<f64>,
    ao_fock: &Array2<f64>,
    eris: &PackedAoEri,
    window: &ActiveWindow,
) -> Result<CcsdIntegrals> {
    let nao = eris.number_of_aos();
    let ao_pairs = nao * (nao + 1) / 2;
    let (o, v) = (window.nocc(), window.nvir());
    let n = o + v;
    let c_act = coefficients.slice(s![.., window.occupied.start..window.virtuals.end]).to_owned();
    let c_vir = coefficients.slice(s![.., window.virtuals.clone()]).to_owned();

    // MO ket pairs, active indexing (occupied first).
    let mut ket_pairs: Vec<(usize, usize)> = Vec::new();
    ket_pairs.extend((0..o).flat_map(|i| (0..=i).map(move |j| (i, j))));
    let ov_start = ket_pairs.len();
    ket_pairs.extend((0..o).flat_map(|i| (0..v).map(move |a| (i, o + a))));
    let vv_start = ket_pairs.len();
    ket_pairs.extend((0..v).flat_map(|a| (0..=a).map(move |b| (o + a, o + b))));
    let kets = ket_pairs.len();

    // Step 1: half[k, (mu nu)] = (mu nu|p_k q_k), in chunks of AO-pair rows.
    let mut half = vec![0.0; kets * ao_pairs];
    let chunk = 256.min(ao_pairs).max(1);
    for start in (0..ao_pairs).step_by(chunk) {
        let rows = chunk.min(ao_pairs - start);
        let transformed = transform_symmetric_rows(rows, nao, &c_act, &c_act, |row, matrix| {
            let pair = start + row;
            unpack_ao_pairs(nao, |other| eris.get_pair(pair, other), matrix);
        });
        half.par_chunks_mut(ao_pairs).zip(ket_pairs.par_iter()).for_each(|(target, &(p, q))| {
            for row in 0..rows {
                target[start + row] = transformed[row * n * n + p * n + q];
            }
        });
    }

    // Step 2: (rs|p_k q_k) for the bra pairs each ket type needs.
    let from_half = |first: usize, rows: usize, c_left: &Array2<f64>, c_right: &Array2<f64>| {
        transform_symmetric_rows(rows, nao, c_left, c_right, |row, matrix| {
            let source = &half[(first + row) * ao_pairs..(first + row + 1) * ao_pairs];
            unpack_ao_pairs(nao, |pair| source[pair], matrix);
        })
    };
    let kets_oo = from_half(0, ov_start, &c_act, &c_act); // [ij][p][q]
    let kets_ov = from_half(ov_start, vv_start - ov_start, &c_act, &c_vir); // [(i,a)][p][b]
    let kets_vv = from_half(vv_start, kets - vv_start, &c_vir, &c_vir); // [(ab)][c][d]
    drop(half);

    let oo = |i: usize, j: usize| pair_ge(i.max(j), i.min(j)) * n * n;
    let ov = |i: usize, a: usize| (i * v + a) * n * v;
    let raw = RawBlocks {
        fock: active_fock(coefficients, ao_fock, window),
        oooo: build4((o, o, o, o), |k, l, i, j| kets_oo[oo(i, j) + k * n + l]),
        ovoo: build4((o, v, o, o), |k, a, i, j| kets_oo[oo(i, j) + k * n + o + a]),
        oovv: build4((o, o, v, v), |i, j, a, b| kets_oo[oo(i, j) + (o + a) * n + o + b]),
        ovov: build4((o, v, o, v), |j, b, i, a| kets_ov[ov(i, a) + j * v + b]),
        vovv: build4((v, o, v, v), |c, k, a, b| kets_ov[ov(k, c) + (o + a) * v + b]),
    };
    drop(kets_oo);
    drop(kets_ov);

    let vir_pairs = v * (v + 1) / 2;
    let mut vvvv = vec![0.0; vir_pairs * vir_pairs];
    vvvv.par_chunks_mut(vir_pairs.max(1)).enumerate().for_each(|(ab, row)| {
        let source = &kets_vv[ab * v * v..(ab + 1) * v * v];
        for c in 0..v {
            for d in 0..=c {
                row[pair_ge(c, d)] = source[c * v + d];
            }
        }
    });
    drop(kets_vv);
    let ladder = Ladder::Stored(PackedLadder::from_packed(v, &vvvv));
    Ok(CcsdIntegrals::assemble(raw, o, ladder))
}
