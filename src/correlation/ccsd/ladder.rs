//! The particle-particle ladder `L_ij^ab = sum_cd (ac|bd) tau_ij^cd`.
//!
//! The largest single CCSD term, `o^2 v^4`. It is evaluated over symmetric
//! and antisymmetric pair combinations (Scuseria, Janssen and Schaefer,
//! JCP 89, 7382 (1988); Kobayashi and Rendell, CPL 265, 1 (1997)):
//!
//! ```text
//! V+_(ab),(cd) = (ac|bd) + (ad|bc)    a >= b, c >= d
//! V-_(ab),(cd) = (ac|bd) - (ad|bc)    a >  b, c >  d
//! tau+_(ij),(cd) = (tau_ij^cd + tau_ij^dc)/2, halved again on c = d
//! tau-_(ij),(cd) = (tau_ij^cd - tau_ij^dc)/2
//! S = tau+ V+,  A = tau- V-,  L_ij^ab = S_(ij),(ab) +- A_(ij),(ab)
//! ```
//!
//! `S` is symmetric and `A` antisymmetric under both `i <-> j` and `a <-> b`
//! (because `tau_ij^cd = tau_ji^dc`), so only `i >= j`, `a >= b` is formed:
//! about `o^2 v^4 / 2` flops in two GEMMs against PySCF's `o(o+1) v^4`.
//! Both pair matrices are symmetric and are stored as lower-triangular row
//! blocks (`ladder_triangle.rs`), about `v^4 / 4` doubles for the two.

use ndarray::Array4;
use rayon::prelude::*;

use super::ladder_triangle::TriangleBlocks;
use super::tensor_ops::View4;
use crate::numeric::tensor_contractions::row_major_gemm;

/// Virtual rows `a` per row block of the stored pair matrices.
const A_ROWS_PER_BLOCK: usize = 4;

/// Row boundaries of the `a >= b` and `a > b` pair matrices at the block
/// starts `a = 0, rows, 2 rows, ..., nvir`.
fn pair_bounds(nvir: usize, rows: usize) -> (Vec<usize>, Vec<usize>) {
    let starts: Vec<usize> = (0..nvir).step_by(rows.max(1)).chain(std::iter::once(nvir)).collect();
    let ge = starts.iter().map(|&a| a * (a + 1) / 2).collect();
    let gt = starts.iter().map(|&a| a * a.saturating_sub(1) / 2).collect();
    (ge, gt)
}

/// Index of the pair `a >= b`.
#[inline]
pub(super) fn pair_ge(a: usize, b: usize) -> usize {
    a * (a + 1) / 2 + b
}

/// Index of the pair `a > b`.
#[inline]
pub(super) fn pair_gt(a: usize, b: usize) -> usize {
    a * (a - 1) / 2 + b
}

/// Stored `V+` and `V-` pair matrices of the virtual-virtual integrals.
pub(super) struct PackedLadder {
    nvir: usize,
    /// `V+` over pairs `a >= b`.
    plus: TriangleBlocks,
    /// `V-` over pairs `a > b`.
    minus: TriangleBlocks,
}

impl PackedLadder {
    /// Doubles stored for `nvir` virtual orbitals in blocks of `rows`
    /// virtual rows (`None`: the block of [`Self::from_packed`]).
    pub(super) fn stored_doubles(nvir: usize, rows: Option<usize>) -> usize {
        let (ge, gt) = pair_bounds(nvir, rows.unwrap_or(A_ROWS_PER_BLOCK));
        TriangleBlocks::doubles(&ge) + TriangleBlocks::doubles(&gt)
    }

    /// Virtual rows per block for [`Self::from_factors`]: at most
    /// `A_ROWS_PER_BLOCK`, and the block's `rows * v^3` integrals below a
    /// sixteenth of `max_memory_mb` and 256 MB.
    pub(super) fn factor_block_rows(nvir: usize, max_memory_mb: usize) -> usize {
        let budget = (max_memory_mb * 1_000_000 / 16).min(256_000_000) / 8;
        (budget / nvir.pow(3).max(1)).clamp(1, A_ROWS_PER_BLOCK)
    }

    /// Doubles held while [`Self::from_factors`] runs, besides the factors.
    pub(super) fn factor_build_doubles(nvir: usize, rows: usize) -> usize {
        Self::stored_doubles(nvir, Some(rows)) + rows * nvir.pow(3)
    }

    /// Builds the pair matrices from `(xy|zw)` stored over `x >= y`, `z >= w`,
    /// `[npair_ge, npair_ge]` row-major.
    pub(super) fn from_packed(nvir: usize, vvvv: &[f64]) -> Self {
        let npair_ge = nvir * (nvir + 1) / 2;
        let npair_gt = nvir * nvir.saturating_sub(1) / 2;
        assert_eq!(vvvv.len(), npair_ge * npair_ge);
        let pair = |x: usize, y: usize| if x >= y { pair_ge(x, y) } else { pair_ge(y, x) };
        let integral = |a: usize, c: usize, b: usize, d: usize| vvvv[pair(a, c) * npair_ge + pair(b, d)];
        let pairs_ge: Vec<(usize, usize)> =
            (0..nvir).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
        let pairs_gt: Vec<(usize, usize)> =
            (0..nvir).flat_map(|a| (0..a).map(move |b| (a, b))).collect();
        debug_assert_eq!(pairs_gt.len(), npair_gt);
        let (ge_bounds, gt_bounds) = pair_bounds(nvir, A_ROWS_PER_BLOCK);
        let plus = TriangleBlocks::from_rows(ge_bounds, |r, row| {
            let (a, b) = pairs_ge[r];
            for (column, value) in row.iter_mut().enumerate() {
                let (c, d) = pairs_ge[column];
                *value = integral(a, c, b, d) + integral(a, d, b, c);
            }
        });
        let minus = TriangleBlocks::from_rows(gt_bounds, |r, row| {
            let (a, b) = pairs_gt[r];
            for (column, value) in row.iter_mut().enumerate() {
                let (c, d) = pairs_gt[column];
                *value = integral(a, c, b, d) - integral(a, d, b, c);
            }
        });
        Self { nvir, plus, minus }
    }

    /// Builds the pair matrices from three-index factors `B[Q, (x,y)]`
    /// (`rank` rows of `nvir^2`), one block of `rows` virtual rows `a` at a
    /// time. The rows of a block stop at column pairs `c < a1`, so one GEMM
    /// giving `(ay|zw)` for `a` in the block and all `y, z, w < a1` holds
    /// every integral they need: `rank * v^4 / 2` flops in all, the cost of
    /// the packed Gram product, without ever holding `(vv|vv)` whole.
    pub(super) fn from_factors(nvir: usize, factors: &[f64], rank: usize, rows: usize) -> Self {
        let v = nvir;
        let rows = rows.max(1);
        assert_eq!(factors.len(), rank * v * v, "factors must be [Q, (x,y)] over the virtuals");
        let (ge_bounds, gt_bounds) = pair_bounds(v, rows);
        let mut plus = TriangleBlocks::zeros(ge_bounds);
        let mut minus = TriangleBlocks::zeros(gt_bounds);
        for k in 0..plus.block_count() {
            let (a0, a1) = (k * rows, ((k + 1) * rows).min(v));
            let na = a1 - a0;
            // left[Q, (a, y)] for a in the block, right[Q, (z, w)], all of y, z, w < a1.
            let mut left = vec![0.0; rank * na * a1];
            let mut right = vec![0.0; rank * a1 * a1];
            left.par_chunks_mut(na * a1).zip(right.par_chunks_mut(a1 * a1)).zip(factors.par_chunks(v * v)).for_each(
                |((left, right), b)| {
                    for a in a0..a1 {
                        left[(a - a0) * a1..(a - a0 + 1) * a1].copy_from_slice(&b[a * v..a * v + a1]);
                    }
                    for z in 0..a1 {
                        right[z * a1..(z + 1) * a1].copy_from_slice(&b[z * v..z * v + a1]);
                    }
                },
            );
            let mut m = vec![0.0; na * a1 * a1 * a1];
            row_major_gemm(true, false, na * a1, a1 * a1, rank, 1.0, &left, na * a1, &right, a1 * a1, 0.0, &mut m, a1 * a1);
            drop((left, right));
            let at = |a: usize, y: usize, z: usize, w: usize| m[(((a - a0) * a1 + y) * a1 + z) * a1 + w];

            let rows_ge: Vec<(usize, usize)> = (a0..a1).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
            let r1 = plus.rows(k).1;
            plus.block_mut(k).par_chunks_mut(r1.max(1)).zip(rows_ge.par_iter()).for_each(|(row, &(a, b))| {
                for c in 0..a1 {
                    let start = pair_ge(c, 0);
                    for d in 0..=c {
                        row[start + d] = at(a, c, b, d) + at(a, d, b, c);
                    }
                }
            });
            let rows_gt: Vec<(usize, usize)> = (a0..a1).flat_map(|a| (0..a).map(move |b| (a, b))).collect();
            let r1 = minus.rows(k).1;
            if r1 > 0 {
                minus.block_mut(k).par_chunks_mut(r1).zip(rows_gt.par_iter()).for_each(|(row, &(a, b))| {
                    for c in 1..a1 {
                        let start = pair_gt(c, 0);
                        for d in 0..c {
                            row[start + d] = at(a, c, b, d) - at(a, d, b, c);
                        }
                    }
                });
            }
        }
        Self { nvir, plus, minus }
    }

    /// `L_ij^ab = sum_cd (ac|bd) tau_ij^cd` for every `i, j, a, b`.
    pub(super) fn apply(&self, tau: &Array4<f64>) -> Array4<f64> {
        let packed = PackedTau::new(tau, self.nvir);
        let (nocc_ge, nocc_gt, nvir_ge, nvir_gt) = packed.dims();
        let mut symmetric = vec![0.0; nocc_ge * nvir_ge];
        self.plus.multiply(nocc_ge, &packed.plus, &mut symmetric);
        let mut antisymmetric = vec![0.0; nocc_gt * nvir_gt];
        if nocc_gt > 0 && nvir_gt > 0 {
            self.minus.multiply(nocc_gt, &packed.minus, &mut antisymmetric);
        }
        packed.unpack(&symmetric, &antisymmetric)
    }
}

/// `tau+` over pairs `i >= j`, `c >= d` (diagonal halved) and `tau-` over
/// `i > j`, `c > d`, the left factors of both ladder variants.
pub(super) struct PackedTau {
    pub nocc: usize,
    pub nvir: usize,
    pub plus: Vec<f64>,
    pub minus: Vec<f64>,
}

impl PackedTau {
    pub(super) fn new(tau: &Array4<f64>, nvir: usize) -> Self {
        let nocc = tau.dim().0;
        let nocc_ge = nocc * (nocc + 1) / 2;
        let nocc_gt = nocc * nocc.saturating_sub(1) / 2;
        let nvir_ge = nvir * (nvir + 1) / 2;
        let nvir_gt = nvir * nvir.saturating_sub(1) / 2;
        let occ_ge: Vec<(usize, usize)> = (0..nocc).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
        let occ_gt: Vec<(usize, usize)> = (0..nocc).flat_map(|i| (0..i).map(move |j| (i, j))).collect();
        let tau_v = View4::new(tau);
        let mut plus = vec![0.0; nocc_ge * nvir_ge];
        plus.par_chunks_mut(nvir_ge.max(1)).zip(occ_ge.par_iter()).for_each(|(row, &(i, j))| {
            for c in 0..nvir {
                let start = pair_ge(c, 0);
                for d in 0..c {
                    row[start + d] = 0.5 * (tau_v.at(i, j, c, d) + tau_v.at(i, j, d, c));
                }
                row[start + c] = 0.5 * tau_v.at(i, j, c, c);
            }
        });
        let mut minus = vec![0.0; nocc_gt * nvir_gt];
        if nocc_gt > 0 && nvir_gt > 0 {
            minus.par_chunks_mut(nvir_gt).zip(occ_gt.par_iter()).for_each(|(row, &(i, j))| {
                for c in 1..nvir {
                    let start = pair_gt(c, 0);
                    for d in 0..c {
                        row[start + d] = 0.5 * (tau_v.at(i, j, c, d) - tau_v.at(i, j, d, c));
                    }
                }
            });
        }
        Self { nocc, nvir, plus, minus }
    }

    /// `(nocc_ge, nocc_gt, nvir_ge, nvir_gt)`.
    pub(super) fn dims(&self) -> (usize, usize, usize, usize) {
        let (o, v) = (self.nocc, self.nvir);
        (o * (o + 1) / 2, o * o.saturating_sub(1) / 2, v * (v + 1) / 2, v * v.saturating_sub(1) / 2)
    }

    /// `L_ij^ab = S_(ij),(ab) +- A_(ij),(ab)` from the symmetric and
    /// antisymmetric products.
    pub(super) fn unpack(&self, symmetric: &[f64], antisymmetric: &[f64]) -> Array4<f64> {
        let (nocc, nvir) = (self.nocc, self.nvir);
        let (_, _, nvir_ge, nvir_gt) = self.dims();
        let mut ladder = Array4::<f64>::zeros((nocc, nocc, nvir, nvir));
        let output = ladder.as_slice_mut().expect("standard layout");
        output.par_chunks_mut((nvir * nvir).max(1)).enumerate().for_each(|(ij, block)| {
            let (i, j) = (ij / nocc, ij % nocc);
            let (hi, lo, occ_sign) = if i >= j { (i, j, 1.0) } else { (j, i, -1.0) };
            let s_row = &symmetric[pair_ge(hi, lo) * nvir_ge..(pair_ge(hi, lo) + 1) * nvir_ge];
            for a in 0..nvir {
                let s_start = pair_ge(a, 0);
                for b in 0..=a {
                    let value = s_row[s_start + b];
                    block[a * nvir + b] = value;
                    block[b * nvir + a] = value;
                }
            }
            if hi > lo {
                let a_row = &antisymmetric[pair_gt(hi, lo) * nvir_gt..(pair_gt(hi, lo) + 1) * nvir_gt];
                for a in 1..nvir {
                    let a_start = pair_gt(a, 0);
                    for b in 0..a {
                        let value = occ_sign * a_row[a_start + b];
                        block[a * nvir + b] += value;
                        block[b * nvir + a] -= value;
                    }
                }
            }
        });
        ladder
    }
}

/// The particle-particle ladder in whichever form the memory allows.
pub(super) enum Ladder {
    /// `V+-` stored once (`ladder.rs`).
    Stored(PackedLadder),
    /// `V+-` rebuilt from three-index factors every iteration
    /// (`ladder_factor_direct.rs`).
    FactorDirect(super::ladder_factor_direct::FactorLadder),
    /// Freed after the amplitudes converged; (T) does not need the ladder.
    Released,
}

impl Ladder {
    pub(super) fn apply(&self, tau: &Array4<f64>) -> Array4<f64> {
        match self {
            Self::Stored(ladder) => ladder.apply(tau),
            Self::FactorDirect(ladder) => ladder.apply(tau),
            Self::Released => unreachable!("the CCSD ladder was released before the amplitudes converged"),
        }
    }

    /// Doubles held between iterations.
    pub(super) fn held_doubles(&self) -> usize {
        match self {
            Self::Stored(ladder) => ladder.plus.len() + ladder.minus.len(),
            Self::FactorDirect(ladder) => ladder.held_doubles(),
            Self::Released => 0,
        }
    }
}
