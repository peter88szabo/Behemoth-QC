//! The particle-particle ladder rebuilt from three-index factors.
//!
//! The memory-lean alternative to the stored `V+-` of `ladder.rs`, after the
//! Cholesky CCSD of CFOUR (Gauss, Lipparini et al., arXiv:2609.00306,
//! section 4.2, "loop a"): only the MO factors `B[Q, (a,c)]` are kept. For a
//! block of `a`, one GEMM over the factor index gives `(ac|bd)` for all
//! `b <= a`, the `V+-` rows of those pairs are formed and contracted with
//! `tau+-` at once, and the block is discarded. Memory falls from
//! `~v^4 / 4` to `rank * v^2` plus one block; the price is about
//! `rank * v^4` extra flops per iteration, so the driver picks this variant
//! only when the stored pair matrices do not fit the memory budget.

use ndarray::{Array2, Array4};
use rayon::prelude::*;

use super::ladder::{pair_ge, pair_gt, PackedTau};
use crate::numeric::tensor_contractions::row_major_gemm;

pub(super) struct FactorLadder {
    nvir: usize,
    /// `B[Q, (a,c)]` over the active virtuals, row-major.
    factors: Array2<f64>,
    /// Virtual rows `a` per block.
    block_rows: usize,
}

impl FactorLadder {
    /// Doubles of one block row `a`: `(ac|bd)` for all `c, b, d` and its
    /// `V+-` rows.
    fn doubles_per_row(nvir: usize) -> usize {
        nvir.pow(3) + 2 * nvir * nvir * (nvir + 1) / 2
    }

    /// Doubles held: the factors and one block of rows.
    pub(super) fn stored_doubles(nvir: usize, rank: usize, block_rows: usize) -> usize {
        rank * nvir * nvir + block_rows * Self::doubles_per_row(nvir)
    }

    /// Block rows that use at most a sixteenth of `max_memory_mb`, and never
    /// more than 256 MB: this variant exists to save memory, and on benzene
    /// a block of an eighth of the budget made it hungrier than the stored
    /// ladder it replaces.
    pub(super) fn block_rows_for(nvir: usize, max_memory_mb: usize) -> usize {
        let budget = (max_memory_mb * 1_000_000 / 16).min(256_000_000) / 8;
        (budget / Self::doubles_per_row(nvir).max(1)).clamp(1, nvir.max(1))
    }

    /// Doubles held between iterations: the factors.
    pub(super) fn held_doubles(&self) -> usize {
        self.factors.len()
    }

    pub(super) fn new(factors: Array2<f64>, nvir: usize, block_rows: usize) -> Self {
        assert_eq!(factors.ncols(), nvir * nvir, "factors must be [Q, (a,c)] over the virtuals");
        Self { nvir, factors: factors.as_standard_layout().into_owned(), block_rows: block_rows.max(1) }
    }

    /// `L_ij^ab = sum_cd (ac|bd) tau_ij^cd` for every `i, j, a, b`.
    pub(super) fn apply(&self, tau: &Array4<f64>) -> Array4<f64> {
        let packed = PackedTau::new(tau, self.nvir);
        let (nocc_ge, nocc_gt, nvir_ge, nvir_gt) = packed.dims();
        let v = self.nvir;
        let v2 = v * v;
        let rank = self.factors.nrows();
        let b = self.factors.as_slice().expect("standard layout");
        let mut symmetric = vec![0.0; nocc_ge * nvir_ge];
        let mut antisymmetric = vec![0.0; nocc_gt * nvir_gt];
        for a0 in (0..v).step_by(self.block_rows) {
            let a1 = (a0 + self.block_rows).min(v);
            let na = a1 - a0;
            // M[(a,c),(b,d)] = sum_Q B[Q,(a,c)] B[Q,(b,d)], a in the block, b < a1.
            let ldm = a1 * v;
            let mut m = vec![0.0; na * v * ldm];
            row_major_gemm(true, false, na * v, ldm, rank, 1.0, &b[a0 * v..], v2, b, v2, 0.0, &mut m, ldm);
            let at = |a: usize, c: usize, bb: usize, d: usize| m[((a - a0) * v + c) * ldm + bb * v + d];

            let first = pair_ge(a0, 0);
            let last = pair_ge(a1 - 1, a1 - 1) + 1;
            let rows: Vec<(usize, usize)> = (a0..a1).flat_map(|a| (0..=a).map(move |bb| (a, bb))).collect();
            let mut plus = vec![0.0; (last - first) * nvir_ge];
            plus.par_chunks_mut(nvir_ge.max(1)).zip(rows.par_iter()).for_each(|(row, &(a, bb))| {
                for c in 0..v {
                    let start = pair_ge(c, 0);
                    for d in 0..=c {
                        row[start + d] = at(a, c, bb, d) + at(a, d, bb, c);
                    }
                }
            });
            // S[:, first..last] = tau+ plus^T
            row_major_gemm(
                false,
                true,
                nocc_ge,
                last - first,
                nvir_ge,
                1.0,
                &packed.plus,
                nvir_ge,
                &plus,
                nvir_ge,
                0.0,
                &mut symmetric[first..],
                nvir_ge,
            );
            drop(plus);

            let first = a0 * a0.saturating_sub(1) / 2;
            let last = a1 * (a1 - 1) / 2;
            if nocc_gt > 0 && last > first {
                let rows: Vec<(usize, usize)> = (a0..a1).flat_map(|a| (0..a).map(move |bb| (a, bb))).collect();
                let mut minus = vec![0.0; (last - first) * nvir_gt];
                minus.par_chunks_mut(nvir_gt.max(1)).zip(rows.par_iter()).for_each(|(row, &(a, bb))| {
                    for c in 1..v {
                        let start = pair_gt(c, 0);
                        for d in 0..c {
                            row[start + d] = at(a, c, bb, d) - at(a, d, bb, c);
                        }
                    }
                });
                row_major_gemm(
                    false,
                    true,
                    nocc_gt,
                    last - first,
                    nvir_gt,
                    1.0,
                    &packed.minus,
                    nvir_gt,
                    &minus,
                    nvir_gt,
                    0.0,
                    &mut antisymmetric[first..],
                    nvir_gt,
                );
            }
        }
        packed.unpack(&symmetric, &antisymmetric)
    }
}
