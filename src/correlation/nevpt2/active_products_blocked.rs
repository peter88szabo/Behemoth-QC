//! Low-memory active-space products: `<E_pq>`, `<E_pq E_rs>` and the
//! `rs <= tu` rows of `<E_pq E_rs E_tu>`, summed over blocks of determinants.
//!
//! The default builder ([`super::active_products::ActiveTensors::build`])
//! stores `E_pq Psi` for every `pq` over the whole determinant space (`n^2 x
//! N_det`, 1 GB at CAS(12,12)) and forms `E_rs E_tu Psi` in chunks of
//! full-length vectors sized by the memory budget (16 GB at CAS(12,12) with
//! `memory = 16000`). Here nothing full-length is stored except `Psi`. For a
//! block of target determinants `I` the two excitation levels are gathered
//! straight from `Psi` through the string tables:
//!
//! ```text
//! X1[I, pq]    = <I|E_pq|Psi>        = sum_(E_qp|I> = s|K>) s Psi_K
//! X2[I, rs,tu] = <I|E_rs E_tu|Psi>   = sum_(E_sr|I> = s|K>) s sum_(E_ut|K> = s'|J>) s' Psi_J
//! gamma[pq]         += sum_I Psi_I X1[I, pq]
//! overlap[ab, cd]   += sum_I X1[I, ab] X1[I, cd]            (X1^T X1)
//! upper[ab, (tu,rs)] += sum_I X1[I, ab] X2[I, rs, tu]       (X1^T X2)
//! ```
//!
//! which are the same three arrays the default builder makes (`overlap` and
//! `upper` in its `(E_ab Psi).(...)` layout), so the commutator completion and
//! every derived density after them are shared. The arithmetic is the same
//! GEMM flops with the inner dimension a block of determinants instead of all
//! of them; the gathers are ~(single excitations)^2 per determinant, small
//! next to the GEMMs. Memory is one `block x n_rows` panel and one
//! `n^2 x n_rows` accumulator per work group.

use std::time::Instant;

use anyhow::{ensure, Result};
use rayon::prelude::*;

use crate::correlation::casscf::strings::ExcitationTable;
use crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed;

/// Determinants per block; lowered for large active spaces so one thread's
/// `block x n_rows` panel stays under [`PANEL_LIMIT_BYTES`].
const BLOCK: usize = 256;
const PANEL_LIMIT_BYTES: usize = 64 * 1024 * 1024;

pub(crate) struct BlockedProducts {
    /// `gamma[pq] = <E_pq>`.
    pub gamma: Vec<f64>,
    /// `overlap[(ab) n^2 + cd] = (E_ab Psi).(E_cd Psi)`.
    pub overlap: Vec<f64>,
    /// `upper[(ab) n_rows + row] = (E_ab Psi).(E_rs E_tu Psi)`, `row` indexing
    /// `rows[row] = (tu, rs)`.
    pub upper: Vec<f64>,
    pub gather_thread_sum: f64,
    pub gemm_thread_sum: f64,
}

struct Accumulator {
    gamma: Vec<f64>,
    overlap: Vec<f64>,
    upper: Vec<f64>,
    gather_seconds: f64,
    gemm_seconds: f64,
}

/// `rows` must be `(tu, rs)` for `tu` in `0..n^2`, `rs` in `0..=tu`, in that
/// order (the default builder's row list).
pub(crate) fn blocked_products(
    psi: &[f64],
    alpha: &ExcitationTable,
    beta: &ExcitationTable,
    n: usize,
    rows: &[(usize, usize)],
) -> Result<BlockedProducts> {
    let n2 = n * n;
    let nb = beta.len();
    let n_det = alpha.len() * nb;
    ensure!(psi.len() == n_det, "CI vector does not match the string tables");
    let n_rows = rows.len();
    ensure!(n_rows == n2 * (n2 + 1) / 2, "row list is not the rs <= tu triangle");
    // row index of (tu, rs), rs <= tu
    let triangle: Vec<usize> = (0..n2).map(|tu| tu * (tu + 1) / 2).collect();

    let block = BLOCK.min((PANEL_LIMIT_BYTES / (n_rows * 8)).max(8)).min(n_det);
    let n_blocks = n_det.div_ceil(block);
    let threads = rayon::current_num_threads().max(1);
    // A few groups per thread for balance; one accumulator per group.
    let n_groups = (2 * threads).min(n_blocks).max(1);

    let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
    let partials: Vec<Accumulator> = (0..n_groups)
        .into_par_iter()
        .map(|group| {
            let mut acc = Accumulator {
                gamma: vec![0.0; n2],
                overlap: vec![0.0; n2 * n2],
                upper: vec![0.0; n2 * n_rows],
                gather_seconds: 0.0,
                gemm_seconds: 0.0,
            };
            let mut x1 = vec![0.0; block * n2];
            let mut x2 = vec![0.0; block * n_rows];
            let mut product_overlap = vec![0.0; n2 * n2];
            let mut product_upper = vec![0.0; n2 * n_rows];
            let mut b = group;
            while b < n_blocks {
                let start = b * block;
                let end = (start + block).min(n_det);
                let width = end - start;
                let gather_start = Instant::now();
                let x1 = &mut x1[..width * n2];
                let x2 = &mut x2[..width * n_rows];
                x1.fill(0.0);
                x2.fill(0.0);
                for (local, determinant) in (start..end).enumerate() {
                    let (ia, ib) = (determinant / nb, determinant % nb);
                    let x1_row = &mut x1[local * n2..(local + 1) * n2];
                    let x2_row = &mut x2[local * n_rows..(local + 1) * n_rows];
                    // First excitation f: E_(f.p f.q)|I> = phase|K>, so <I|E_rs|K>
                    // with r = f.q, s = f.p. Alpha channel, then beta.
                    let first = alpha.rows[ia]
                        .iter()
                        .map(|f| (f, f.target as usize, ib))
                        .chain(beta.rows[ib].iter().map(|f| (f, ia, f.target as usize)));
                    for (f, ka, kb) in first {
                        let rs = f.q as usize * n + f.p as usize;
                        let phase = f.phase as f64;
                        x1_row[rs] += phase * psi[ka * nb + kb];
                        // Second excitation g out of K: <K|E_tu|J>, t = g.q, u = g.p.
                        for g in &alpha.rows[ka] {
                            let tu = g.q as usize * n + g.p as usize;
                            if rs <= tu {
                                x2_row[triangle[tu] + rs] += phase * g.phase as f64 * psi[g.target as usize * nb + kb];
                            }
                        }
                        for g in &beta.rows[kb] {
                            let tu = g.q as usize * n + g.p as usize;
                            if rs <= tu {
                                x2_row[triangle[tu] + rs] += phase * g.phase as f64 * psi[ka * nb + g.target as usize];
                            }
                        }
                    }
                    let weight = psi[determinant];
                    for (target, value) in acc.gamma.iter_mut().zip(x1_row.iter()) {
                        *target += weight * value;
                    }
                }
                acc.gather_seconds += gather_start.elapsed().as_secs_f64();
                let gemm_start = Instant::now();
                row_major_matrix_product_left_transposed(width, n2, n2, x1, x1, &mut product_overlap);
                for (target, value) in acc.overlap.iter_mut().zip(&product_overlap) {
                    *target += value;
                }
                row_major_matrix_product_left_transposed(width, n2, n_rows, x1, x2, &mut product_upper);
                for (target, value) in acc.upper.iter_mut().zip(&product_upper) {
                    *target += value;
                }
                acc.gemm_seconds += gemm_start.elapsed().as_secs_f64();
                b += n_groups;
            }
            acc
        })
        .collect();

    let mut total = BlockedProducts {
        gamma: vec![0.0; n2],
        overlap: vec![0.0; n2 * n2],
        upper: vec![0.0; n2 * n_rows],
        gather_thread_sum: 0.0,
        gemm_thread_sum: 0.0,
    };
    for part in partials {
        for (t, v) in total.gamma.iter_mut().zip(&part.gamma) {
            *t += v;
        }
        for (t, v) in total.overlap.iter_mut().zip(&part.overlap) {
            *t += v;
        }
        for (t, v) in total.upper.iter_mut().zip(&part.upper) {
            *t += v;
        }
        total.gather_thread_sum += part.gather_seconds;
        total.gemm_thread_sum += part.gemm_seconds;
    }
    Ok(total)
}
