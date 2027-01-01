//! Threaded `sigma = H c` for [`super::ci::DirectCasHamiltonian`].
//!
//! The serial kernel (`apply_into` in `ci.rs`) runs on one core, multiplies
//! with ndarray's pure-Rust `dot`, one 78 x 78 x 160 product per alpha string
//! and beta block at CAS(12,12), and applies the one-electron term in a
//! separate pass. This is PySCF's `FCIcontract_2e_spin1` organisation:
//!
//! * the one-electron term is folded into the pair matrix (PySCF
//!   `absorb_h1e`), exact at fixed electron number `N` because
//!   `sum_rs d_rs E_rs = N` on the space:
//!
//!   ```text
//!   (1/2) sum (pq|rs)' E_pq E_rs,   (pq|rs)' = (pq|rs) + (k_pq d_rs + d_pq k_rs) / N
//!   ```
//!
//! * for each block of beta strings the alpha strings are split between
//!   threads, several per task, so each OpenBLAS product has `pairs x (a few
//!   hundred)` columns;
//! * a task owns its alpha rows of `sigma`, so the beta scatter (which stays
//!   within the row) is written directly; the alpha scatter lands in other
//!   rows and goes to a per-task buffer (`n_alpha x block`), summed after the
//!   block.

use rayon::prelude::*;

use super::ci::DirectCasHamiltonian;
use crate::numeric::tensor_contractions::row_major_matrix_product;

/// Target number of GEMM columns per task (alpha strings x beta block).
const COLUMNS_PER_TASK: usize = 960;

/// `(1/2)(pq|rs)'` over packed pairs, row-major, or `None` if there are no
/// electrons to divide by.
pub(super) fn absorbed_pair_matrix(
    two_body_matrix: &ndarray::Array2<f64>,
    modified_one_body: &ndarray::Array2<f64>,
    tril_index: &[usize],
    n: usize,
    electrons: usize,
) -> Option<Vec<f64>> {
    if electrons == 0 {
        return None;
    }
    let pairs = two_body_matrix.nrows();
    let mut matrix: Vec<f64> = two_body_matrix.iter().copied().collect();
    let scale = 0.5 / electrons as f64;
    for p in 0..n {
        for q in 0..=p {
            let pq = tril_index[p * n + q];
            for r in 0..n {
                let rr = tril_index[r * n + r];
                // (1/2) k_pq d_rs / N at (pq, rr); (1/2) d_pq k_rs / N at (rr, pq).
                matrix[pq * pairs + rr] += scale * modified_one_body[(p, q)];
                matrix[rr * pairs + pq] += scale * modified_one_body[(p, q)];
            }
        }
    }
    Some(matrix)
}

impl DirectCasHamiltonian {
    /// `out = H vector` with the absorbed pair matrix, threaded over alpha strings.
    pub(super) fn apply_parallel(&self, absorbed: &[f64], vector: &[f64], out: &mut [f64]) {
        let n = self.n_orbitals;
        let n_alpha = self.alpha.len();
        let n_beta = self.beta.len();
        let pairs = self.n_pairs;
        let block = super::ci::BETA_BLOCK.min(n_beta.max(1));
        let threads = rayon::current_num_threads().max(1);

        out.par_iter_mut().zip(vector.par_iter()).for_each(|(o, v)| *o = self.core_energy * v);

        let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
        let mut start = 0usize;
        while start < n_beta {
            let width = block.min(n_beta - start);
            // Alpha strings per task: ~COLUMNS_PER_TASK columns, but enough tasks for the threads.
            let per_task = (COLUMNS_PER_TASK / width).max(1).min(n_alpha.div_ceil(4 * threads).max(1));
            // At most ~2 pieces (so 2 scatter buffers) per thread.
            let tasks = n_alpha.div_ceil(per_task);
            let alpha_scatter = out
                .par_chunks_mut(per_task * n_beta)
                .enumerate()
                .with_min_len(tasks.div_ceil(2 * threads).max(1))
                .fold(
                    || vec![0.0f64; n_alpha * width],
                    |mut scatter, (task, rows)| {
                        let first = task * per_task;
                        let count = rows.len() / n_beta;
                        let columns = count * width;
                        let mut t1 = vec![0.0f64; pairs * columns];
                        let mut vt1 = vec![0.0f64; pairs * columns];
                        for local in 0..count {
                            let a = first + local;
                            let column = local * width;
                            // <a|E_pq|Ja>: stored Ja -> a with (p,q) swapped, packed.
                            for excitation in &self.alpha.rows[a] {
                                let source = excitation.target as usize * n_beta + start;
                                let pair = self.tril_index[excitation.q as usize * n + excitation.p as usize];
                                let phase = excitation.phase as f64;
                                let row = &mut t1[pair * columns + column..pair * columns + column + width];
                                for (target, value) in row.iter_mut().zip(&vector[source..source + width]) {
                                    *target += phase * value;
                                }
                            }
                            for offset in 0..width {
                                for excitation in &self.beta.rows[start + offset] {
                                    let pair = self.tril_index[excitation.q as usize * n + excitation.p as usize];
                                    t1[pair * columns + column + offset] +=
                                        excitation.phase as f64 * vector[a * n_beta + excitation.target as usize];
                                }
                            }
                        }
                        row_major_matrix_product(pairs, pairs, columns, absorbed, &t1, &mut vt1);
                        for local in 0..count {
                            let a = first + local;
                            let column = local * width;
                            // Alpha scatter: a -> target, (p,q) as stored; other rows, so buffered.
                            for excitation in &self.alpha.rows[a] {
                                let target = excitation.target as usize * width;
                                let pair = self.tril_index[excitation.p as usize * n + excitation.q as usize];
                                let phase = excitation.phase as f64;
                                let row = &vt1[pair * columns + column..pair * columns + column + width];
                                for (destination, value) in scatter[target..target + width].iter_mut().zip(row) {
                                    *destination += phase * value;
                                }
                            }
                            // Beta scatter stays in row a, which this task owns.
                            let own = &mut rows[local * n_beta..(local + 1) * n_beta];
                            for offset in 0..width {
                                for excitation in &self.beta.rows[start + offset] {
                                    let pair = self.tril_index[excitation.p as usize * n + excitation.q as usize];
                                    own[excitation.target as usize] +=
                                        excitation.phase as f64 * vt1[pair * columns + column + offset];
                                }
                            }
                        }
                        scatter
                    },
                )
                .reduce(
                    || vec![0.0f64; n_alpha * width],
                    |mut left, right| {
                        for (l, r) in left.iter_mut().zip(&right) {
                            *l += r;
                        }
                        left
                    },
                );
            out.par_chunks_mut(n_beta).enumerate().for_each(|(a, row)| {
                for (destination, value) in row[start..start + width].iter_mut().zip(&alpha_scatter[a * width..(a + 1) * width]) {
                    *destination += value;
                }
            });
            start += width;
        }
    }
}
