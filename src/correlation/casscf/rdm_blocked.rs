//! The spin-summed 1- and 2-RDM summed over blocks of determinants.
//!
//! ```text
//! X1[I, pq]   = <I|E_pq|Psi>                      gathered per block from Psi
//! gamma_pq    = sum_I Psi_I X1[I, pq]
//! <E_pq E_rs> = sum_I X1[I, qp] X1[I, rs]         = [X1^T X1]_{(q,p),(r,s)}
//! Gamma_pqrs  = <E_pq E_rs> - d_qr gamma_ps
//! ```
//!
//! The same products as [`super::rdm_gemm`], without its `n^2 x N_det` array
//! (1 GB at CAS(12,12)): the workspace is one `block x n^2` panel and one
//! `n^2 x n^2` accumulator per work group, and the inner dimension of each
//! `dgemm` is a block of determinants.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};
use rayon::prelude::*;

use super::determinant_block_gather::gather_single_excitations;
use super::rdm::{ActiveSpaceRdms, WeightedState};
use super::strings::ExcitationTable;
use crate::correlation::xtb_correlation_methods::casci::Determinant;
use crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed;

/// Determinants per block.
const BLOCK: usize = 512;

pub fn reduced_density_matrices_blocked(
    states: &[WeightedState],
    determinants: &[Determinant],
    n_orbitals: usize,
) -> Result<ActiveSpaceRdms> {
    let n = n_orbitals;
    let n2 = n * n;
    let first = determinants.first().ok_or_else(|| anyhow::anyhow!("no determinants"))?;
    let alpha = ExcitationTable::build(n, first.alpha_bits.count_ones() as usize)?;
    let beta = ExcitationTable::build(n, first.beta_bits.count_ones() as usize)?;
    let n_det = alpha.len() * beta.len();
    ensure!(n_det == determinants.len(), "determinant list does not match the string tables");
    let block = BLOCK.min(n_det);
    let n_blocks = n_det.div_ceil(block);
    let n_groups = (2 * rayon::current_num_threads().max(1)).min(n_blocks).max(1);

    let mut gamma = vec![0.0; n2];
    let mut overlap = vec![0.0; n2 * n2];
    let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
    for state in states {
        ensure!(state.ci_vector.len() == n_det, "CI vector does not match the determinant space");
        let psi = state.ci_vector;
        let parts: Vec<(Vec<f64>, Vec<f64>)> = (0..n_groups)
            .into_par_iter()
            .map(|group| {
                let mut part_gamma = vec![0.0; n2];
                let mut part_overlap = vec![0.0; n2 * n2];
                let mut x1 = vec![0.0; block * n2];
                let mut product = vec![0.0; n2 * n2];
                let mut b = group;
                while b < n_blocks {
                    let start = b * block;
                    let end = (start + block).min(n_det);
                    let width = end - start;
                    let x1 = &mut x1[..width * n2];
                    gather_single_excitations(psi, &alpha, &beta, start, end, x1);
                    for (local, row) in x1.chunks(n2).enumerate() {
                        let weight = psi[start + local];
                        for (target, value) in part_gamma.iter_mut().zip(row) {
                            *target += weight * value;
                        }
                    }
                    row_major_matrix_product_left_transposed(width, n2, n2, x1, x1, &mut product);
                    for (target, value) in part_overlap.iter_mut().zip(&product) {
                        *target += value;
                    }
                    b += n_groups;
                }
                (part_gamma, part_overlap)
            })
            .collect();
        for (part_gamma, part_overlap) in parts {
            for (target, value) in gamma.iter_mut().zip(&part_gamma) {
                *target += state.weight * value;
            }
            for (target, value) in overlap.iter_mut().zip(&part_overlap) {
                *target += state.weight * value;
            }
        }
    }
    let gamma = Array2::from_shape_vec((n, n), gamma)?;
    let mut two = Array4::<f64>::zeros((n, n, n, n));
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    two[(p, q, r, s)] = overlap[(q * n + p) * n2 + r * n + s];
                }
            }
        }
    }
    for p in 0..n {
        for q in 0..n {
            for s in 0..n {
                two[(p, q, q, s)] -= gamma[(p, s)];
            }
        }
    }
    Ok(ActiveSpaceRdms {
        one_particle: gamma,
        two_particle: two,
        n_orbitals: n,
    })
}


/// The symmetrised transition densities between `bra` and `ket`,
/// `<bra|E|ket> + <ket|E|bra>` and the same for `e_pqrs = E_pq E_rs - d_qr E_ps`:
/// the first-order change of `gamma`, `Gamma` when the CI vector `ket` moves
/// by `bra` (with `bra` orthogonal to `ket`). Same blocks as
/// [`reduced_density_matrices_blocked`], two gathers per block.
pub fn transition_density_matrices_blocked(
    bra: &[f64],
    ket: &[f64],
    determinants: &[Determinant],
    n_orbitals: usize,
) -> Result<ActiveSpaceRdms> {
    let n = n_orbitals;
    let n2 = n * n;
    let first = determinants.first().ok_or_else(|| anyhow::anyhow!("no determinants"))?;
    let alpha = ExcitationTable::build(n, first.alpha_bits.count_ones() as usize)?;
    let beta = ExcitationTable::build(n, first.beta_bits.count_ones() as usize)?;
    let n_det = alpha.len() * beta.len();
    ensure!(bra.len() == n_det && ket.len() == n_det, "vectors do not match the determinant space");
    let block = BLOCK.min(n_det);
    let n_blocks = n_det.div_ceil(block);
    let n_groups = (2 * rayon::current_num_threads().max(1)).min(n_blocks).max(1);
    let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
    let parts: Vec<(Vec<f64>, Vec<f64>)> = (0..n_groups)
        .into_par_iter()
        .map(|group| {
            let mut part_gamma = vec![0.0; n2];
            let mut part_overlap = vec![0.0; n2 * n2];
            let mut x_ket = vec![0.0; block * n2];
            let mut x_bra = vec![0.0; block * n2];
            let mut product = vec![0.0; n2 * n2];
            let mut b = group;
            while b < n_blocks {
                let start = b * block;
                let end = (start + block).min(n_det);
                let width = end - start;
                let x_ket = &mut x_ket[..width * n2];
                let x_bra = &mut x_bra[..width * n2];
                gather_single_excitations(ket, &alpha, &beta, start, end, x_ket);
                gather_single_excitations(bra, &alpha, &beta, start, end, x_bra);
                for local in 0..width {
                    let (wb, wk) = (bra[start + local], ket[start + local]);
                    let (rk, rb) = (&x_ket[local * n2..(local + 1) * n2], &x_bra[local * n2..(local + 1) * n2]);
                    for (target, (vk, vb)) in part_gamma.iter_mut().zip(rk.iter().zip(rb)) {
                        *target += wb * vk + wk * vb;
                    }
                }
                // [X_bra^T X_ket + X_ket^T X_bra]
                row_major_matrix_product_left_transposed(width, n2, n2, x_bra, x_ket, &mut product);
                for (target, value) in part_overlap.iter_mut().zip(&product) {
                    *target += value;
                }
                row_major_matrix_product_left_transposed(width, n2, n2, x_ket, x_bra, &mut product);
                for (target, value) in part_overlap.iter_mut().zip(&product) {
                    *target += value;
                }
                b += n_groups;
            }
            (part_gamma, part_overlap)
        })
        .collect();
    let mut gamma = vec![0.0; n2];
    let mut overlap = vec![0.0; n2 * n2];
    for (part_gamma, part_overlap) in parts {
        for (target, value) in gamma.iter_mut().zip(&part_gamma) {
            *target += value;
        }
        for (target, value) in overlap.iter_mut().zip(&part_overlap) {
            *target += value;
        }
    }
    let gamma = Array2::from_shape_vec((n, n), gamma)?;
    let mut two = Array4::<f64>::zeros((n, n, n, n));
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    two[(p, q, r, s)] = overlap[(q * n + p) * n2 + r * n + s];
                }
            }
        }
    }
    for p in 0..n {
        for q in 0..n {
            for s in 0..n {
                two[(p, q, q, s)] -= gamma[(p, s)];
            }
        }
    }
    Ok(ActiveSpaceRdms {
        one_particle: gamma,
        two_particle: two,
        n_orbitals: n,
    })
}
