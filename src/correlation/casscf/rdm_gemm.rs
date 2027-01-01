//! The spin-summed 1- and 2-RDM from one matrix product per state.
//!
//! ```text
//! e1[(p,q), :] = E_pq |Psi>                       n^2 vectors, one pass each
//! <E_pq E_rs>  = (E_qp Psi) . (E_rs Psi)          = [e1 e1^T]_{(q,p),(r,s)}
//! Gamma_pqrs   = <E_pq E_rs> - d_qr gamma_ps
//! ```
//!
//! The default builder ([`super::rdm::reduced_density_matrices`]) forms
//! `E_rs|Psi>` for one `(r,s)` at a time and contracts it by scanning the whole
//! excitation table, which is `n^2` full scans per density: 10 s per CASSCF
//! iteration at CAS(12,12), half the CASSCF wall time. Here the `n^2` vectors
//! are built once and the contraction is a single OpenBLAS `dgemm`; the price
//! is holding `n^2 x N_det` doubles (1 GB at CAS(12,12)), so the dispatcher
//! only takes this path when that fits.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};

use super::rdm::{apply_single_excitation, ActiveSpaceRdms, WeightedState};
use super::strings::ExcitationTable;
use crate::correlation::xtb_correlation_methods::casci::Determinant;
use crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed;

/// Largest `n^2 x N_det` block this path allocates, bytes.
pub const MEMORY_LIMIT_BYTES: usize = 2 * 1024 * 1024 * 1024;

pub fn fits(n_orbitals: usize, n_det: usize) -> bool {
    n_orbitals * n_orbitals * n_det * 8 <= MEMORY_LIMIT_BYTES
}

pub fn reduced_density_matrices_gemm(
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
    let mut gamma = Array2::<f64>::zeros((n, n));
    let mut two = Array4::<f64>::zeros((n, n, n, n));
    let mut e1 = vec![0.0; n2 * n_det];
    let mut overlap = vec![0.0; n2 * n2];
    for state in states {
        ensure!(state.ci_vector.len() == n_det, "CI vector does not match the determinant space");
        for (pq, row) in e1.chunks_mut(n_det).enumerate() {
            apply_single_excitation(state.ci_vector, &alpha, &beta, pq / n, pq % n, row);
        }
        row_major_matrix_product_right_transposed(n2, n_det, n2, &e1, &e1, &mut overlap);
        for p in 0..n {
            for q in 0..n {
                let row = &e1[(p * n + q) * n_det..(p * n + q + 1) * n_det];
                let value: f64 = row.iter().zip(state.ci_vector).map(|(a, b)| a * b).sum();
                gamma[(p, q)] += state.weight * value;
            }
        }
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        two[(p, q, r, s)] += state.weight * overlap[(q * n + p) * n2 + r * n + s];
                    }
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
