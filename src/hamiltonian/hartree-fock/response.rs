//! Matrix-free restricted Hartree-Fock orbital response.
//!
//! An MP2 gradient needs one perturbation-independent Z-vector solve. The
//! operator below reuses the production packed-ERI Coulomb and exchange build,
//! so the response equation automatically follows the same closed-shell
//! convention and parallel path as the SCF Fock matrix.

use anyhow::{bail, Result};
use ndarray::{s, Array2};

use crate::numeric::linalg::{Backend, LinAlg};

use super::matrices::build_fock_matrix;
use super::result::RhfResult;

/// Builds the closed-shell two-electron operator G(Q) for an arbitrary matrix.
///
/// Passing a zero one-electron matrix through the production Fock builder gives
/// exactly the Coulomb-minus-half-exchange convention used by RHF.
pub(crate) fn build_rhf_two_electron_operator(
    reference: &RhfResult,
    density: &Array2<f64>,
) -> Result<Array2<f64>> {
    let nao = reference.molecular_orbitals.nrows();
    if density.dim() != (nao, nao) {
        bail!("RHF two-electron response density has an unexpected dimension");
    }
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("RHF response requires retained packed AO ERIs"))?;
    build_fock_matrix(&Array2::<f64>::zeros((nao, nao)), density, packed)
}

/// Applies the RHF virtual-occupied orbital Hessian to one trial matrix.
pub(crate) fn apply_rhf_orbital_hessian(
    reference: &RhfResult,
    trial: &Array2<f64>,
) -> Result<Array2<f64>> {
    apply_rhf_orbital_hessian_with_operator(reference, trial, |density| {
        build_rhf_two_electron_operator(reference, density)
    })
}

/// Applies the RHF orbital Hessian with a caller-selected two-electron
/// response operator so an alternative backend can reuse the validated
/// orbital-space algebra without retaining four-centre ERIs.
pub(crate) fn apply_rhf_orbital_hessian_with_operator<F>(
    reference: &RhfResult,
    trial: &Array2<f64>,
    build_two_electron_operator: F,
) -> Result<Array2<f64>>
where
    F: Fn(&Array2<f64>) -> Result<Array2<f64>>,
{
    let nao = reference.molecular_orbitals.nrows();
    let nmo = reference.molecular_orbitals.ncols();
    let nocc = reference.occupied_orbitals;
    let nvir = nmo - nocc;
    if trial.dim() != (nvir, nocc) {
        bail!("RHF response trial matrix has an unexpected dimension");
    }
    let linalg = LinAlg::new(Backend::Auto)?;
    let occupied = reference.molecular_orbitals.slice(s![.., 0..nocc]);
    let virtuals = reference.molecular_orbitals.slice(s![.., nocc..nmo]);

    // First form Cvir z Cocc^T. Its transpose supplies the other half of the
    // symmetric response density. The factor two follows the spin-summed RHF
    // density convention used throughout the Fock builder.
    let virtual_times_trial = linalg.matmul_views(virtuals, trial.view());
    let half_density = linalg.matmul_transpose_right_views(virtual_times_trial.view(), occupied);
    let mut response_density = Array2::<f64>::zeros((nao, nao));
    for mu in 0..nao {
        for nu in 0..nao {
            response_density[(mu, nu)] = 2.0 * (half_density[(mu, nu)] + half_density[(nu, mu)]);
        }
    }

    let response_fock = build_two_electron_operator(&response_density)?;
    let projected_left = linalg.matmul_views(virtuals.t(), response_fock.view());
    let mut sigma = linalg.matmul_views(projected_left.view(), occupied);
    for a in 0..nvir {
        for i in 0..nocc {
            sigma[(a, i)] += (reference.orbital_energies[nocc + a] - reference.orbital_energies[i])
                * trial[(a, i)];
        }
    }
    Ok(sigma)
}

/// Orbital-energy-gap diagonal used by the response preconditioner.
pub(crate) fn rhf_orbital_hessian_gap_diagonal(reference: &RhfResult) -> Vec<f64> {
    let nocc = reference.occupied_orbitals;
    let nvir = reference.orbital_energies.len() - nocc;
    let mut diagonal = Vec::with_capacity(nvir * nocc);
    for a in 0..nvir {
        for i in 0..nocc {
            diagonal.push(reference.orbital_energies[nocc + a] - reference.orbital_energies[i]);
        }
    }
    diagonal
}
