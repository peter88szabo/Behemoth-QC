//! CASCI from restricted Kohn--Sham orbitals.
//!
//! RKS supplies a converged orthonormal common-spatial-orbital basis and its
//! closed-shell occupation only. The active Hamiltonian is always rebuilt from
//! the physical one- and two-electron operators; neither `V_xc` nor `E_xc` is
//! inserted into the CI Hamiltonian.

use std::time::Instant;

use anyhow::{ensure, Result};

use crate::correlation::dft::RksResult;
use crate::molecule_integrals::PackedAoEri;

use super::common::{
    build_common_orbital_active_space_hamiltonian, closed_shell_reference_determinant_energy,
    solve_prepared_active_space,
};
use super::types::{
    AbInitioCasciActiveSpace, AbInitioCasciOptions, AbInitioCasciResult, RksActiveSpaceHamiltonian,
};

/// CASCI result from RKS orbitals with both non-equivalent reference energies.
#[derive(Debug, Clone)]
pub struct RksCasciResult {
    /// Conventional CASCI result. Its `reference_energy` is the expectation of
    /// the CASCI Hamiltonian in the closed-shell KS determinant, so
    /// `correlation_energy` is the variational CI lowering from that determinant.
    pub result: AbInitioCasciResult,
    /// Reported RKS total energy, including any geometry-only D3/D4/gCP term.
    pub rks_reference_energy: f64,
    /// Geometry-only correction included in `rks_reference_energy`; it is not
    /// part of the electronic CASCI Hamiltonian.
    pub rks_molecular_correction_energy: f64,
}

/// Builds an exact active-space Hamiltonian in converged RKS orbitals.
pub fn build_rks_active_space_hamiltonian(
    reference: &RksResult,
    ao_eris: &PackedAoEri,
    active_space: &AbInitioCasciActiveSpace,
    max_memory_mb: usize,
) -> Result<RksActiveSpaceHamiltonian> {
    validate_reference(reference, ao_eris)?;
    let resolved = active_space.validate_and_resolve_rhf(
        reference.molecular_orbitals.ncols(),
        reference.occupied_orbitals,
    )?;
    build_common_orbital_active_space_hamiltonian(
        &reference.molecular_orbitals,
        &reference.core_hamiltonian,
        reference.nuclear_repulsion_energy,
        ao_eris,
        resolved,
        max_memory_mb,
    )
}

/// Runs exact-Hamiltonian CASCI in a converged RKS orbital basis.
pub fn restricted_kohn_sham_casci(
    reference: &RksResult,
    ao_eris: &PackedAoEri,
    active_space: &AbInitioCasciActiveSpace,
    options: &AbInitioCasciOptions,
) -> Result<RksCasciResult> {
    let wall_start = Instant::now();
    let prepared = build_rks_active_space_hamiltonian(
        reference,
        ao_eris,
        active_space,
        options.max_memory_mb,
    )?;
    let determinant_energy =
        closed_shell_reference_determinant_energy(&prepared, reference.occupied_orbitals)?;
    let result = solve_prepared_active_space(determinant_energy, prepared, options, wall_start)?;
    Ok(RksCasciResult {
        result,
        rks_reference_energy: reference.total_energy,
        rks_molecular_correction_energy: reference.molecular_corrections.energy,
    })
}

fn validate_reference(reference: &RksResult, ao_eris: &PackedAoEri) -> Result<()> {
    ensure!(
        reference.converged,
        "CASCI requires a converged RKS reference"
    );
    let (number_of_aos, number_of_mos) = reference.molecular_orbitals.dim();
    ensure!(
        number_of_aos > 0 && number_of_mos > 0,
        "RKS MO coefficient matrix is empty"
    );
    ensure!(
        reference.occupied_orbitals <= number_of_mos,
        "RKS occupied-orbital count exceeds the MO dimension"
    );
    ensure!(
        reference.core_hamiltonian.dim() == (number_of_aos, number_of_aos),
        "RKS core Hamiltonian and MO coefficient dimensions do not match"
    );
    ensure!(
        ao_eris.number_of_aos() == number_of_aos,
        "packed AO ERIs and RKS MO coefficients do not match"
    );
    ensure!(
        reference.nuclear_repulsion_energy.is_finite(),
        "RKS nuclear-repulsion energy is not finite"
    );
    Ok(())
}
