//! RHF integral partition and ab initio CASCI driver.
//!
//! The frozen-core construction follows the conventional CASCI partition used
//! by PySCF's `h1e_for_cas`: build the closed-shell core density, add its
//! Coulomb/exchange potential to the one-electron Hamiltonian, and retain the
//! nuclear plus inactive-electron energy as a scalar.

use std::time::Instant;

use anyhow::{ensure, Context, Result};

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::molecule_integrals::PackedAoEri;

use super::common::{build_common_orbital_active_space_hamiltonian, solve_prepared_active_space};
use super::types::{
    AbInitioCasciActiveSpace, AbInitioCasciOptions, AbInitioCasciResult, RhfActiveSpaceHamiltonian,
};

/// Builds the exact active-space Hamiltonian from a converged RHF reference.
pub fn build_rhf_active_space_hamiltonian(
    reference: &RhfResult,
    ao_eris: &PackedAoEri,
    active_space: &AbInitioCasciActiveSpace,
    max_memory_mb: usize,
) -> Result<RhfActiveSpaceHamiltonian> {
    validate_reference(reference, ao_eris)?;
    let number_of_mos = reference.molecular_orbitals.ncols();
    let resolved =
        active_space.validate_and_resolve_rhf(number_of_mos, reference.occupied_orbitals)?;
    build_common_orbital_active_space_hamiltonian(
        &reference.molecular_orbitals,
        &reference.core_hamiltonian,
        reference.nuclear_repulsion_energy,
        ao_eris,
        resolved,
        max_memory_mb,
    )
}

/// Runs conventional ab initio CASCI with explicitly supplied packed AO ERIs.
pub fn restricted_hartree_fock_casci(
    reference: &RhfResult,
    ao_eris: &PackedAoEri,
    active_space: &AbInitioCasciActiveSpace,
    options: &AbInitioCasciOptions,
) -> Result<AbInitioCasciResult> {
    let wall_start = Instant::now();
    let prepared = build_rhf_active_space_hamiltonian(
        reference,
        ao_eris,
        active_space,
        options.max_memory_mb,
    )?;
    solve_prepared_active_space(reference.total_energy, prepared, options, wall_start)
}

/// Runs RHF-CASCI using exact packed AO ERIs retained by the RHF result.
pub fn restricted_hartree_fock_casci_from_result(
    reference: &RhfResult,
    active_space: &AbInitioCasciActiveSpace,
    options: &AbInitioCasciOptions,
) -> Result<AbInitioCasciResult> {
    let ao_eris = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .context("ab initio CASCI requires retained exact packed AO ERIs; a density-fitted reference must be accompanied by rebuilt exact integrals")?;
    restricted_hartree_fock_casci(reference, ao_eris, active_space, options)
}

fn validate_reference(reference: &RhfResult, ao_eris: &PackedAoEri) -> Result<()> {
    ensure!(
        reference.converged,
        "ab initio CASCI requires a converged RHF reference"
    );
    let (number_of_aos, number_of_mos) = reference.molecular_orbitals.dim();
    ensure!(
        number_of_aos > 0 && number_of_mos > 0,
        "RHF MO coefficient matrix is empty"
    );
    ensure!(
        reference.core_hamiltonian.dim() == (number_of_aos, number_of_aos),
        "RHF core Hamiltonian and MO coefficient dimensions do not match"
    );
    ensure!(
        ao_eris.number_of_aos() == number_of_aos,
        "packed AO ERIs and RHF MO coefficients do not match"
    );
    ensure!(
        reference.nuclear_repulsion_energy.is_finite(),
        "RHF nuclear-repulsion energy is not finite"
    );
    Ok(())
}
