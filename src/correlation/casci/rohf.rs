//! Common-spatial-orbital ROHF integral partition and CASCI driver.
//!
//! Frozen inactive orbitals are restricted to the doubly occupied ROHF space.
//! Singly occupied orbitals must remain active, after which the determinant
//! engine can solve any electron-conserving `(n_alpha, n_beta)` sector.

use std::time::Instant;

use anyhow::{ensure, Result};

use crate::hamiltonian::hartree_fock::RohfResult;
use crate::molecule_integrals::PackedAoEri;

use super::common::{build_common_orbital_active_space_hamiltonian, solve_prepared_active_space};
use super::types::{
    AbInitioCasciActiveSpace, AbInitioCasciOptions, AbInitioCasciResult, RohfActiveSpaceHamiltonian,
};

/// Builds an exact active-space Hamiltonian from common ROHF spatial orbitals.
pub fn build_rohf_active_space_hamiltonian(
    reference: &RohfResult,
    ao_eris: &PackedAoEri,
    active_space: &AbInitioCasciActiveSpace,
    max_memory_mb: usize,
) -> Result<RohfActiveSpaceHamiltonian> {
    validate_reference(reference, ao_eris)?;
    let number_of_mos = reference.molecular_orbitals.ncols();
    let resolved = active_space.validate_and_resolve_rohf(
        number_of_mos,
        reference.alpha_electrons,
        reference.beta_electrons,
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

/// Runs conventional CASCI from a converged common-orbital ROHF reference.
///
/// ROHF results do not retain exact packed AO ERIs. Callers can construct them
/// with [`crate::hamiltonian::hartree_fock::build_packed_eris_for_reference`]
/// using the same basis representation as the ROHF calculation.
pub fn restricted_open_shell_hartree_fock_casci(
    reference: &RohfResult,
    ao_eris: &PackedAoEri,
    active_space: &AbInitioCasciActiveSpace,
    options: &AbInitioCasciOptions,
) -> Result<AbInitioCasciResult> {
    let wall_start = Instant::now();
    let prepared = build_rohf_active_space_hamiltonian(
        reference,
        ao_eris,
        active_space,
        options.max_memory_mb,
    )?;
    solve_prepared_active_space(reference.total_energy, prepared, options, wall_start)
}

fn validate_reference(reference: &RohfResult, ao_eris: &PackedAoEri) -> Result<()> {
    ensure!(
        reference.converged,
        "ab initio CASCI requires a converged ROHF reference"
    );
    let (number_of_aos, number_of_mos) = reference.molecular_orbitals.dim();
    ensure!(
        number_of_aos > 0 && number_of_mos > 0,
        "ROHF MO coefficient matrix is empty"
    );
    ensure!(
        reference.core_hamiltonian.dim() == (number_of_aos, number_of_aos),
        "ROHF core Hamiltonian and MO coefficient dimensions do not match"
    );
    ensure!(
        ao_eris.number_of_aos() == number_of_aos,
        "packed AO ERIs and ROHF MO coefficients do not match"
    );
    ensure!(
        reference.closed_orbitals == reference.beta_electrons
            && reference.open_orbitals == reference.alpha_electrons - reference.beta_electrons,
        "ROHF occupation metadata are internally inconsistent"
    );
    ensure!(
        reference.nuclear_repulsion_energy.is_finite(),
        "ROHF nuclear-repulsion energy is not finite"
    );
    Ok(())
}
