use std::time::Instant;

use anyhow::{bail, Result};

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;

use super::energy::evaluate_closed_shell_mp2;
use super::options::Mp2Options;
use super::output::print_mp2_result;
use super::result::Mp2Result;

/// Computes the canonical restricted closed-shell MP2 correlation correction.
///
/// The reference must be a converged result from the molecular RHF driver. The
/// AO electron-repulsion tensor retained by that result is transformed only into
/// the occupied-virtual block needed by MP2. No integral is evaluated again.
///
/// The returned total energy is the RHF total energy plus the all-electron or
/// explicitly frozen-core MP2 correlation energy selected by the options.
pub fn closed_shell_mp2(reference: &RhfResult, options: &Mp2Options) -> Result<Mp2Result> {
    if options.frozen_occupied_orbitals > 0 {
        let frozen_result = super::frozen_core::closed_shell_frozen_core_mp2(
            reference,
            &super::frozen_core::FrozenCoreMp2Options {
                max_memory_mb: options.max_memory_mb,
                selection: super::frozen_core::FrozenCoreSelection::LowestOccupied(
                    options.frozen_occupied_orbitals,
                ),
                denominator_tolerance: options.denominator_tolerance,
                verbosity: options.verbosity,
            },
        )?;
        return Ok(frozen_result.mp2);
    }
    options.validate()?;
    validate_reference(reference, options)?;
    let calculation_start = Instant::now();

    let transformation_start = Instant::now();
    let number_of_mos = reference.molecular_orbitals.ncols();
    let occupied_virtual_eris = transform_ao_eri_block_with_memory(
        reference
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .expect("MP2 reference validation requires packed AO ERIs"),
        &reference.molecular_orbitals,
        options.frozen_occupied_orbitals..reference.occupied_orbitals,
        reference.occupied_orbitals..number_of_mos,
        options.frozen_occupied_orbitals..reference.occupied_orbitals,
        reference.occupied_orbitals..number_of_mos,
        options.max_memory_mb,
    )?;
    let integral_transformation_seconds = transformation_start.elapsed().as_secs_f64();

    let energy_start = Instant::now();

    let components = evaluate_closed_shell_mp2(
        &occupied_virtual_eris,
        &reference.orbital_energies,
        reference.occupied_orbitals,
        options.frozen_occupied_orbitals,
        options.denominator_tolerance,
    )?;
    let energy_evaluation_seconds = energy_start.elapsed().as_secs_f64();

    let wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    let correlation_energy = components.opposite_spin + components.same_spin;
    let result = Mp2Result {
        reference_energy: reference.total_energy,
        opposite_spin_correlation_energy: components.opposite_spin,
        same_spin_correlation_energy: components.same_spin,
        correlation_energy,
        total_energy: reference.total_energy + correlation_energy,
        frozen_occupied_orbitals: options.frozen_occupied_orbitals,
        correlated_occupied_orbitals: reference.occupied_orbitals
            - options.frozen_occupied_orbitals,
        virtual_orbitals: reference.orbital_energies.len() - reference.occupied_orbitals,
        excitation_terms: components.excitation_terms,
        smallest_denominator: components.smallest_denominator,
        integral_transformation_seconds,
        energy_evaluation_seconds,
        wall_time_seconds,
    };

    if options.verbosity > 0 {
        print_mp2_result(&result, options);
    }
    Ok(result)
}

impl RhfResult {
    /// Convenience method for applying closed-shell MP2 to this RHF reference.
    pub fn closed_shell_mp2(&self, options: &Mp2Options) -> Result<Mp2Result> {
        closed_shell_mp2(self, options)
    }
}

/// Checks that the reference contains a complete canonical closed-shell orbital set.
fn validate_reference(reference: &RhfResult, options: &Mp2Options) -> Result<()> {
    if !reference.converged {
        bail!("closed-shell MP2 requires a converged RHF reference");
    }

    let (number_of_aos, number_of_mos) = reference.molecular_orbitals.dim();
    if number_of_aos == 0 || number_of_mos == 0 {
        bail!("closed-shell MP2 requires nonempty molecular-orbital coefficients");
    }
    if reference.orbital_energies.len() != number_of_mos {
        bail!("MP2 orbital energies and molecular-orbital coefficients do not match");
    }
    if reference
        .orbital_energies
        .iter()
        .any(|energy| !energy.is_finite())
    {
        bail!("MP2 orbital energies must all be finite");
    }
    if reference.occupied_orbitals == 0 {
        bail!("closed-shell MP2 requires at least one occupied spatial orbital");
    }
    if reference.occupied_orbitals >= number_of_mos {
        bail!("closed-shell MP2 requires at least one virtual spatial orbital");
    }
    if options.frozen_occupied_orbitals >= reference.occupied_orbitals {
        bail!(
            "MP2 frozen occupied count {} must be smaller than the RHF occupied count {}",
            options.frozen_occupied_orbitals,
            reference.occupied_orbitals
        );
    }
    if !reference.has_packed_ao_eris() {
        bail!(
            "closed-shell MP2 requires retained packed AO ERIs; do not use integral-direct RHF-only mode"
        );
    }
    if reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("packed AO ERIs were checked above")
        .number_of_aos()
        != number_of_aos
    {
        bail!("MP2 packed AO ERIs and molecular-orbital coefficients do not match");
    }

    let highest_occupied = reference.orbital_energies[reference.occupied_orbitals - 1];
    let lowest_virtual = reference.orbital_energies[reference.occupied_orbitals];
    if lowest_virtual - highest_occupied <= options.denominator_tolerance {
        bail!(
            "closed-shell MP2 requires a positive occupied-virtual energy gap larger than the denominator tolerance"
        );
    }
    Ok(())
}
