use std::time::Instant;

use anyhow::{bail, Result};

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;

use super::super::{closed_shell_mp2, Mp2Options, Mp2Result};
use super::energy::evaluate_frozen_core_mp2;
use super::options::FrozenCoreMp2Options;
use super::orbital_spaces::FrozenCoreOrbitalSpaces;
use super::output::print_frozen_core_mp2_result;
use super::result::FrozenCoreMp2Result;

/// Computes a conventional restricted closed-shell frozen-core MP2 energy.
///
/// The RHF reference remains all-electron. Only the occupied orbitals entering
/// MP2 amplitudes and the `(ia|jb)` transformation are reduced. No gradient or
/// response intermediates are constructed here. The result retains the exact
/// orbital partition required by the future frozen-core gradient.
pub fn closed_shell_frozen_core_mp2(
    reference: &RhfResult,
    options: &FrozenCoreMp2Options,
) -> Result<FrozenCoreMp2Result> {
    options.validate()?;
    validate_reference(reference, options.denominator_tolerance)?;

    let total_orbitals = reference.molecular_orbitals.ncols();
    let orbital_spaces = FrozenCoreOrbitalSpaces::from_selection(
        &options.selection,
        reference.occupied_orbitals,
        total_orbitals,
    )?;

    // Preserve the exact established all-electron path for an empty selection.
    if orbital_spaces.is_all_electron() {
        let mp2 = closed_shell_mp2(
            reference,
            &Mp2Options {
                max_memory_mb: options.max_memory_mb,
                frozen_occupied_orbitals: 0,
                denominator_tolerance: options.denominator_tolerance,
                verbosity: 0,
            },
        )?;
        let result = FrozenCoreMp2Result {
            mp2,
            selection: options.selection.clone(),
            orbital_spaces,
        };
        if options.verbosity > 0 {
            print_frozen_core_mp2_result(&result, options);
        }
        return Ok(result);
    }

    let calculation_start = Instant::now();
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("frozen-core MP2 reference validation requires packed AO ERIs");
    let active_occupied = orbital_spaces.active_occupied().len();
    let active_virtual = orbital_spaces.active_virtual().len();

    let transformation_start = Instant::now();
    let occupied_virtual_eris = if let Some(active_range) = orbital_spaces.active_occupied_range() {
        transform_ao_eri_block_with_memory(
            packed,
            &reference.molecular_orbitals,
            active_range.clone(),
            reference.occupied_orbitals..total_orbitals,
            active_range,
            reference.occupied_orbitals..total_orbitals,
            options.max_memory_mb,
        )?
    } else {
        let compact_coefficients =
            orbital_spaces.compact_active_coefficients(&reference.molecular_orbitals)?;
        transform_ao_eri_block_with_memory(
            packed,
            &compact_coefficients,
            0..active_occupied,
            active_occupied..active_occupied + active_virtual,
            0..active_occupied,
            active_occupied..active_occupied + active_virtual,
            options.max_memory_mb,
        )?
    };
    let integral_transformation_seconds = transformation_start.elapsed().as_secs_f64();

    let energy_start = Instant::now();
    let components = evaluate_frozen_core_mp2(
        &occupied_virtual_eris,
        &reference.orbital_energies,
        &orbital_spaces,
        options.denominator_tolerance,
    )?;
    let energy_evaluation_seconds = energy_start.elapsed().as_secs_f64();
    let correlation_energy = components.opposite_spin + components.same_spin;
    let mp2 = Mp2Result {
        reference_energy: reference.total_energy,
        opposite_spin_correlation_energy: components.opposite_spin,
        same_spin_correlation_energy: components.same_spin,
        correlation_energy,
        total_energy: reference.total_energy + correlation_energy,
        frozen_occupied_orbitals: orbital_spaces.frozen_occupied().len(),
        correlated_occupied_orbitals: active_occupied,
        virtual_orbitals: active_virtual,
        excitation_terms: components.excitation_terms,
        smallest_denominator: components.smallest_denominator,
        integral_transformation_seconds,
        energy_evaluation_seconds,
        wall_time_seconds: calculation_start.elapsed().as_secs_f64(),
    };
    let result = FrozenCoreMp2Result {
        mp2,
        selection: options.selection.clone(),
        orbital_spaces,
    };
    if options.verbosity > 0 {
        print_frozen_core_mp2_result(&result, options);
    }
    Ok(result)
}

impl RhfResult {
    /// Applies the separate conventional frozen-core MP2 energy correction.
    pub fn closed_shell_frozen_core_mp2(
        &self,
        options: &FrozenCoreMp2Options,
    ) -> Result<FrozenCoreMp2Result> {
        closed_shell_frozen_core_mp2(self, options)
    }
}

fn validate_reference(reference: &RhfResult, denominator_tolerance: f64) -> Result<()> {
    if !reference.converged {
        bail!("frozen-core MP2 requires a converged RHF reference");
    }
    let (number_of_aos, number_of_mos) = reference.molecular_orbitals.dim();
    if number_of_aos == 0 || number_of_mos == 0 {
        bail!("frozen-core MP2 requires nonempty molecular-orbital coefficients");
    }
    if reference.orbital_energies.len() != number_of_mos {
        bail!("frozen-core MP2 orbital energies and molecular-orbital coefficients do not match");
    }
    if reference
        .orbital_energies
        .iter()
        .any(|energy| !energy.is_finite())
    {
        bail!("frozen-core MP2 orbital energies must all be finite");
    }
    if reference.occupied_orbitals == 0 || reference.occupied_orbitals >= number_of_mos {
        bail!("frozen-core MP2 requires occupied and virtual molecular orbitals");
    }
    let highest_occupied = reference.orbital_energies[reference.occupied_orbitals - 1];
    let lowest_virtual = reference.orbital_energies[reference.occupied_orbitals];
    if lowest_virtual - highest_occupied <= denominator_tolerance {
        bail!(
            "frozen-core MP2 requires a positive occupied-virtual energy gap larger than the denominator tolerance"
        );
    }
    if !reference.has_packed_ao_eris() {
        bail!(
            "frozen-core MP2 requires retained packed AO ERIs; do not use integral-direct RHF-only mode"
        );
    }
    if reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("packed AO ERIs were checked above")
        .number_of_aos()
        != number_of_aos
    {
        bail!("frozen-core MP2 packed AO ERIs and molecular-orbital coefficients do not match");
    }
    Ok(())
}
