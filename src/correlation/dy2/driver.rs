use std::time::Instant;

use anyhow::{bail, Result};

use crate::correlation::mp2::energy::evaluate_closed_shell_mp2;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;

use super::options::{DenominatorModel, DressedOrbitalSelection, Dy2Options};
use super::output::print_dy2_result;
use super::result::Dy2Result;
use super::self_energy::ConventionalSelfEnergy;
use super::solver::{solve_dyson_roots, solve_one_shot_roots};
use super::spectrum::{QuasiparticleSpectrum, RootStatus};

/// Computes the closed-shell MP2-MP2 or DY2 correlation correction.
///
/// The reference must be a converged canonical restricted Hartree-Fock result
/// with retained packed AO electron-repulsion integrals, exactly as required by
/// conventional [`closed_shell_mp2`](crate::correlation::mp2::closed_shell_mp2).
/// The denominator model in `options` selects which of the two dressed methods
/// is evaluated; passing [`DenominatorModel::HartreeFock`] reproduces
/// conventional MP2 through the same code path and is used as a regression
/// oracle rather than as a production entry point.
pub fn closed_shell_dy2(
    reference: &RhfResult,
    denominator_model: DenominatorModel,
    options: &Dy2Options,
) -> Result<Dy2Result> {
    options.validate()?;
    validate_reference(reference, options)?;
    let calculation_start = Instant::now();

    let spectrum = match denominator_model {
        DenominatorModel::HartreeFock => {
            hartree_fock_spectrum(reference, options.frozen_occupied_orbitals)
        }
        DenominatorModel::Mp2OneShot | DenominatorModel::Dyson2 => {
            let root_start = Instant::now();
            let ao_eris = reference
                .packed_ao_electron_repulsion_integrals
                .as_ref()
                .expect("DY2 reference validation requires packed AO ERIs");
            let dressed = dressed_orbital_range(reference, options)?;
            let backend = ConventionalSelfEnergy::build(
                ao_eris,
                &reference.molecular_orbitals,
                &reference.orbital_energies,
                reference.occupied_orbitals,
                options.frozen_occupied_orbitals,
                dressed,
                options.max_memory_mb,
            )?;
            let spectrum = if denominator_model == DenominatorModel::Mp2OneShot {
                solve_one_shot_roots(
                    &backend,
                    &reference.orbital_energies,
                    reference.occupied_orbitals,
                    options,
                )?
            } else {
                solve_dyson_roots(
                    &backend,
                    &reference.orbital_energies,
                    reference.occupied_orbitals,
                    options,
                )?
            };
            let root_solution_seconds = root_start.elapsed().as_secs_f64();
            (spectrum, root_solution_seconds)
        }
    };
    let (spectrum, root_solution_seconds) = spectrum;

    let transformation_start = Instant::now();
    let number_of_mos = reference.molecular_orbitals.ncols();
    let occupied_virtual_eris = transform_ao_eri_block_with_memory(
        reference
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .expect("DY2 reference validation requires packed AO ERIs"),
        &reference.molecular_orbitals,
        options.frozen_occupied_orbitals..reference.occupied_orbitals,
        reference.occupied_orbitals..number_of_mos,
        options.frozen_occupied_orbitals..reference.occupied_orbitals,
        reference.occupied_orbitals..number_of_mos,
        options.max_memory_mb,
    )?;
    let integral_transformation_seconds = transformation_start.elapsed().as_secs_f64();

    let energy_start = Instant::now();
    let hartree_fock_components = evaluate_closed_shell_mp2(
        &occupied_virtual_eris,
        &reference.orbital_energies,
        reference.occupied_orbitals,
        options.frozen_occupied_orbitals,
        options.denominator_tolerance,
    )?;
    let dressed_components = evaluate_closed_shell_mp2(
        &occupied_virtual_eris,
        &spectrum.quasiparticle_energies,
        reference.occupied_orbitals,
        options.frozen_occupied_orbitals,
        options.denominator_tolerance,
    )?;
    let energy_evaluation_seconds = energy_start.elapsed().as_secs_f64();

    let wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    let correlation_energy = dressed_components.opposite_spin + dressed_components.same_spin;
    let result = Dy2Result {
        denominator_model,
        dressed_orbital_selection: options.dressed_orbitals,
        reference_energy: reference.total_energy,
        opposite_spin_correlation_energy: dressed_components.opposite_spin,
        same_spin_correlation_energy: dressed_components.same_spin,
        correlation_energy,
        total_energy: reference.total_energy + correlation_energy,
        spectrum,
        frozen_occupied_orbitals: options.frozen_occupied_orbitals,
        correlated_occupied_orbitals: reference.occupied_orbitals
            - options.frozen_occupied_orbitals,
        virtual_orbitals: reference.orbital_energies.len() - reference.occupied_orbitals,
        excitation_terms: dressed_components.excitation_terms,
        smallest_dressed_denominator: dressed_components.smallest_denominator,
        smallest_hartree_fock_denominator: hartree_fock_components.smallest_denominator,
        integral_transformation_seconds,
        root_solution_seconds,
        energy_evaluation_seconds,
        wall_time_seconds,
    };

    if options.verbosity > 0 {
        print_dy2_result(&result, options);
    }
    Ok(result)
}

impl RhfResult {
    /// Convenience method for applying closed-shell DY2/MP2-MP2 to this reference.
    pub fn closed_shell_dy2(
        &self,
        denominator_model: DenominatorModel,
        options: &Dy2Options,
    ) -> Result<Dy2Result> {
        closed_shell_dy2(self, denominator_model, options)
    }
}

/// Builds the trivial spectrum for the undressed unit-test oracle path.
///
/// Every shift is exactly zero, so the dressed energy assembly is fed the
/// identical orbital-energy array that conventional MP2 would use, giving
/// bit-for-bit agreement through the shared contraction.
fn hartree_fock_spectrum(
    reference: &RhfResult,
    frozen_occupied_orbitals: usize,
) -> (QuasiparticleSpectrum, f64) {
    let number_of_mos = reference.orbital_energies.len();
    let spectrum = QuasiparticleSpectrum {
        hartree_fock_energies: reference.orbital_energies.clone(),
        quasiparticle_energies: reference.orbital_energies.clone(),
        shifts: vec![0.0; number_of_mos],
        residuals: vec![0.0; number_of_mos],
        z_factors: vec![1.0; number_of_mos],
        nearest_pole_distances: vec![f64::INFINITY; number_of_mos],
        converged_at_iteration: vec![0; number_of_mos],
        status: vec![RootStatus::Undressed; number_of_mos],
        frozen_occupied_orbitals,
        // No orbital carries a solved root on this path, so the dressed range
        // is empty and every diagnostic that iterates it is trivially empty.
        first_dressed_orbital: frozen_occupied_orbitals,
        dressed_orbitals: 0,
        occupied_orbitals: reference.occupied_orbitals,
        self_energy_passes: 0,
        continuation_stages: 0,
    };
    (spectrum, 0.0)
}

/// Resolves the requested dressed-orbital selection into a contiguous
/// molecular-orbital range.
///
/// All three selections are contiguous: the occupied-only variants end at the
/// highest occupied orbital, and the outer-valence variant simply moves the
/// start upward to the first occupied orbital above the energy threshold.
fn dressed_orbital_range(
    reference: &RhfResult,
    options: &Dy2Options,
) -> Result<std::ops::Range<usize>> {
    let number_of_mos = reference.orbital_energies.len();
    let frozen = options.frozen_occupied_orbitals;
    let occupied = reference.occupied_orbitals;
    let range = match options.dressed_orbitals {
        DressedOrbitalSelection::OccupiedAndVirtual => frozen..number_of_mos,
        DressedOrbitalSelection::OccupiedOnly => frozen..occupied,
        DressedOrbitalSelection::OuterValenceOccupied {
            minimum_orbital_energy,
        } => {
            let start = (frozen..occupied)
                .find(|orbital| reference.orbital_energies[*orbital] > minimum_orbital_energy)
                .unwrap_or(occupied);
            start..occupied
        }
    };
    if range.start >= range.end {
        bail!(
            "the requested DY2 dressed-orbital selection ({}) leaves no orbital to dress for \
             this reference; with an outer-valence threshold, lower it toward the core",
            options.dressed_orbitals.label()
        );
    }
    Ok(range)
}

/// Checks that the reference contains a complete canonical closed-shell orbital
/// set with retained packed AO ERIs, exactly as conventional MP2 requires.
fn validate_reference(reference: &RhfResult, options: &Dy2Options) -> Result<()> {
    if !reference.converged {
        bail!("closed-shell DY2/MP2-MP2 requires a converged RHF reference");
    }

    let (number_of_aos, number_of_mos) = reference.molecular_orbitals.dim();
    if number_of_aos == 0 || number_of_mos == 0 {
        bail!("closed-shell DY2/MP2-MP2 requires nonempty molecular-orbital coefficients");
    }
    if reference.orbital_energies.len() != number_of_mos {
        bail!("DY2/MP2-MP2 orbital energies and molecular-orbital coefficients do not match");
    }
    if reference
        .orbital_energies
        .iter()
        .any(|energy| !energy.is_finite())
    {
        bail!("DY2/MP2-MP2 orbital energies must all be finite");
    }
    if reference.occupied_orbitals == 0 {
        bail!("closed-shell DY2/MP2-MP2 requires at least one occupied spatial orbital");
    }
    if reference.occupied_orbitals >= number_of_mos {
        bail!("closed-shell DY2/MP2-MP2 requires at least one virtual spatial orbital");
    }
    if options.frozen_occupied_orbitals >= reference.occupied_orbitals {
        bail!(
            "DY2/MP2-MP2 frozen occupied count {} must be smaller than the RHF occupied count {}",
            options.frozen_occupied_orbitals,
            reference.occupied_orbitals
        );
    }
    if !reference.has_packed_ao_eris() {
        bail!(
            "closed-shell DY2/MP2-MP2 requires retained packed AO ERIs; do not use integral-direct RHF-only mode"
        );
    }
    if reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("packed AO ERIs were checked above")
        .number_of_aos()
        != number_of_aos
    {
        bail!("DY2/MP2-MP2 packed AO ERIs and molecular-orbital coefficients do not match");
    }

    let highest_occupied = reference.orbital_energies[reference.occupied_orbitals - 1];
    let lowest_virtual = reference.orbital_energies[reference.occupied_orbitals];
    if lowest_virtual - highest_occupied <= options.denominator_tolerance {
        bail!(
            "closed-shell DY2/MP2-MP2 requires a positive occupied-virtual energy gap larger than the denominator tolerance"
        );
    }
    Ok(())
}
