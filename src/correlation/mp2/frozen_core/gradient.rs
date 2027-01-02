//! Conventional restricted frozen-core MP2 analytical nuclear gradient.
//!
//! A nonempty frozen selection follows the frozen-orbital stationary
//! Lagrangian. An empty selection delegates directly to the established
//! all-electron gradient implementation, which remains an independent and
//! exact fallback path.

use std::time::Instant;

use anyhow::Result;

use crate::correlation::mp2::effective_two_particle_density::Mp2EffectiveTwoParticleDensity;
use crate::correlation::mp2::{
    closed_shell_mp2_gradient, Mp2GradientOptions, Mp2GradientResult, Mp2Options, Mp2Result,
};
use crate::hamiltonian::hartree_fock::{
    build_nuclear_repulsion_gradient, RhfBasisRepresentation, RhfEriAlgorithm, RhfResult,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::one_electron_derivative_contraction::contract_one_electron_derivatives;
use crate::molecule::Molecule;

use super::gradient_intermediates::build_frozen_core_gradient_intermediates;
use super::gradient_output::print_frozen_core_gradient_result;
use super::gradient_pairs::FrozenCoreGradientPairs;
use super::gradient_result::FrozenCoreMp2GradientResult;
use super::options::FrozenCoreMp2Options;
use super::orbital_spaces::FrozenCoreOrbitalSpaces;

/// Nonempty-core branch of the relaxed MP2 density. The caller validates
/// the RHF reference and options. Freeze the lowest spatial orbitals only
/// in the amplitudes and retain the core-active term in the response.
/// Return the spin-summed AO density and correlation energy in hartree.
pub(in crate::correlation::mp2) fn frozen_core_mp2_density(
    reference: &RhfResult,
    options: &Mp2Options,
    response: &Mp2GradientOptions,
) -> Result<(ndarray::Array2<f64>, f64)> {
    let spaces = FrozenCoreOrbitalSpaces::from_selection(
        &super::FrozenCoreSelection::LowestOccupied(options.frozen_occupied_orbitals),
        reference.occupied_orbitals,
        reference.molecular_orbitals.ncols(),
    )?;
    let pairs = FrozenCoreGradientPairs::build(
        reference,
        &spaces,
        options.denominator_tolerance,
        options.max_memory_mb,
    )?;
    let stationary = build_frozen_core_gradient_intermediates(
        reference,
        &pairs,
        response,
        options.denominator_tolerance,
        options.max_memory_mb,
    )?;
    Ok((stationary.delta, pairs.correlation_energy()))
}

/// Evaluates a conventional closed-shell frozen-core MP2 analytical gradient.
pub fn closed_shell_frozen_core_mp2_gradient(
    molecule: &mut Molecule,
    reference: &RhfResult,
    mp2_options: &FrozenCoreMp2Options,
    gradient_options: &Mp2GradientOptions,
) -> Result<FrozenCoreMp2GradientResult> {
    mp2_options.validate()?;
    gradient_options.validate()?;
    super::super::validate_gradient_reference(molecule, reference)?;

    let orbital_spaces = FrozenCoreOrbitalSpaces::from_selection(
        &mp2_options.selection,
        reference.occupied_orbitals,
        reference.molecular_orbitals.ncols(),
    )?;

    // This direct call preserves the validated all-electron implementation as
    // both a user fallback and a regression oracle for the new path.
    if orbital_spaces.is_all_electron() {
        let silent_gradient_options = Mp2GradientOptions {
            verbosity: 0,
            ..gradient_options.clone()
        };
        let mp2_gradient = closed_shell_mp2_gradient(
            molecule,
            reference,
            &Mp2Options {
                max_memory_mb: mp2_options.max_memory_mb,
                frozen_occupied_orbitals: 0,
                denominator_tolerance: mp2_options.denominator_tolerance,
                verbosity: 0,
            },
            &silent_gradient_options,
        )?;
        let result = FrozenCoreMp2GradientResult {
            mp2_gradient,
            selection: mp2_options.selection.clone(),
            orbital_spaces,
            core_active_density_norm: 0.0,
        };
        if gradient_options.verbosity > 0 {
            print_frozen_core_gradient_result(molecule, &result, gradient_options);
        }
        return Ok(result);
    }

    let calculation_start = Instant::now();
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let pairs = FrozenCoreGradientPairs::build(
        reference,
        &orbital_spaces,
        mp2_options.denominator_tolerance,
        mp2_options.max_memory_mb,
    )?;

    let gradient_start = Instant::now();
    let mut intermediates = build_frozen_core_gradient_intermediates(
        reference,
        &pairs,
        gradient_options,
        mp2_options.denominator_tolerance,
        mp2_options.max_memory_mb,
    )?;

    // The following nuclear contractions need only the stationary
    // densities and scalar energy diagnostics. Release all pair blocks
    // before allocating the ERI coefficient cache or derivative panels.
    let nactive = pairs.active_occupied_orbitals();
    let nvir = pairs.virtual_orbitals();
    let mp2 = Mp2Result {
        reference_energy: reference.total_energy,
        opposite_spin_correlation_energy: pairs.opposite_spin_energy(),
        same_spin_correlation_energy: pairs.same_spin_energy(),
        correlation_energy: pairs.correlation_energy(),
        total_energy: reference.total_energy + pairs.correlation_energy(),
        frozen_occupied_orbitals: pairs.frozen_occupied_mos().len(),
        correlated_occupied_orbitals: nactive,
        virtual_orbitals: nvir,
        excitation_terms: nactive
            .saturating_mul(nactive)
            .saturating_mul(nvir)
            .saturating_mul(nvir),
        smallest_denominator: pairs.smallest_denominator(),
        integral_transformation_seconds: pairs.transformation_seconds(),
        energy_evaluation_seconds: pairs.amplitude_formation_seconds(),
        wall_time_seconds: pairs.transformation_seconds() + pairs.amplitude_formation_seconds(),
    };
    drop(pairs);
    let spherical_basis = (reference.basis_representation == RhfBasisRepresentation::Spherical)
        .then(|| MolecularSphericalBasis::new(molecule));
    let (cartesian_delta, cartesian_w_prime) = if let Some(basis) = &spherical_basis {
        (
            basis.back_transform_density(&intermediates.delta)?,
            basis.back_transform_density(&intermediates.w_prime)?,
        )
    } else {
        (intermediates.delta.clone(), intermediates.w_prime.clone())
    };
    let one_electron =
        contract_one_electron_derivatives(molecule, &cartesian_delta, &cartesian_w_prime)?;

    let two_electron_start = Instant::now();
    let coefficient_start = Instant::now();
    let effective_density = Mp2EffectiveTwoParticleDensity::new(
        &intermediates.first_stage_tbar,
        &intermediates.active_occupied_coefficients,
        &reference.density,
        &intermediates.delta,
        crate::hamiltonian::hartree_fock::correlation_scratch_mb(
            reference.overlap.nrows(),
            mp2_options.max_memory_mb,
        )
        .unwrap_or(0),
    );
    intermediates.timings.two_electron_coefficient_seconds =
        coefficient_start.elapsed().as_secs_f64();
    let mut eri_engine = match gradient_options.eri_algorithm {
        RhfEriAlgorithm::ObaraSaika => molecule.prepare_obara_saika_integrals(
            gradient_options.eri_screening_tolerance,
            gradient_options.eri_shell_screening,
        ),
        RhfEriAlgorithm::McMurchieDavidson | RhfEriAlgorithm::HybridObaraSaika => molecule
            .prepare_hybrid_obara_saika_integrals(
                gradient_options.eri_screening_tolerance,
                gradient_options.eri_shell_screening,
            ),
    };
    let two_electron_gradient =
        if reference.basis_representation == RhfBasisRepresentation::Spherical {
            eri_engine.build_direct_two_electron_gradient_spherical_with_density(
                &effective_density,
                molecule.atom.len(),
            )?
        } else {
            eri_engine.build_direct_two_electron_gradient_with_density(
                &effective_density,
                molecule.atom.len(),
            )?
        };
    intermediates.timings.two_electron_derivative_seconds =
        two_electron_start.elapsed().as_secs_f64();

    let nuclear_start = Instant::now();
    let nuclear_repulsion_gradient = build_nuclear_repulsion_gradient(molecule)?;
    intermediates.timings.nuclear_repulsion_seconds = nuclear_start.elapsed().as_secs_f64();
    intermediates.timings.one_electron_derivative_seconds = one_electron.total_seconds;

    let mut gradient = vec![[0.0; 3]; molecule.atom.len()];
    for atom in 0..molecule.atom.len() {
        for axis in 0..3 {
            gradient[atom][axis] = one_electron.core_gradient[atom][axis]
                + one_electron.overlap_gradient[atom][axis]
                + two_electron_gradient[atom][axis]
                + nuclear_repulsion_gradient[atom][axis];
        }
    }
    intermediates.timings.gradient_seconds = gradient_start.elapsed().as_secs_f64();
    intermediates.timings.rhf_plus_gradient_seconds =
        reference.wall_time_seconds + calculation_start.elapsed().as_secs_f64();

    let mp2_gradient = Mp2GradientResult {
        mp2,
        gradient,
        one_electron_gradient: one_electron.core_gradient,
        two_electron_gradient,
        overlap_gradient: one_electron.overlap_gradient,
        nuclear_repulsion_gradient,
        z_vector_norm: intermediates.z_vector_norm,
        z_iterations: intermediates.z_report.iterations,
        z_relative_residual: intermediates.z_report.relative_residual,
        z_maximum_residual: intermediates.z_report.maximum_residual,
        z_used_gmres_fallback: intermediates.z_report.used_gmres_fallback,
        relaxed_density: intermediates.delta,
        timings: intermediates.timings,
    };
    let result = FrozenCoreMp2GradientResult {
        mp2_gradient,
        selection: mp2_options.selection.clone(),
        orbital_spaces,
        core_active_density_norm: intermediates.core_active_density_norm,
    };
    if gradient_options.verbosity > 0 {
        print_frozen_core_gradient_result(molecule, &result, gradient_options);
    }
    Ok(result)
}

impl RhfResult {
    /// Applies a conventional frozen-core MP2 gradient to this RHF reference.
    pub fn closed_shell_frozen_core_mp2_gradient(
        &self,
        molecule: &mut Molecule,
        mp2_options: &FrozenCoreMp2Options,
        gradient_options: &Mp2GradientOptions,
    ) -> Result<FrozenCoreMp2GradientResult> {
        closed_shell_frozen_core_mp2_gradient(molecule, self, mp2_options, gradient_options)
    }
}
