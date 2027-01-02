//! Conventional closed-shell MP2 nuclear gradient and relaxed density.
//!
//! The driver constructs one stationary MP2 Lagrangian, solves one RHF
//! Z-vector equation, and streams AO derivative integrals against relaxed
//! effective densities. The frozen-core implementation includes core-active
//! response. Density-only callers stop before nuclear derivatives.

use std::time::Instant;

use anyhow::Result;
use ndarray::s;

use crate::hamiltonian::hartree_fock::{
    build_nuclear_repulsion_gradient, RhfBasisRepresentation, RhfEriAlgorithm, RhfResult,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::one_electron_derivative_contraction::contract_one_electron_derivatives;
use crate::molecule::Molecule;

use super::effective_two_particle_density::Mp2EffectiveTwoParticleDensity;
use super::gradient_intermediates::build_gradient_intermediates;
use super::gradient_options::Mp2GradientOptions;
use super::gradient_output::print_mp2_gradient_result;
use super::gradient_result::{Mp2GradientResult, Mp2GradientTimings};
use super::options::Mp2Options;
use super::pair_store::Mp2PairStore;
use super::result::Mp2Result;

/// Return the orbital-relaxed, spin-summed AO one-particle density and
/// correlation energy (hartree) for a local potential fit. Use the same
/// stationary Lagrangian as the analytical gradient, including the Z
/// vector, but stop before contraction with nuclear integral derivatives.
/// For light systems such as H2 the chemical core may be empty.
pub(crate) fn closed_shell_mp2_density(
    molecule: &Molecule,
    reference: &RhfResult,
    options: &Mp2Options,
) -> Result<(ndarray::Array2<f64>, f64)> {
    options.validate()?;
    super::validate_gradient_reference(molecule, reference)?;
    let response = Mp2GradientOptions {
        verbosity: 0,
        ..Default::default()
    };
    response.validate()?;
    if options.frozen_occupied_orbitals != 0 {
        return super::frozen_core::frozen_core_mp2_density(reference, options, &response);
    }
    let pairs = Mp2PairStore::build(reference, options)?;
    let stationary =
        build_gradient_intermediates(reference, &pairs, &response, options.max_memory_mb)?;
    Ok((stationary.delta, pairs.correlation_energy()))
}

/// Evaluates a conventional RHF-MP2 analytical nuclear gradient.
///
/// With `frozen_occupied_orbitals > 0` it is the frozen-core gradient
/// ([`super::frozen_core::closed_shell_frozen_core_mp2_gradient`]): a separate
/// derivation (the core-active occupied-density block). This entry point used
/// to refuse a frozen core outright, so once MP2 froze the core by default
/// (2026-10-03) every CLI MP2 gradient, optimisation and frequency run failed.
pub fn closed_shell_mp2_gradient(
    molecule: &mut Molecule,
    reference: &RhfResult,
    mp2_options: &Mp2Options,
    gradient_options: &Mp2GradientOptions,
) -> Result<Mp2GradientResult> {
    if mp2_options.frozen_occupied_orbitals != 0 {
        use super::frozen_core::{FrozenCoreMp2Options, FrozenCoreSelection};
        let frozen = FrozenCoreMp2Options {
            max_memory_mb: mp2_options.max_memory_mb,
            selection: FrozenCoreSelection::LowestOccupied(mp2_options.frozen_occupied_orbitals),
            denominator_tolerance: mp2_options.denominator_tolerance,
            verbosity: mp2_options.verbosity,
        };
        return Ok(super::frozen_core::closed_shell_frozen_core_mp2_gradient(
            molecule,
            reference,
            &frozen,
            gradient_options,
        )?
        .mp2_gradient);
    }
    mp2_options.validate()?;
    gradient_options.validate()?;
    super::validate_gradient_reference(molecule, reference)?;
    let calculation_start = Instant::now();
    molecule.flatten_atom_orbital_info_for_hamiltonian();

    let pairs = Mp2PairStore::build(reference, mp2_options)?;
    let pair_integral_transformation_seconds = pairs.transformation_seconds();
    let amplitude_formation_seconds = pairs.amplitude_formation_seconds();

    let gradient_start = Instant::now();
    let intermediates = build_gradient_intermediates(
        reference,
        &pairs,
        gradient_options,
        mp2_options.max_memory_mb,
    )?;
    let nocc = reference.occupied_orbitals;
    // The following nuclear contractions need only the stationary
    // densities and scalar energy diagnostics. Release all pair blocks
    // before allocating the ERI coefficient cache or derivative panels.
    let excitation_terms = nocc
        .saturating_mul(nocc)
        .saturating_mul(pairs.virtual_orbitals())
        .saturating_mul(pairs.virtual_orbitals());
    let mp2 = Mp2Result {
        reference_energy: reference.total_energy,
        opposite_spin_correlation_energy: pairs.opposite_spin_energy(),
        same_spin_correlation_energy: pairs.same_spin_energy(),
        correlation_energy: pairs.correlation_energy(),
        total_energy: reference.total_energy + pairs.correlation_energy(),
        frozen_occupied_orbitals: 0,
        correlated_occupied_orbitals: nocc,
        virtual_orbitals: pairs.virtual_orbitals(),
        excitation_terms,
        smallest_denominator: pairs.smallest_denominator(),
        integral_transformation_seconds: pair_integral_transformation_seconds,
        energy_evaluation_seconds: amplitude_formation_seconds,
        wall_time_seconds: pair_integral_transformation_seconds + amplitude_formation_seconds,
    };
    drop(pairs);
    let occupied = reference
        .molecular_orbitals
        .slice(s![.., 0..nocc])
        .to_owned();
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
    // The bounded MP2 coefficient cache is part of the two-electron derivative
    // stage. Starting this clock first keeps the reported derivative time
    // honest when a cache is used.
    let coefficient_start = Instant::now();
    let effective_density = Mp2EffectiveTwoParticleDensity::new(
        &intermediates.first_stage_tbar,
        &occupied,
        &reference.density,
        &intermediates.delta,
        crate::hamiltonian::hartree_fock::correlation_scratch_mb(
            reference.overlap.nrows(),
            mp2_options.max_memory_mb,
        )
        .unwrap_or(0),
    );
    let two_electron_coefficient_seconds = coefficient_start.elapsed().as_secs_f64();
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
    let two_electron_derivative_seconds = two_electron_start.elapsed().as_secs_f64();

    let nuclear_start = Instant::now();
    let nuclear_repulsion_gradient = build_nuclear_repulsion_gradient(molecule)?;
    let nuclear_repulsion_seconds = nuclear_start.elapsed().as_secs_f64();

    let mut gradient = vec![[0.0; 3]; molecule.atom.len()];
    for atom in 0..molecule.atom.len() {
        for axis in 0..3 {
            gradient[atom][axis] = one_electron.core_gradient[atom][axis]
                + one_electron.overlap_gradient[atom][axis]
                + two_electron_gradient[atom][axis]
                + nuclear_repulsion_gradient[atom][axis];
        }
    }
    let gradient_seconds = gradient_start.elapsed().as_secs_f64();

    let timings = Mp2GradientTimings {
        pair_integral_transformation_seconds,
        amplitude_formation_seconds,
        amplitude_back_transformation_seconds: intermediates
            .timings
            .amplitude_back_transformation_seconds,
        dense_intermediate_seconds: intermediates.timings.dense_intermediate_seconds,
        quarter_transformed_y_seconds: intermediates.timings.quarter_transformed_y_seconds,
        z_vector_seconds: intermediates.timings.z_vector_seconds,
        effective_density_seconds: intermediates.timings.effective_density_seconds,
        two_electron_coefficient_seconds,
        one_electron_derivative_seconds: one_electron.total_seconds,
        two_electron_derivative_seconds,
        nuclear_repulsion_seconds,
        gradient_seconds,
        rhf_plus_gradient_seconds: reference.wall_time_seconds
            + calculation_start.elapsed().as_secs_f64(),
    };
    let result = Mp2GradientResult {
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
        timings,
    };
    if gradient_options.verbosity > 0 {
        print_mp2_gradient_result(molecule, &result, gradient_options);
    }
    Ok(result)
}

impl RhfResult {
    /// Applies a closed-shell MP2 gradient (frozen core when requested) to this RHF reference.
    pub fn closed_shell_mp2_gradient(
        &self,
        molecule: &mut Molecule,
        mp2_options: &Mp2Options,
        gradient_options: &Mp2GradientOptions,
    ) -> Result<Mp2GradientResult> {
        closed_shell_mp2_gradient(molecule, self, mp2_options, gradient_options)
    }
}
