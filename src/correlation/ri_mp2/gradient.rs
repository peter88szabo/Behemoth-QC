//! Analytical frozen-core gradient for conventional RHF plus RI correlation MP2.

use std::time::Instant;

use anyhow::Result;

use crate::correlation::mp2::{Mp2GradientOptions, Mp2GradientResult, Mp2Result};
use crate::hamiltonian::hartree_fock::response::build_rhf_two_electron_operator;
use crate::hamiltonian::hartree_fock::{
    build_nuclear_repulsion_gradient, RhfBasisRepresentation, RhfEriAlgorithm, RhfResult,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::one_electron_derivative_contraction::contract_one_electron_derivatives;
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::integrals::ri_three_center::build_ri_coulomb_integrals;
use crate::integrals::ri_three_center_gradient::contract_ri_coulomb_derivatives;
use crate::molecule::Molecule;

use super::gradient_intermediates::build_ri_gradient_intermediates;
use super::gradient_output::print_ri_mp2_gradient_result;
use super::gradient_pairs::RiGradientPairs;
use super::gradient_result::{RiMp2GradientResult, RiMp2GradientTimings};
use super::metric::CoulombMetricFactor;
use super::options::RiMp2Options;
use super::separable_density::RiSeparableDensity;

/// Evaluates the analytic gradient of frozen-core correlation-only RI-MP2.
///
/// The final decomposition follows Eq. 7 of Hattig, Hellweg, and Kohn,
/// Phys. Chem. Chem. Phys. 8, 1159 (2006), DOI 10.1039/B515355G. The frozen-core
/// density blocks and three-center/metric terms follow DiStasio et al., Journal
/// of Computational Chemistry 28, 839 (2007), DOI 10.1002/jcc.20604. Exact RHF
/// response and the exact separable four-center term remain conventional.
pub fn closed_shell_frozen_core_ri_mp2_gradient(
    molecule: &mut Molecule,
    reference: &RhfResult,
    mp2_options: &RiMp2Options,
    gradient_options: &Mp2GradientOptions,
) -> Result<RiMp2GradientResult> {
    mp2_options.validate()?;
    gradient_options.validate()?;
    crate::correlation::mp2::validate_gradient_reference(molecule, reference)?;
    let calculation_start = Instant::now();
    molecule.flatten_atom_orbital_info_for_hamiltonian();

    let selection = mp2_options.resolved_selection(molecule)?;
    let orbital_spaces =
        crate::correlation::mp2::frozen_core::FrozenCoreOrbitalSpaces::from_selection(
            &selection,
            reference.occupied_orbitals,
            reference.molecular_orbitals.ncols(),
        )?;
    let auxiliary_basis = RiAuxiliaryBasis::load_correlation(
        molecule,
        &mp2_options.auxiliary_basis,
        reference.basis_representation,
    )?;

    let integral_start = Instant::now();
    let integrals =
        build_ri_coulomb_integrals(molecule, &auxiliary_basis, reference.basis_representation)?;
    let three_center_and_metric_seconds = integral_start.elapsed().as_secs_f64();
    let metric_start = Instant::now();
    let metric = CoulombMetricFactor::factor(&integrals.metric)?;
    let metric_factorization_seconds = metric_start.elapsed().as_secs_f64();

    let pair_start = Instant::now();
    let pairs = RiGradientPairs::build(
        reference,
        &orbital_spaces,
        &integrals.three_center,
        &metric,
        mp2_options.denominator_tolerance,
        mp2_options.max_memory_mb,
    )?;
    drop(integrals);
    let factor_and_amplitude_seconds = pair_start.elapsed().as_secs_f64();

    let gradient_start = Instant::now();
    let response = |density: &ndarray::Array2<f64>| -> Result<ndarray::Array2<f64>> {
        build_rhf_two_electron_operator(reference, density)
    };
    let mut intermediates = build_ri_gradient_intermediates(
        reference,
        &pairs,
        gradient_options,
        mp2_options.denominator_tolerance,
        mp2_options.max_memory_mb,
        &response,
    )?;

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
    let one_electron_start = Instant::now();
    let one_electron =
        contract_one_electron_derivatives(molecule, &cartesian_delta, &cartesian_w_prime)?;
    let one_electron_derivative_seconds = one_electron_start.elapsed().as_secs_f64();

    // The separable term is q(P) + B(P, Delta), where q is the quadratic
    // RHF two-electron energy and Delta = D_relaxed - P. By polarization this
    // is q(D_relaxed) - q(Delta), evaluated by the exact ERI-gradient engine.
    let separable_start = Instant::now();
    let separable_density = RiSeparableDensity::new(&reference.density, &intermediates.delta);
    let mut exact_engine = match gradient_options.eri_algorithm {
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
    let separable_two_electron_gradient =
        if reference.basis_representation == RhfBasisRepresentation::Spherical {
            exact_engine.build_direct_two_electron_gradient_spherical_with_density(
                &separable_density,
                molecule.atom.len(),
            )?
        } else {
            exact_engine.build_direct_two_electron_gradient_with_density(
                &separable_density,
                molecule.atom.len(),
            )?
        };
    let separable_two_electron_derivative_seconds = separable_start.elapsed().as_secs_f64();

    let adjoint_start = Instant::now();
    // Keep the scalar diagnostics. The integral adjoint consumes the
    // doubles, releasing them before it back-transforms the RI weights.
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
        wall_time_seconds: factor_and_amplitude_seconds,
    };
    let adjoints =
        pairs.into_fitted_integral_adjoints(reference, &metric, mp2_options.max_memory_mb)?;
    drop(metric);
    let fitted_adjoint_seconds = adjoint_start.elapsed().as_secs_f64();
    let fitted_start = Instant::now();
    let fitted = contract_ri_coulomb_derivatives(
        molecule,
        &auxiliary_basis,
        reference.basis_representation,
        &adjoints.three_center,
        &adjoints.metric,
    )?;
    let fitted_three_center_and_metric_derivative_seconds = fitted_start.elapsed().as_secs_f64();

    let nuclear_start = Instant::now();
    let nuclear_repulsion_gradient = build_nuclear_repulsion_gradient(molecule)?;
    let nuclear_repulsion_seconds = nuclear_start.elapsed().as_secs_f64();
    let mut two_electron_gradient = vec![[0.0; 3]; molecule.atom.len()];
    let mut gradient = vec![[0.0; 3]; molecule.atom.len()];
    for atom in 0..molecule.atom.len() {
        for axis in 0..3 {
            two_electron_gradient[atom][axis] = separable_two_electron_gradient[atom][axis]
                + fitted.three_center[atom][axis]
                + fitted.metric[atom][axis];
            gradient[atom][axis] = one_electron.core_gradient[atom][axis]
                + one_electron.overlap_gradient[atom][axis]
                + two_electron_gradient[atom][axis]
                + nuclear_repulsion_gradient[atom][axis];
        }
    }

    let gradient_seconds = gradient_start.elapsed().as_secs_f64();
    let rhf_plus_gradient_seconds =
        reference.wall_time_seconds + calculation_start.elapsed().as_secs_f64();
    intermediates.timings.two_electron_coefficient_seconds = fitted_adjoint_seconds;
    intermediates.timings.one_electron_derivative_seconds = one_electron_derivative_seconds;
    intermediates.timings.two_electron_derivative_seconds =
        separable_two_electron_derivative_seconds
            + fitted_three_center_and_metric_derivative_seconds;
    intermediates.timings.nuclear_repulsion_seconds = nuclear_repulsion_seconds;
    intermediates.timings.gradient_seconds = gradient_seconds;
    intermediates.timings.rhf_plus_gradient_seconds = rhf_plus_gradient_seconds;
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
        timings: intermediates.timings.clone(),
    };
    let timings = RiMp2GradientTimings {
        three_center_and_metric_seconds,
        metric_factorization_seconds,
        factor_and_amplitude_seconds,
        dense_response_intermediates_seconds: intermediates.timings.dense_intermediate_seconds,
        fitted_y_and_overlap_seconds: intermediates.timings.quarter_transformed_y_seconds,
        z_vector_seconds: intermediates.timings.z_vector_seconds,
        relaxed_density_seconds: intermediates.timings.effective_density_seconds,
        fitted_adjoint_seconds,
        one_electron_derivative_seconds,
        separable_two_electron_derivative_seconds,
        fitted_three_center_and_metric_derivative_seconds,
        nuclear_repulsion_seconds,
        gradient_seconds,
        rhf_plus_gradient_seconds,
    };
    let result = RiMp2GradientResult {
        mp2_gradient,
        auxiliary_basis: auxiliary_basis.name().to_string(),
        auxiliary_functions: auxiliary_basis.number_of_functions(),
        selection,
        orbital_spaces,
        separable_two_electron_gradient,
        fitted_three_center_gradient: fitted.three_center,
        fitted_metric_gradient: fitted.metric,
        core_active_density_norm: intermediates.core_active_density_norm,
        timings,
    };
    print_ri_mp2_gradient_result(molecule, &result, gradient_options);
    Ok(result)
}

impl RhfResult {
    /// Applies the frozen-core correlation-only RI-MP2 gradient to this reference.
    pub fn closed_shell_frozen_core_ri_mp2_gradient(
        &self,
        molecule: &mut Molecule,
        mp2_options: &RiMp2Options,
        gradient_options: &Mp2GradientOptions,
    ) -> Result<RiMp2GradientResult> {
        closed_shell_frozen_core_ri_mp2_gradient(molecule, self, mp2_options, gradient_options)
    }
}
