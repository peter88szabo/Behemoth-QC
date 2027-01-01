//! Exact dense closed-shell pure-GGA response from a converged RKS state.
//!
//! The production implementation contracts the complete semilocal kernel in
//! one grid pass. The GGA integrator retains a transparent AO-direction
//! implementation as an independent correctness oracle.

use anyhow::{bail, ensure, Context, Result};
use ndarray::{s, Array2, Array4};

use crate::correlation::dft::functionals::GgaKernelFunctional;
#[cfg(feature = "libxc")]
use crate::correlation::dft::functionals::{LibxcAssembledGga, LibxcHybridGga};
use crate::correlation::dft::{MolecularGrid, PreparedGgaXcIntegrator, RksOptions, RksResult};
use crate::molecule::Molecule;

use super::integral_source::PreparedIntegrals;
use super::operator::{ExactTdaDavidsonOperator, RestrictedAoTdaOperator};
use super::rhf::occupied_virtual_dipoles;
use super::rks::build_exact_lda_response_matrices;
use super::coupled_operator::{CoupledOperator, RestrictedAoCoupledOperator};
use super::solver::{
    restricted_configuration_dipoles, solve_exact_response, solve_matrix_free_coupled, solve_matrix_free_tda,
};
use super::types::{
    ExactReferenceMethod, ExactResponseMatrices, ExactResponseMode, ExactResponseOptions,
    ExactResponseResult, ExactResponseSolver, ExactSpinChannel,
};

/// Builds exact pure-GGA closed-shell response matrices from a precontracted
/// singlet occupied-virtual XC kernel.
///
/// Pure LDA and pure GGA share the same spatial-orbital matrix structure once
/// their semilocal kernels have been integrated. The distinction lies entirely
/// in how `xc_response` was constructed on the molecular grid.
pub fn build_exact_gga_response_matrices(
    orbital_energies: &[f64],
    occupied_orbitals: usize,
    ovov: &Array4<f64>,
    xc_response: &Array2<f64>,
    spin_channel: ExactSpinChannel,
) -> Result<ExactResponseMatrices> {
    let mut matrices = build_exact_lda_response_matrices(
        orbital_energies,
        occupied_orbitals,
        ovov,
        xc_response,
        spin_channel,
    )?;
    matrices.reference_method = ExactReferenceMethod::Gga;
    Ok(matrices)
}

/// Builds exact closed-shell global-hybrid GGA response matrices.
///
/// The semilocal `xc_response` contains only the already mixed LibXC GGA
/// kernel. Full-range exact exchange is added explicitly with fraction `a_x`:
///
/// ```text
/// A_ia,jb = gap + 2 (ia|jb) + fxc_ia,jb - a_x (ij|ab)
/// B_ia,jb =       2 (ia|jb) + fxc_ia,jb - a_x (ib|ja).
/// ```
///
/// This separation mirrors the ground-state hybrid RKS implementation and
/// prevents the nonlocal HF term from being confused with LibXC's semilocal
/// derivative.
pub fn build_exact_hybrid_gga_response_matrices(
    orbital_energies: &[f64],
    occupied_orbitals: usize,
    ovov: &Array4<f64>,
    oovv: &Array4<f64>,
    xc_response: &Array2<f64>,
    exact_exchange_fraction: f64,
    spin_channel: ExactSpinChannel,
) -> Result<ExactResponseMatrices> {
    ensure!(
        spin_channel != ExactSpinChannel::Unrestricted,
        "hybrid-GGA RKS response requires a spin-adapted channel"
    );
    ensure!(
        exact_exchange_fraction.is_finite()
            && exact_exchange_fraction > 0.0
            && exact_exchange_fraction <= 1.0,
        "global-hybrid exact-exchange fraction must be finite and in (0, 1]"
    );
    let number_of_mos = orbital_energies.len();
    ensure!(
        occupied_orbitals > 0 && occupied_orbitals < number_of_mos,
        "exact hybrid-GGA response requires occupied and virtual orbitals"
    );
    let virtual_orbitals = number_of_mos - occupied_orbitals;
    ensure!(
        oovv.dim()
            == (
                occupied_orbitals,
                occupied_orbitals,
                virtual_orbitals,
                virtual_orbitals,
            ),
        "exact hybrid-GGA (oo|vv) integral block has inconsistent dimensions"
    );
    ensure!(
        oovv.iter().all(|value| value.is_finite()),
        "exact hybrid-GGA response received a non-finite transformed ERI"
    );

    let mut matrices = build_exact_gga_response_matrices(
        orbital_energies,
        occupied_orbitals,
        ovov,
        xc_response,
        spin_channel,
    )?;
    for i in 0..occupied_orbitals {
        for a in 0..virtual_orbitals {
            let ia = i * virtual_orbitals + a;
            for j in 0..occupied_orbitals {
                for b in 0..virtual_orbitals {
                    let jb = j * virtual_orbitals + b;
                    matrices.a[(ia, jb)] -= exact_exchange_fraction * oovv[(i, j, a, b)];
                    matrices.b[(ia, jb)] -= exact_exchange_fraction * ovov[(i, b, j, a)];
                }
            }
        }
    }
    matrices.reference_method = ExactReferenceMethod::HybridGga;
    Ok(matrices)
}

/// Runs dense exact pure-GGA TDA or coupled TDDFT from a converged RKS state.
///
/// The functional must be identical to the one used for the ground-state RKS
/// calculation, and `rks_options.grid` must reproduce that calculation's
/// quadrature. Singlets use the established restricted contraction; triplets
/// are projected from the complete polarized alpha/beta GGA response.
pub fn gga_tddft_from_rks_with_functional<F: GgaKernelFunctional>(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    functional: F,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!(rks.range_separation.is_none(), "range-separated TDDFT/TDA is not yet supported");
    ensure!(
        rks.converged,
        "exact GGA response requires a converged RKS reference"
    );
    ensure!(
        rks.exact_exchange_fraction.abs() <= 1.0e-14,
        "exact GGA response currently supports pure GGA references only"
    );
    if options.spin_channel == ExactSpinChannel::Unrestricted {
        bail!("restricted GGA response cannot use an unrestricted spin channel");
    }
    ensure!(
        rks.basis_representation == rks_options.basis_representation,
        "RKS result and response options use different AO representations"
    );
    ensure!(options.max_memory_mb > 0, "max_memory_mb must be positive");
    ensure!(
        options.stability_tolerance.is_finite() && options.stability_tolerance > 0.0,
        "exact response stability_tolerance must be positive and finite"
    );

    let integrals = PreparedIntegrals::prepare(
        molecule,
        rks.basis_representation,
        rks.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )
    .context("exact GGA response requires retained exact packed AO ERIs")?;
    let (number_of_aos, number_of_mos) = rks.molecular_orbitals.dim();
    ensure!(
        number_of_aos == integrals.number_of_aos(),
        "RKS orbitals and AO ERIs do not match"
    );
    ensure!(
        rks.orbital_energies.len() == number_of_mos,
        "RKS orbital energies and coefficients do not match"
    );
    ensure!(
        rks.density.dim() == (number_of_aos, number_of_aos),
        "RKS density and coefficients do not match"
    );
    let occupied = rks.occupied_orbitals;
    ensure!(
        occupied > 0 && occupied < number_of_mos,
        "RKS reference has no occupied-virtual response space"
    );

    let grid = MolecularGrid::build(molecule, &rks_options.grid)
        .context("failed to rebuild the exact GGA response grid")?;
    ensure!(
        grid.len() == rks.grid_points,
        "response grid has {} points but the RKS result reports {}; use the original RKS grid options",
        grid.len(),
        rks.grid_points
    );
    let integrator = PreparedGgaXcIntegrator::new_for_response(
        molecule,
        rks.basis_representation,
        grid,
        functional,
        options.max_memory_mb,
        number_of_aos,
    )
    .context("failed to prepare the exact GGA response quadrature")?;
    let occupied_coefficients = rks.molecular_orbitals.slice(s![.., 0..occupied]);
    let virtual_coefficients = rks
        .molecular_orbitals
        .slice(s![.., occupied..number_of_mos]);
    let mo_dipoles = occupied_virtual_dipoles(
        molecule,
        rks.basis_representation,
        &rks.molecular_orbitals,
        occupied,
    )?;
    if options.response_mode == ExactResponseMode::Tda
        && options.solver.matrix_free_for(occupied * (number_of_mos - occupied))
    {
        let one_spin_density = rks.density.mapv(|value| 0.5 * value);
        let spin = options.spin_channel;
        // The prepared action caches the ground-state density, functional and
        // kernel once and applies batches in parallel. The unprepared
        // `apply_restricted_kernel` recomputes all of that per trial vector
        // and walks batches serially; on toluene/def2-SVP that made the pure
        // GGA solve seven times slower than the hybrid one. The triplet
        // channel still needs the unrestricted kernel, which has no prepared
        // form yet.
        let prepared_xc = (spin == ExactSpinChannel::Singlet)
            .then(|| integrator.prepare_restricted_kernel_action(&rks.density))
            .transpose()
            .context("failed to prepare the fixed-density GGA response kernel")?;
        let operator = RestrictedAoTdaOperator::new(
            ExactReferenceMethod::Gga,
            &rks.orbital_energies,
            occupied,
            &rks.molecular_orbitals,
            &integrals,
            spin,
            0.0,
            |directions: &[Array2<f64>]| match (&prepared_xc, spin) {
                (Some(prepared), ExactSpinChannel::Singlet) => prepared.apply_block(directions),
                _ => directions
                    .iter()
                    .map(|direction| match (&prepared_xc, spin) {
                (Some(prepared), ExactSpinChannel::Singlet) => prepared.apply(direction),
                (None, ExactSpinChannel::Singlet) => {
                    integrator.apply_restricted_kernel(&rks.density, direction)
                }
                (_, ExactSpinChannel::Triplet) => {
                    let alpha_direction = direction.mapv(|value| 0.5 * value);
                    let beta_direction = direction.mapv(|value| -0.5 * value);
                    integrator
                        .apply_unrestricted_kernel(
                            &one_spin_density,
                            &one_spin_density,
                            &alpha_direction,
                            &beta_direction,
                        )
                        .map(|(alpha, _)| alpha)
                }
                (_, ExactSpinChannel::Unrestricted) => unreachable!(),
                    })
                    .collect::<Result<Vec<_>>>(),
            },
        )?;
        let dipoles =
            restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
        return solve_matrix_free_tda(&operator, &options, Some(&dipoles));
    }
    if options.response_mode == ExactResponseMode::Coupled
        && options.solver.matrix_free_for(occupied * (number_of_mos - occupied))
    {
        let one_spin_density = rks.density.mapv(|value| 0.5 * value);
        let spin = options.spin_channel;
        // The prepared action caches the ground-state density, functional and
        // kernel once and applies batches in parallel. The unprepared
        // `apply_restricted_kernel` recomputes all of that per trial vector
        // and walks batches serially; on toluene/def2-SVP that made the pure
        // GGA solve seven times slower than the hybrid one. The triplet
        // channel still needs the unrestricted kernel, which has no prepared
        // form yet.
        let prepared_xc = (spin == ExactSpinChannel::Singlet)
            .then(|| integrator.prepare_restricted_kernel_action(&rks.density))
            .transpose()
            .context("failed to prepare the fixed-density GGA response kernel")?;
        let operator = RestrictedAoCoupledOperator::new(
            ExactReferenceMethod::Gga,
            &rks.orbital_energies,
            occupied,
            &rks.molecular_orbitals,
            &integrals,
            spin,
            0.0,
            |directions: &[Array2<f64>]| match (&prepared_xc, spin) {
                (Some(prepared), ExactSpinChannel::Singlet) => prepared.apply_block(directions),
                _ => directions
                    .iter()
                    .map(|direction| match (&prepared_xc, spin) {
                (Some(prepared), ExactSpinChannel::Singlet) => prepared.apply(direction),
                (None, ExactSpinChannel::Singlet) => {
                    integrator.apply_restricted_kernel(&rks.density, direction)
                }
                (_, ExactSpinChannel::Triplet) => {
                    let alpha_direction = direction.mapv(|value| 0.5 * value);
                    let beta_direction = direction.mapv(|value| -0.5 * value);
                    integrator
                        .apply_unrestricted_kernel(
                            &one_spin_density,
                            &one_spin_density,
                            &alpha_direction,
                            &beta_direction,
                        )
                        .map(|(alpha, _)| alpha)
                }
                (_, ExactSpinChannel::Unrestricted) => unreachable!(),
                    })
                    .collect::<Result<Vec<_>>>(),
            },
        )?;
        let dipoles =
            restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
        return solve_matrix_free_coupled(&operator, &options, Some(&dipoles));
    }
    let xc_response = match options.spin_channel {
        ExactSpinChannel::Singlet => integrator
            .build_closed_shell_ov_kernel_matrix(
                &rks.density,
                occupied_coefficients,
                virtual_coefficients,
            )
            .context("failed to integrate the exact GGA singlet occupied-virtual XC kernel")?,
        ExactSpinChannel::Triplet => integrator
            .build_closed_shell_spin_ov_kernel_matrices(
                &rks.density,
                occupied_coefficients,
                virtual_coefficients,
            )
            .map(|(_, triplet)| triplet)
            .context("failed to integrate the exact GGA triplet occupied-virtual XC kernel")?,
        ExactSpinChannel::Unrestricted => unreachable!(),
    };
    let ovov = integrals.block(
        &rks.molecular_orbitals,
        0..occupied,
        occupied..number_of_mos,
        0..occupied,
        occupied..number_of_mos,
        options.max_memory_mb,
    )
    .context("failed to transform exact GGA (ov|ov) integrals")?;
    let matrices = build_exact_gga_response_matrices(
        &rks.orbital_energies,
        occupied,
        &ovov,
        &xc_response,
        options.spin_channel,
    )?;
    solve_exact_response(matrices, &options, Some(&mo_dipoles))
}

/// Runs closed-shell hybrid GGA TDA or TDDFT from RKS.
///
/// `functional` must describe exactly the semilocal part used in the RKS
/// calculation, while `exact_exchange_fraction` supplies the separately
/// evaluated full-range HF response for global hybrids. For a separated SCF,
/// its retained kernel defines the weighted nonlocal exchange Hessian instead;
/// the scalar argument still verifies the reference's short-range fraction.
/// A custom functional must supply precisely that reference's semilocal Hessian.
pub fn hybrid_gga_tddft_from_rks_with_functional<F: GgaKernelFunctional>(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    functional: F,
    exact_exchange_fraction: f64,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!(
        rks.converged,
        "exact hybrid-GGA response requires a converged RKS reference"
    );
    ensure!(
        exact_exchange_fraction.is_finite()
            && (exact_exchange_fraction > 0.0 || (rks.range_separation.is_some() && exact_exchange_fraction == 0.0))
            && exact_exchange_fraction <= 1.0,
        "hybrid fraction must be in (0,1], or zero for a long-range-only hybrid"
    );
    ensure!(
        (rks.exact_exchange_fraction - exact_exchange_fraction).abs() <= 1.0e-12,
        "RKS exact-exchange fraction ({:.12}) differs from the response functional ({exact_exchange_fraction:.12})",
        rks.exact_exchange_fraction
    );
    ensure!(
        options.spin_channel != ExactSpinChannel::Unrestricted,
        "hybrid-GGA RKS response requires a spin-adapted channel"
    );
    ensure!(
        rks.basis_representation == rks_options.basis_representation,
        "RKS result and response options use different AO representations"
    );
    ensure!(options.max_memory_mb > 0, "max_memory_mb must be positive");
    ensure!(
        options.stability_tolerance.is_finite() && options.stability_tolerance > 0.0,
        "exact response stability_tolerance must be positive and finite"
    );

    // The screened tensor includes a_SR/a_LR, so all exchange contractions
    // use unit prefactor. The SCF fraction above still checks provenance.
    let response_fraction=if rks.range_separation.is_some() {1.0} else {exact_exchange_fraction};
    let integrals = PreparedIntegrals::prepare_for_range(
        molecule,
        rks.basis_representation,
        rks.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
        rks.range_separation,
    )
    .context("exact hybrid-GGA response requires retained exact packed AO ERIs")?;
    let (number_of_aos, number_of_mos) = rks.molecular_orbitals.dim();
    ensure!(
        number_of_aos == integrals.number_of_aos(),
        "RKS orbitals and AO ERIs do not match"
    );
    ensure!(
        rks.orbital_energies.len() == number_of_mos,
        "RKS orbital energies and coefficients do not match"
    );
    ensure!(
        rks.density.dim() == (number_of_aos, number_of_aos),
        "RKS density and coefficients do not match"
    );
    let occupied = rks.occupied_orbitals;
    ensure!(
        occupied > 0 && occupied < number_of_mos,
        "RKS reference has no occupied-virtual response space"
    );

    let grid = MolecularGrid::build(molecule, &rks_options.grid)
        .context("failed to rebuild the exact hybrid-GGA response grid")?;
    ensure!(
        grid.len() == rks.grid_points,
        "response grid has {} points but the RKS result reports {}; use the original RKS grid options",
        grid.len(),
        rks.grid_points
    );
    let integrator = PreparedGgaXcIntegrator::new_for_response(
        molecule,
        rks.basis_representation,
        grid,
        functional,
        options.max_memory_mb,
        number_of_aos,
    )
    .context("failed to prepare the exact hybrid-GGA response quadrature")?;
    let occupied_coefficients = rks.molecular_orbitals.slice(s![.., 0..occupied]);
    let virtual_coefficients = rks
        .molecular_orbitals
        .slice(s![.., occupied..number_of_mos]);
    let mo_dipoles = occupied_virtual_dipoles(
        molecule,
        rks.basis_representation,
        &rks.molecular_orbitals,
        occupied,
    )?;
    if options.response_mode == ExactResponseMode::Tda
        && options.solver.matrix_free_for(occupied * (number_of_mos - occupied))
    {
        let prepared_xc = (options.spin_channel == ExactSpinChannel::Singlet)
            .then(|| integrator.prepare_restricted_kernel_action(&rks.density))
            .transpose()?;
        let half = &rks.density * 0.5;
        let magnetic = (options.spin_channel == ExactSpinChannel::Triplet)
            .then(|| integrator.prepare_unrestricted_kernel_action(&half, &half))
            .transpose()?;
        let operator = RestrictedAoTdaOperator::new(
            ExactReferenceMethod::HybridGga,
            &rks.orbital_energies,
            occupied,
            &rks.molecular_orbitals,
            &integrals,
            options.spin_channel,
            response_fraction,
            |directions: &[Array2<f64>]| {
                if let Some(action) = &prepared_xc {
                    return action.apply_block(directions);
                }
                let action = magnetic.as_ref().context("missing magnetic response")?;
                directions
                    .iter()
                    .map(|d| {
                        let t = d * 0.5;
                        let (a, b) = action.apply(&t, &(-&t))?;
                        Ok((a - b) * 0.5)
                    })
                    .collect()
            },
        )?;
        let dipoles =
            restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
        return solve_matrix_free_tda(&operator, &options, Some(&dipoles));
    }
    if options.response_mode == ExactResponseMode::Coupled
        && options.solver.matrix_free_for(occupied * (number_of_mos - occupied))
    {
        let prepared_xc = (options.spin_channel == ExactSpinChannel::Singlet)
            .then(|| integrator.prepare_restricted_kernel_action(&rks.density))
            .transpose()?;
        let half = &rks.density * 0.5;
        let magnetic = (options.spin_channel == ExactSpinChannel::Triplet)
            .then(|| integrator.prepare_unrestricted_kernel_action(&half, &half))
            .transpose()?;
        let operator = RestrictedAoCoupledOperator::new(
            ExactReferenceMethod::HybridGga,
            &rks.orbital_energies,
            occupied,
            &rks.molecular_orbitals,
            &integrals,
            options.spin_channel,
            response_fraction,
            |directions: &[Array2<f64>]| {
                if let Some(action) = &prepared_xc {
                    return action.apply_block(directions);
                }
                let action = magnetic.as_ref().context("missing magnetic response")?;
                directions
                    .iter()
                    .map(|d| {
                        let t = d * 0.5;
                        let (a, b) = action.apply(&t, &(-&t))?;
                        Ok((a - b) * 0.5)
                    })
                    .collect()
            },
        )?;
        let dipoles =
            restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
        return solve_matrix_free_coupled(&operator, &options, Some(&dipoles));
    }
    let kernel_start = std::time::Instant::now();
    let xc_response = if options.spin_channel == ExactSpinChannel::Triplet {
        integrator
            .build_closed_shell_spin_ov_kernel_matrices(
                &rks.density,
                occupied_coefficients,
                virtual_coefficients,
            )?
            .1
    } else {
        integrator.build_closed_shell_ov_kernel_matrix(
            &rks.density,
            occupied_coefficients,
            virtual_coefficients,
        )?
    };
    let kernel_seconds = kernel_start.elapsed().as_secs_f64();
    let integral_start = std::time::Instant::now();
    let ovov = integrals.block(
        &rks.molecular_orbitals,
        0..occupied,
        occupied..number_of_mos,
        0..occupied,
        occupied..number_of_mos,
        options.max_memory_mb,
    )
    .context("failed to transform exact hybrid-GGA (ov|ov) integrals")?;
    let oovv = integrals.exchange_block(
        &rks.molecular_orbitals,
        0..occupied,
        0..occupied,
        occupied..number_of_mos,
        occupied..number_of_mos,
        options.max_memory_mb,
    )
    .context("failed to transform exact hybrid-GGA (oo|vv) integrals")?;
    let integral_seconds = integral_start.elapsed().as_secs_f64();
    let assembly_start = std::time::Instant::now();
    let mut matrices = build_exact_hybrid_gga_response_matrices(
        &rks.orbital_energies,
        occupied,
        &ovov,
        &oovv,
        &xc_response,
        response_fraction,
        options.spin_channel,
    )?;
    if rks.range_separation.is_some() {
        let exchange_ovov=integrals.exchange_block(&rks.molecular_orbitals,
            0..occupied,occupied..number_of_mos,0..occupied,occupied..number_of_mos,
            options.max_memory_mb)?;
        super::range_integrals::correct_exchange_b(&mut matrices.b,&ovov,&exchange_ovov,0,response_fraction);
    }
    let assembly_seconds = assembly_start.elapsed().as_secs_f64();
    let solve_start = std::time::Instant::now();
    let result = solve_exact_response(matrices, &options, Some(&mo_dipoles));
    println!(
        "  dense response stages: XC kernel {kernel_seconds:.2} s, (ov|ov)+(oo|vv) {integral_seconds:.2} s, \
         A/B assembly {assembly_seconds:.2} s, solve {:.2} s",
        solve_start.elapsed().as_secs_f64()
    );
    result
}

/// Convenience adapter for a converged pure-PBE RKS reference.
#[cfg(feature = "libxc")]
pub fn pbe_tddft_from_rks(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    let functional = LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe")
        .context("failed to construct the LibXC PBE response functional")?;
    gga_tddft_from_rks_with_functional(molecule, rks, rks_options, functional, options)
}

/// LibXC adapter checking the full range-separation metadata of the reference.
#[cfg(feature = "libxc")]
pub fn hybrid_gga_tddft_from_rks(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    functional_specification: &str,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    let functional = LibxcHybridGga::new_for_scf(functional_specification)
        .context("failed to construct the LibXC global-hybrid GGA response functional")?;
    ensure!(functional.range_separation()==rks.range_separation,
        "response and SCF use different range-separation parameters");
    ensure!(functional.vv10_parameters()?.is_none(),
        "VV10 nonlocal TDDFT/TDA kernel is not implemented");
    let exact_exchange_fraction = functional.exact_exchange_fraction();
    hybrid_gga_tddft_from_rks_with_functional(
        molecule,
        rks,
        rks_options,
        functional,
        exact_exchange_fraction,
        options,
    )
}
