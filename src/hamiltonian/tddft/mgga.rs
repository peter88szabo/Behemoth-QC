//! Exact closed-shell tau-meta-GGA response from a converged RKS state.
//!
//! The tau-dependent counterpart of [`super::gga`]. The tau row
//! contracts AO gradients on both legs. Auto and Davidson use matrix-free
//! actions for the spectrum. For an explicit dense spin-adapted request, form
//! A+B and A-B by applying that same AO operator to batches of unit
//! vectors as in the gradient solver. This allows a single solver setting
//! for the initial spectrum, the central derivative and numerical checks.
//!
//! # Higher response derivatives
//!
//! A spectrum needs the second derivatives of the XC energy density.
//! State gradients and Hessians additionally use third and fourth
//! derivatives. The r²SCAN family supplies them through Taylor expansion
//! in charge coordinates for singlets and spin coordinates for triplets.
//! The ability to compute a spectrum alone does not imply their availability.

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use crate::correlation::dft::functionals::MggaKernelFunctional;
#[cfg(feature = "libxc")]
use crate::correlation::dft::functionals::LibxcAssembledMgga;
use crate::correlation::dft::{
    MolecularGrid, PreparedMggaXcIntegrator, RksOptions, RksResult, UksResult,
};
use crate::molecule::Molecule;

use super::integral_source::PreparedIntegrals;
use super::operator::{ExactTdaDavidsonOperator, RestrictedAoTdaOperator};
use super::rhf::occupied_virtual_dipoles;
use super::coupled_operator::{CoupledOperator, RestrictedAoCoupledOperator};
use super::solver::{restricted_configuration_dipoles, solve_matrix_free_coupled, solve_matrix_free_tda};
use super::types::{
    ExactReferenceMethod, ExactResponseMode, ExactResponseOptions, ExactResponseResult,
    ExactResponseSolver, ExactSpinChannel,
};

/// Runs closed-shell pure tau-meta-GGA TDA/TDDFT from a converged RKS
/// reference.
pub fn mgga_tddft_from_rks_with_functional<F: MggaKernelFunctional>(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    functional: F,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!(
        rks.range_separation.is_none() && rks.exact_exchange_fraction.abs() <= 1.0e-14,
        "exact pure meta-GGA response requires a pure reference; use \
         `hybrid_mgga_tddft_from_rks_with_functional` for a hybrid"
    );
    response(molecule, rks, rks_options, functional, 0.0, options)
}

/// Runs closed-shell hybrid tau-meta-GGA TDA/TDDFT from RKS.
///
/// `functional` must describe exactly the semilocal part used in the RKS
/// calculation; `exact_exchange_fraction` supplies the separately evaluated
/// full-range HF response for global hybrids. A separated reference instead
/// supplies its weighted exchange kernel; the scalar fraction still verifies
/// reference provenance. VV10 requires a separate nonlocal Hessian.
pub fn hybrid_mgga_tddft_from_rks_with_functional<F: MggaKernelFunctional>(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    functional: F,
    exact_exchange_fraction: f64,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!(
        (0.0..=1.0).contains(&exact_exchange_fraction),
        "the exact-exchange fraction must lie in [0, 1]"
    );
    response(
        molecule,
        rks,
        rks_options,
        functional,
        exact_exchange_fraction,
        options,
    )
}

/// Build both spin-adapted response blocks in Hartree in the occupied-virtual
/// ordering of the AO operator. Each column pair follows directly from
/// A = (M+ + M-)/2 and B = (M+ - M-)/2. Accumulate A and B immediately
/// so the two full M matrices need never coexist with them. Use eight
/// trial vectors at a time to bound the number of AO kernel actions alive.
///
/// Only explicit dense requests use this routine. The workspace bound
/// includes the dense eigensolver and its temporary matrices in MiB.
/// The solver checks finiteness, symmetry and excitation stability.
fn dense_spin_adapted(
    operator: &dyn CoupledOperator,
    options: &ExactResponseOptions,
) -> Result<super::types::ExactResponseMatrices> {
    let n = operator.dimension();
    let arrays = if options.response_mode == ExactResponseMode::Tda {
        9
    } else {
        20
    };
    let bytes = n
        .saturating_mul(n)
        .saturating_mul(arrays * std::mem::size_of::<f64>());
    ensure!(
        bytes < isize::MAX as usize && bytes <= options.max_memory_mb.saturating_mul(1024 * 1024),
        "dense meta-GGA spectrum needs about {:.1} MiB for {n} configurations. Use auto or davidson",
        bytes as f64 / 1048576.,
    );
    let mut a = Array2::zeros((n, n));
    let mut b = Array2::zeros((n, n));
    for first in (0..n).step_by(8) {
        let count = (n - first).min(8);
        let mut unit = Array2::zeros((n, count));
        for j in 0..count {
            unit[(first + j, j)] = 1.;
        }
        let block = operator.apply_block(&unit)?;
        ensure!(
            block.plus.dim() == unit.dim() && block.minus.dim() == unit.dim(),
            "inconsistent dimensions of the restricted response block"
        );
        for ((i, j), &plus) in block.plus.indexed_iter() {
            let minus = block.minus[(i, j)];
            a[(i, first + j)] = 0.5 * (plus + minus);
            b[(i, first + j)] = 0.5 * (plus - minus);
        }
    }
    Ok(super::types::ExactResponseMatrices {
        reference_method: operator.reference_method(),
        configurations: operator.configurations().to_vec(),
        a,
        b,
    })
}

/// Shared tau-dependent kernel action with full Hartree and global or screened
/// exchange. The latter already includes the limiting HF fractions.
/// Reuse the SCF grid and orbitals. For a dense spin-adapted reconstruct A and B
/// in Hartree from the sum and difference channels. In TDA diagonalize A
/// alone. The returned oscillator strengths use the length gauge.
fn response<F: MggaKernelFunctional>(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    functional: F,
    exact_exchange: f64,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!((rks.exact_exchange_fraction-exact_exchange).abs()<1e-12,
        "SCF and response hybrid fractions differ");
    let exact_exchange=if rks.range_separation.is_some() {1.0} else {exact_exchange};
    ensure!(
        rks.converged,
        "exact meta-GGA response requires a converged RKS reference"
    );
    if options.spin_channel == ExactSpinChannel::Unrestricted {
        bail!("restricted meta-GGA response cannot use an unrestricted spin channel");
    }
    ensure!(
        rks.basis_representation == rks_options.basis_representation,
        "RKS result and response options use different AO representations"
    );
    ensure!(options.max_memory_mb > 0, "max_memory_mb must be positive");
    ensure!(
        functional.supports_kernel(),
        "the exchange-correlation functional provides no analytic second derivatives, which a \
         response calculation needs"
    );

    let integrals = PreparedIntegrals::prepare_for_range(
        molecule,
        rks.basis_representation,
        rks.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
        rks.range_separation,
    )
    .context("exact meta-GGA response requires retained exact packed AO ERIs")?;
    let (number_of_aos, number_of_mos) = rks.molecular_orbitals.dim();
    ensure!(
        number_of_aos == integrals.number_of_aos(),
        "RKS orbitals and AO ERIs do not match"
    );
    ensure!(
        rks.orbital_energies.len() == number_of_mos,
        "RKS orbital energies and coefficients do not match"
    );
    let occupied = rks.occupied_orbitals;
    ensure!(
        occupied > 0 && occupied < number_of_mos,
        "RKS reference has no occupied-virtual response space"
    );

    let grid = MolecularGrid::build(molecule, &rks_options.grid)
        .context("failed to rebuild the exact meta-GGA response grid")?;
    ensure!(
        grid.len() == rks.grid_points,
        "response grid has {} points but the RKS result reports {}; use the original RKS grid \
         options",
        grid.len(),
        rks.grid_points
    );
    let integrator = PreparedMggaXcIntegrator::new(
        molecule,
        rks.basis_representation,
        grid,
        functional,
        options.max_memory_mb,
    )
    .context("failed to prepare the exact meta-GGA response quadrature")?;

    let mo_dipoles = occupied_virtual_dipoles(
        molecule,
        rks.basis_representation,
        &rks.molecular_orbitals,
        occupied,
    )?;

    // The triplet channel is the one place a closed shell still needs the
    // polarized kernel: its transition density is antisymmetric in spin, so
    // the unpolarized handle -- which knows only the spin sum -- cannot
    // express it. The singlet channel is the restricted one throughout.
    let one_spin_density = rks.density.mapv(|value| 0.5 * value);
    let spin = options.spin_channel;
    let method = if exact_exchange.abs() <= 1.0e-14 {
        ExactReferenceMethod::Mgga
    } else {
        ExactReferenceMethod::HybridMgga
    };
    let xc_action = |directions: &[Array2<f64>]| {
        directions
            .iter()
            .map(|direction| match spin {
                ExactSpinChannel::Singlet => {
                    integrator.apply_restricted_kernel(&rks.density, direction)
                }
                ExactSpinChannel::Triplet => {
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
                ExactSpinChannel::Unrestricted => unreachable!(),
            })
            .collect::<Result<Vec<_>>>()
    };
    if options.response_mode == ExactResponseMode::Coupled
        || options.solver == ExactResponseSolver::Dense
    {
        let operator = RestrictedAoCoupledOperator::new(
            method,
            &rks.orbital_energies,
            occupied,
            &rks.molecular_orbitals,
            &integrals,
            spin,
            exact_exchange,
            &xc_action,
        )?;
        let dipoles = restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
        if options.solver == ExactResponseSolver::Dense {
            // Recover A and B in Eh from the same weighted exchange
            // and XC action that drives the singlet force. For TDA only
            // A enters the solve. The common spectrum driver checks the
            // raw symmetry before diagonalization and normalizes X+Y.
            let matrices = dense_spin_adapted(&operator, &options)?;
            return super::solver::solve_exact_response_with_configuration_dipoles(
                matrices,
                &options,
                Some(&dipoles),
            );
        }
        return solve_matrix_free_coupled(&operator, &options, Some(&dipoles));
    }
    let operator = RestrictedAoTdaOperator::new(
        method,
        &rks.orbital_energies,
        occupied,
        &rks.molecular_orbitals,
        &integrals,
        spin,
        exact_exchange,
        &xc_action,
    )?;
    let dipoles = restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
    solve_matrix_free_tda(&operator, &options, Some(&dipoles))
}

/// Runs matrix-free unrestricted tau-meta-GGA TDA from a converged UKS state.
///
/// The open-shell counterpart. Same constraint and same reason: no
/// precontracted occupied-virtual kernel matrix exists for a tau-dependent
/// functional, so dense mode is unavailable; coupled response is matrix-free.
///
/// The kernel here is the *polarized* one. That is not an inconsistency with
/// the restricted path above -- an open-shell reference genuinely has two
/// independent spin densities, and the unpolarized handle, which knows only
/// their sum, cannot express its response.
pub fn unrestricted_mgga_tddft_from_uks_with_functional<F: MggaKernelFunctional>(
    molecule: &mut Molecule,
    uks: &UksResult,
    uks_options: &RksOptions,
    functional: F,
    exact_exchange_fraction: f64,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!((uks.exact_exchange_fraction-exact_exchange_fraction).abs()<1e-12,
        "SCF and response hybrid fractions differ");
    let exact_exchange_fraction=if uks.range_separation.is_some() {1.0} else {exact_exchange_fraction};
    ensure!(
        uks.converged,
        "exact unrestricted meta-GGA response requires a converged UKS reference"
    );
    ensure!(
        options.spin_channel == ExactSpinChannel::Unrestricted,
        "exact UKS response requires ExactSpinChannel::Unrestricted"
    );
    ensure!(
        uks.basis_representation == uks_options.basis_representation,
        "UKS result and response options use different AO representations"
    );
    ensure!(options.max_memory_mb > 0, "max_memory_mb must be positive");
    ensure!(
        options.solver.is_matrix_free(),
        "exact unrestricted meta-GGA response needs the matrix-free solver (@tddft solver = \
         davidson): the tau row contracts AO gradients against AO gradients, so there is no \
         precontracted occupied-virtual kernel matrix for the dense path to consume"
    );
    ensure!(
        functional.supports_kernel(),
        "the exchange-correlation functional provides no analytic second derivatives, which a \
         response calculation needs"
    );

    let grid = MolecularGrid::build(molecule, &uks_options.grid)
        .context("failed to rebuild the exact unrestricted meta-GGA response grid")?;
    ensure!(
        grid.len() == uks.grid_points,
        "response grid has {} points but the UKS result reports {}; use the original UKS grid \
         options",
        grid.len(),
        uks.grid_points
    );
    let integrator = PreparedMggaXcIntegrator::new(
        molecule,
        uks.basis_representation,
        grid,
        functional,
        options.max_memory_mb,
    )
    .context("failed to prepare the exact unrestricted meta-GGA response quadrature")?;

    let method = if exact_exchange_fraction.abs() <= 1.0e-14 {
        ExactReferenceMethod::Mgga
    } else {
        ExactReferenceMethod::HybridMgga
    };
    let alpha_density = uks.alpha_density.clone();
    let beta_density = uks.beta_density.clone();
    super::uks::solve_unrestricted_matrix_free(
        molecule,
        uks,
        &options,
        method,
        exact_exchange_fraction,
        |alpha: &Array2<f64>, beta: &Array2<f64>| {
            integrator.apply_unrestricted_kernel(&alpha_density, &beta_density, alpha, beta)
        },
    )
}

/// Convenience adapter for a LibXC unrestricted pure tau-meta-GGA.
#[cfg(feature = "libxc")]
pub fn unrestricted_mgga_tddft_from_uks(
    molecule: &mut Molecule,
    uks: &UksResult,
    uks_options: &RksOptions,
    functional_specification: &str,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    let functional = LibxcAssembledMgga::parse(functional_specification)
        .context("failed to construct the LibXC meta-GGA response functional")?;
    unrestricted_mgga_tddft_from_uks_with_functional(
        molecule,
        uks,
        uks_options,
        functional,
        0.0,
        options,
    )
}

/// Convenience adapter for a LibXC unrestricted global-hybrid tau-meta-GGA.
#[cfg(feature = "libxc")]
pub fn unrestricted_hybrid_mgga_tddft_from_uks(
    molecule: &mut Molecule,
    uks: &UksResult,
    uks_options: &RksOptions,
    functional_specification: &str,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    // Keep the entire LibXC semilocal combination, including assembled
    // hybrid exchange plus correlation, in the same normalization as SCF.
    let (functional, exact_exchange_fraction, range) =
        LibxcAssembledMgga::for_response(functional_specification)?;
    ensure!(range == uks.range_separation,
        "response and SCF use different range-separation parameters");
    unrestricted_mgga_tddft_from_uks_with_functional(
        molecule,
        uks,
        uks_options,
        functional,
        exact_exchange_fraction,
        options,
    )
}

/// Convenience adapter for a LibXC pure tau-meta-GGA specification.
#[cfg(feature = "libxc")]
pub fn mgga_tddft_from_rks(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    functional_specification: &str,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    let functional = LibxcAssembledMgga::parse(functional_specification)
        .context("failed to construct the LibXC meta-GGA response functional")?;
    mgga_tddft_from_rks_with_functional(molecule, rks, rks_options, functional, options)
}

/// Convenience adapter for a LibXC global or fixed-range hybrid tau-meta-GGA.
#[cfg(feature = "libxc")]
pub fn hybrid_mgga_tddft_from_rks(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    functional_specification: &str,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    // Keep the entire LibXC semilocal combination, including assembled
    // hybrid exchange plus correlation, in the same normalization as SCF.
    let (functional, exact_exchange_fraction, range) =
        LibxcAssembledMgga::for_response(functional_specification)?;
    ensure!(range == rks.range_separation,
        "response and SCF use different range-separation parameters");
    hybrid_mgga_tddft_from_rks_with_functional(
        molecule,
        rks,
        rks_options,
        functional,
        exact_exchange_fraction,
        options,
    )
}
