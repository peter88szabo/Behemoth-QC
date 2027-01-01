//! Exact dense closed-shell LDA linear response from a converged RKS state.
//!
//! This is intentionally separate from the damped-monopole sTDA/sTDDFT
//! implementation.  The matrices below use the full occupied-virtual space,
//! exact Coulomb integrals, and the analytical local LibXC kernel on the same
//! molecular quadrature as the ground-state calculation.

use anyhow::{bail, ensure, Context, Result};
use ndarray::{s, Array2, Array4};

#[cfg(feature = "libxc")]
use crate::correlation::dft::functionals::{LdaFunctionalChoice, LibxcAssembledLda};
use crate::correlation::dft::functionals::{LdaKernelChannel, LdaKernelFunctional};
use crate::correlation::dft::{MolecularGrid, PreparedXcIntegrator, RksOptions, RksResult};
use crate::molecule::Molecule;

use super::integral_source::PreparedIntegrals;
use super::operator::{ExactTdaDavidsonOperator, RestrictedAoTdaOperator};
use super::rhf::occupied_virtual_dipoles;
use super::coupled_operator::{CoupledOperator, RestrictedAoCoupledOperator};
use super::solver::{
    restricted_configuration_dipoles, solve_exact_response, solve_matrix_free_coupled, solve_matrix_free_tda,
};
use super::types::{
    ExactConfiguration, ExactReferenceMethod, ExactResponseMatrices, ExactResponseMode,
    ExactResponseOptions, ExactResponseResult, ExactResponseSolver, ExactSpinChannel,
};

/// Builds exact pure-LDA closed-shell response matrices.
///
/// `ovov[i,a,j,b]` is `(ia|jb)` in chemists' notation. `xc_response` is the
/// already spin-adapted occupied-virtual kernel block produced by
/// [`PreparedXcIntegrator::build_closed_shell_ov_kernel_matrix`]. Thus, for a
/// closed-shell density, it contains
///
/// - singlet: `integral phi_i phi_a (f_aa + f_ab) phi_j phi_b dr`;
/// - triplet: `integral phi_i phi_a (f_aa - f_ab) phi_j phi_b dr`.
///
/// The pure-LDA equations are `A = Delta epsilon + K` and `B = K`, where the
/// singlet `K` additionally contains `2(ia|jb)`. The triplet channel contains
/// no Hartree response.
pub fn build_exact_lda_response_matrices(
    orbital_energies: &[f64],
    occupied_orbitals: usize,
    ovov: &Array4<f64>,
    xc_response: &Array2<f64>,
    spin_channel: ExactSpinChannel,
) -> Result<ExactResponseMatrices> {
    ensure!(
        spin_channel != ExactSpinChannel::Unrestricted,
        "the restricted LDA response builder requires a singlet or triplet spin-adapted channel"
    );
    let number_of_mos = orbital_energies.len();
    ensure!(
        occupied_orbitals > 0,
        "exact LDA response requires occupied orbitals"
    );
    ensure!(
        occupied_orbitals < number_of_mos,
        "exact LDA response requires at least one virtual orbital"
    );
    ensure!(
        orbital_energies.iter().all(|value| value.is_finite()),
        "exact LDA response received a non-finite orbital energy"
    );
    let virtual_orbitals = number_of_mos - occupied_orbitals;
    ensure!(
        ovov.dim()
            == (
                occupied_orbitals,
                virtual_orbitals,
                occupied_orbitals,
                virtual_orbitals,
            ),
        "exact LDA (ov|ov) integral block has inconsistent dimensions"
    );
    let dimension = occupied_orbitals
        .checked_mul(virtual_orbitals)
        .context("exact LDA response dimension overflow")?;
    ensure!(
        xc_response.dim() == (dimension, dimension),
        "exact LDA XC response block has inconsistent dimensions"
    );
    ensure!(
        ovov.iter()
            .chain(xc_response.iter())
            .all(|value| value.is_finite()),
        "exact LDA response received a non-finite interaction"
    );

    let mut configurations = Vec::with_capacity(dimension);
    for occupied in 0..occupied_orbitals {
        for virtual_local in 0..virtual_orbitals {
            let virtual_orbital = occupied_orbitals + virtual_local;
            configurations.push(ExactConfiguration {
                spin: None,
                occupied,
                virtual_orbital,
                energy_gap: orbital_energies[virtual_orbital] - orbital_energies[occupied],
            });
        }
    }

    let mut a = Array2::<f64>::zeros((dimension, dimension));
    let mut b = Array2::<f64>::zeros((dimension, dimension));
    for i in 0..occupied_orbitals {
        for a_local in 0..virtual_orbitals {
            let ia = i * virtual_orbitals + a_local;
            for j in 0..occupied_orbitals {
                for b_local in 0..virtual_orbitals {
                    let jb = j * virtual_orbitals + b_local;
                    let hartree = match spin_channel {
                        ExactSpinChannel::Singlet => 2.0 * ovov[(i, a_local, j, b_local)],
                        ExactSpinChannel::Triplet => 0.0,
                        ExactSpinChannel::Unrestricted => unreachable!(),
                    };
                    let interaction = hartree + xc_response[(ia, jb)];
                    let gap = if ia == jb {
                        configurations[ia].energy_gap
                    } else {
                        0.0
                    };
                    a[(ia, jb)] = gap + interaction;
                    b[(ia, jb)] = interaction;
                }
            }
        }
    }

    Ok(ExactResponseMatrices {
        reference_method: ExactReferenceMethod::Lda,
        configurations,
        a,
        b,
    })
}

/// Runs exact dense pure-LDA TDA or coupled TDDFT from a converged RKS state.
///
/// `functional` must be exactly the LDA functional used to obtain `rks`, and
/// `rks_options.grid` must describe that ground-state quadrature. This explicit
/// generic entry point is useful for validation and custom LDA kernels.
pub fn lda_tddft_from_rks_with_functional<F: LdaKernelFunctional>(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    functional: F,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!(rks.range_separation.is_none(), "range-separated TDDFT/TDA is not yet supported");
    ensure!(
        rks.converged,
        "exact LDA response requires a converged RKS reference"
    );
    ensure!(
        rks.exact_exchange_fraction.abs() <= 1.0e-14,
        "exact LDA response currently supports pure LDA references only"
    );
    ensure!(
        rks.basis_representation == rks_options.basis_representation,
        "RKS result and response options use different AO representations"
    );
    ensure!(
        options.max_memory_mb > 0,
        "max_memory_mb must be greater than zero"
    );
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
    .context("exact LDA response requires retained exact packed AO ERIs")?;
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
        .context("failed to rebuild the exact LDA response grid")?;
    ensure!(
        grid.len() == rks.grid_points,
        "response grid has {} points but the RKS result reports {}; use the original RKS grid options",
        grid.len(),
        rks.grid_points
    );
    let integrator = PreparedXcIntegrator::new(
        molecule,
        rks.basis_representation,
        grid,
        functional,
        options.max_memory_mb,
    )
    .context("failed to prepare the exact LDA response quadrature")?;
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
        let spin_channel = options.spin_channel;
        let operator = RestrictedAoTdaOperator::new(
            ExactReferenceMethod::Lda,
            &rks.orbital_energies,
            occupied,
            &rks.molecular_orbitals,
            &integrals,
            spin_channel,
            0.0,
            |directions: &[Array2<f64>]| {
                directions
                    .iter()
                    .map(|direction| match spin_channel {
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
            },
        )?;
        let configuration_dipoles =
            restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
        return solve_matrix_free_tda(&operator, &options, Some(&configuration_dipoles));
    }
    if options.response_mode == ExactResponseMode::Coupled
        && options.solver.matrix_free_for(occupied * (number_of_mos - occupied))
    {
        let one_spin_density = rks.density.mapv(|value| 0.5 * value);
        let spin_channel = options.spin_channel;
        let operator = RestrictedAoCoupledOperator::new(
            ExactReferenceMethod::Lda,
            &rks.orbital_energies,
            occupied,
            &rks.molecular_orbitals,
            &integrals,
            spin_channel,
            0.0,
            |directions: &[Array2<f64>]| {
                directions
                    .iter()
                    .map(|direction| match spin_channel {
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
            },
        )?;
        let configuration_dipoles =
            restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
        return solve_matrix_free_coupled(&operator, &options, Some(&configuration_dipoles));
    }
    let kernel_channel = match options.spin_channel {
        ExactSpinChannel::Singlet => LdaKernelChannel::Density,
        ExactSpinChannel::Triplet => LdaKernelChannel::Spin,
        ExactSpinChannel::Unrestricted => {
            bail!("restricted LDA response cannot use an unrestricted spin channel")
        }
    };
    let xc_response = integrator
        .build_closed_shell_ov_kernel_matrix(
            &rks.density,
            occupied_coefficients,
            virtual_coefficients,
            kernel_channel,
        )
        .context("failed to integrate the exact LDA occupied-virtual XC kernel")?;
    let ovov = integrals.block(
        &rks.molecular_orbitals,
        0..occupied,
        occupied..number_of_mos,
        0..occupied,
        occupied..number_of_mos,
        options.max_memory_mb,
    )
    .context("failed to transform exact LDA (ov|ov) integrals")?;
    let matrices = build_exact_lda_response_matrices(
        &rks.orbital_energies,
        occupied,
        &ovov,
        &xc_response,
        options.spin_channel,
    )?;
    solve_exact_response(matrices, &options, Some(&mo_dipoles))
}

/// Production convenience adapter for the LibXC LDA choices used by RKS.
#[cfg(feature = "libxc")]
pub fn lda_tddft_from_rks(
    molecule: &mut Molecule,
    rks: &RksResult,
    rks_options: &RksOptions,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    let spec = match rks_options.functional {
        LdaFunctionalChoice::Svwn5 => "lda_x+lda_c_vwn",
        LdaFunctionalChoice::SlaterPw92 => "lda_x+lda_c_pw",
        LdaFunctionalChoice::Svwn5Legacy | LdaFunctionalChoice::SlaterPw92Legacy => {
            bail!(
                "exact LDA TDDFT requires an analytical LibXC fxc kernel; choose a production LibXC LDA functional"
            )
        }
    };
    let functional = LibxcAssembledLda::parse(spec)
        .context("failed to construct the LibXC LDA response functional")?;
    lda_tddft_from_rks_with_functional(molecule, rks, rks_options, functional, options)
}
