//! Exact dense unrestricted LDA and GGA response from a converged UKS reference.
//!
//! Alpha and beta occupied-virtual excitations remain separate. This is not a
//! closed-shell spin adaptation: all four Hartree-plus-XC response blocks are
//! built explicitly, and transition dipoles carry unit spin-orbital factors.

use anyhow::{bail, ensure, Context, Result};
use ndarray::{s, Array2, Array4};

use crate::correlation::dft::functionals::{GgaKernelFunctional, LdaKernelFunctional};
#[cfg(feature = "libxc")]
use crate::correlation::dft::functionals::{
    LdaFunctionalChoice, LibxcAssembledGga, LibxcAssembledLda, LibxcHybridGga,
};
use crate::correlation::dft::{
    MolecularGrid, PreparedGgaXcIntegrator, PreparedXcIntegrator, RksOptions, UksResult,
};
use crate::molecule::Molecule;

use super::integral_source::PreparedIntegrals;
use super::operator::UnrestrictedAoTdaOperator;
use super::rhf::occupied_virtual_dipoles;
use super::solver::{
    solve_exact_response_with_configuration_dipoles, solve_matrix_free_coupled, solve_matrix_free_tda,
};
use super::unrestricted_coupled_operator::UnrestrictedAoCoupledOperator;
use super::types::{
    ExactConfiguration, ExactOrbitalSpin, ExactReferenceMethod, ExactResponseMatrices,
    ExactResponseMode, ExactResponseOptions, ExactResponseResult, ExactResponseSolver,
    ExactSpinChannel,
};

/// Builds exact unrestricted pure-LDA A and B matrices.
///
/// Configurations are ordered alpha `(i,a)` first and beta `(i,a)` second.
/// The three ERI tensors are chemists-notation `(ia|jb)` blocks. The complete
/// `xc_response` has the same combined configuration ordering and contains
/// `f_aa`, `f_ab=f_ba`, and `f_bb` in their corresponding quadrants.
#[allow(clippy::too_many_arguments)]
pub fn build_exact_unrestricted_lda_response_matrices(
    alpha_orbital_energies: &[f64],
    beta_orbital_energies: &[f64],
    alpha_occupied_orbitals: usize,
    beta_occupied_orbitals: usize,
    alpha_alpha_ovov: &Array4<f64>,
    alpha_beta_ovov: &Array4<f64>,
    beta_beta_ovov: &Array4<f64>,
    xc_response: &Array2<f64>,
) -> Result<ExactResponseMatrices> {
    ensure!(
        alpha_occupied_orbitals > 0 && alpha_occupied_orbitals < alpha_orbital_energies.len(),
        "unrestricted LDA response requires occupied and virtual alpha orbitals"
    );
    ensure!(
        beta_occupied_orbitals > 0 && beta_occupied_orbitals < beta_orbital_energies.len(),
        "unrestricted LDA response requires occupied and virtual beta orbitals"
    );
    ensure!(
        alpha_orbital_energies
            .iter()
            .chain(beta_orbital_energies.iter())
            .all(|value| value.is_finite()),
        "unrestricted LDA response received a non-finite orbital energy"
    );
    let alpha_virtual_orbitals = alpha_orbital_energies.len() - alpha_occupied_orbitals;
    let beta_virtual_orbitals = beta_orbital_energies.len() - beta_occupied_orbitals;
    ensure!(
        alpha_alpha_ovov.dim()
            == (
                alpha_occupied_orbitals,
                alpha_virtual_orbitals,
                alpha_occupied_orbitals,
                alpha_virtual_orbitals,
            ),
        "unrestricted LDA alpha-alpha (ov|ov) block has inconsistent dimensions"
    );
    ensure!(
        alpha_beta_ovov.dim()
            == (
                alpha_occupied_orbitals,
                alpha_virtual_orbitals,
                beta_occupied_orbitals,
                beta_virtual_orbitals,
            ),
        "unrestricted LDA alpha-beta (ov|ov) block has inconsistent dimensions"
    );
    ensure!(
        beta_beta_ovov.dim()
            == (
                beta_occupied_orbitals,
                beta_virtual_orbitals,
                beta_occupied_orbitals,
                beta_virtual_orbitals,
            ),
        "unrestricted LDA beta-beta (ov|ov) block has inconsistent dimensions"
    );
    let alpha_dimension = alpha_occupied_orbitals
        .checked_mul(alpha_virtual_orbitals)
        .context("unrestricted LDA alpha response dimension overflow")?;
    let beta_dimension = beta_occupied_orbitals
        .checked_mul(beta_virtual_orbitals)
        .context("unrestricted LDA beta response dimension overflow")?;
    let dimension = alpha_dimension
        .checked_add(beta_dimension)
        .context("unrestricted LDA response dimension overflow")?;
    ensure!(
        xc_response.dim() == (dimension, dimension),
        "unrestricted LDA XC response block has inconsistent dimensions"
    );
    ensure!(
        alpha_alpha_ovov
            .iter()
            .chain(alpha_beta_ovov.iter())
            .chain(beta_beta_ovov.iter())
            .chain(xc_response.iter())
            .all(|value| value.is_finite()),
        "unrestricted LDA response received a non-finite interaction"
    );

    let mut configurations = Vec::with_capacity(dimension);
    for occupied in 0..alpha_occupied_orbitals {
        for virtual_local in 0..alpha_virtual_orbitals {
            let virtual_orbital = alpha_occupied_orbitals + virtual_local;
            configurations.push(ExactConfiguration {
                spin: Some(ExactOrbitalSpin::Alpha),
                occupied,
                virtual_orbital,
                energy_gap: alpha_orbital_energies[virtual_orbital]
                    - alpha_orbital_energies[occupied],
            });
        }
    }
    for occupied in 0..beta_occupied_orbitals {
        for virtual_local in 0..beta_virtual_orbitals {
            let virtual_orbital = beta_occupied_orbitals + virtual_local;
            configurations.push(ExactConfiguration {
                spin: Some(ExactOrbitalSpin::Beta),
                occupied,
                virtual_orbital,
                energy_gap: beta_orbital_energies[virtual_orbital]
                    - beta_orbital_energies[occupied],
            });
        }
    }

    let mut interaction = xc_response.clone();
    for i in 0..alpha_occupied_orbitals {
        for a in 0..alpha_virtual_orbitals {
            let ia = i * alpha_virtual_orbitals + a;
            for j in 0..alpha_occupied_orbitals {
                for b in 0..alpha_virtual_orbitals {
                    let jb = j * alpha_virtual_orbitals + b;
                    interaction[(ia, jb)] += alpha_alpha_ovov[(i, a, j, b)];
                }
            }
            for j in 0..beta_occupied_orbitals {
                for b in 0..beta_virtual_orbitals {
                    let jb = alpha_dimension + j * beta_virtual_orbitals + b;
                    let value = alpha_beta_ovov[(i, a, j, b)];
                    interaction[(ia, jb)] += value;
                    interaction[(jb, ia)] += value;
                }
            }
        }
    }
    for i in 0..beta_occupied_orbitals {
        for a in 0..beta_virtual_orbitals {
            let ia = alpha_dimension + i * beta_virtual_orbitals + a;
            for j in 0..beta_occupied_orbitals {
                for b in 0..beta_virtual_orbitals {
                    let jb = alpha_dimension + j * beta_virtual_orbitals + b;
                    interaction[(ia, jb)] += beta_beta_ovov[(i, a, j, b)];
                }
            }
        }
    }
    let mut a = interaction.clone();
    for configuration in 0..dimension {
        a[(configuration, configuration)] += configurations[configuration].energy_gap;
    }
    Ok(ExactResponseMatrices {
        reference_method: ExactReferenceMethod::UnrestrictedLda,
        configurations,
        a,
        b: interaction,
    })
}

/// Builds exact unrestricted pure-GGA matrices from a precontracted complete
/// polarized GGA XC kernel. Once integrated, LDA and GGA have the same
/// spin-orbital matrix structure; this wrapper records the actual reference.
#[allow(clippy::too_many_arguments)]
pub fn build_exact_unrestricted_gga_response_matrices(
    alpha_orbital_energies: &[f64],
    beta_orbital_energies: &[f64],
    alpha_occupied_orbitals: usize,
    beta_occupied_orbitals: usize,
    alpha_alpha_ovov: &Array4<f64>,
    alpha_beta_ovov: &Array4<f64>,
    beta_beta_ovov: &Array4<f64>,
    xc_response: &Array2<f64>,
) -> Result<ExactResponseMatrices> {
    let mut matrices = build_exact_unrestricted_lda_response_matrices(
        alpha_orbital_energies,
        beta_orbital_energies,
        alpha_occupied_orbitals,
        beta_occupied_orbitals,
        alpha_alpha_ovov,
        alpha_beta_ovov,
        beta_beta_ovov,
        xc_response,
    )?;
    matrices.reference_method = ExactReferenceMethod::UnrestrictedGga;
    Ok(matrices)
}

/// Builds exact unrestricted full-range global-hybrid GGA response matrices.
///
/// The Hartree and semilocal GGA terms are identical to the pure-GGA builder.
/// Exact exchange affects only equal-spin blocks:
///
/// ```text
/// A^s(ia,jb) -= a_x (ij|ab)
/// B^s(ia,jb) -= a_x (ib|ja).
/// ```
///
/// Opposite-spin blocks contain no HF exchange.
#[allow(clippy::too_many_arguments)]
pub fn build_exact_unrestricted_hybrid_gga_response_matrices(
    alpha_orbital_energies: &[f64],
    beta_orbital_energies: &[f64],
    alpha_occupied_orbitals: usize,
    beta_occupied_orbitals: usize,
    alpha_alpha_ovov: &Array4<f64>,
    alpha_beta_ovov: &Array4<f64>,
    beta_beta_ovov: &Array4<f64>,
    alpha_alpha_oovv: &Array4<f64>,
    beta_beta_oovv: &Array4<f64>,
    xc_response: &Array2<f64>,
    exact_exchange_fraction: f64,
) -> Result<ExactResponseMatrices> {
    ensure!(
        exact_exchange_fraction.is_finite()
            && exact_exchange_fraction > 0.0
            && exact_exchange_fraction <= 1.0,
        "unrestricted global-hybrid exact-exchange fraction must be finite and in (0, 1]"
    );
    ensure!(
        alpha_occupied_orbitals > 0
            && alpha_occupied_orbitals < alpha_orbital_energies.len(),
        "unrestricted hybrid-GGA alpha occupied-orbital count is inconsistent with the orbital energies"
    );
    ensure!(
        beta_occupied_orbitals > 0 && beta_occupied_orbitals < beta_orbital_energies.len(),
        "unrestricted hybrid-GGA beta occupied-orbital count is inconsistent with the orbital energies"
    );
    let alpha_virtual_orbitals = alpha_orbital_energies.len() - alpha_occupied_orbitals;
    let beta_virtual_orbitals = beta_orbital_energies.len() - beta_occupied_orbitals;
    ensure!(
        alpha_alpha_oovv.dim()
            == (
                alpha_occupied_orbitals,
                alpha_occupied_orbitals,
                alpha_virtual_orbitals,
                alpha_virtual_orbitals,
            ),
        "unrestricted hybrid-GGA alpha-alpha (oo|vv) block has inconsistent dimensions"
    );
    ensure!(
        beta_beta_oovv.dim()
            == (
                beta_occupied_orbitals,
                beta_occupied_orbitals,
                beta_virtual_orbitals,
                beta_virtual_orbitals,
            ),
        "unrestricted hybrid-GGA beta-beta (oo|vv) block has inconsistent dimensions"
    );
    ensure!(
        alpha_alpha_oovv
            .iter()
            .chain(beta_beta_oovv.iter())
            .all(|value| value.is_finite()),
        "unrestricted hybrid-GGA response received a non-finite exchange integral"
    );

    let mut matrices = build_exact_unrestricted_gga_response_matrices(
        alpha_orbital_energies,
        beta_orbital_energies,
        alpha_occupied_orbitals,
        beta_occupied_orbitals,
        alpha_alpha_ovov,
        alpha_beta_ovov,
        beta_beta_ovov,
        xc_response,
    )?;
    let alpha_dimension = alpha_occupied_orbitals * alpha_virtual_orbitals;
    for i in 0..alpha_occupied_orbitals {
        for a in 0..alpha_virtual_orbitals {
            let ia = i * alpha_virtual_orbitals + a;
            for j in 0..alpha_occupied_orbitals {
                for b in 0..alpha_virtual_orbitals {
                    let jb = j * alpha_virtual_orbitals + b;
                    matrices.a[(ia, jb)] -=
                        exact_exchange_fraction * alpha_alpha_oovv[(i, j, a, b)];
                    matrices.b[(ia, jb)] -=
                        exact_exchange_fraction * alpha_alpha_ovov[(i, b, j, a)];
                }
            }
        }
    }
    for i in 0..beta_occupied_orbitals {
        for a in 0..beta_virtual_orbitals {
            let ia = alpha_dimension + i * beta_virtual_orbitals + a;
            for j in 0..beta_occupied_orbitals {
                for b in 0..beta_virtual_orbitals {
                    let jb = alpha_dimension + j * beta_virtual_orbitals + b;
                    matrices.a[(ia, jb)] -= exact_exchange_fraction * beta_beta_oovv[(i, j, a, b)];
                    matrices.b[(ia, jb)] -= exact_exchange_fraction * beta_beta_ovov[(i, b, j, a)];
                }
            }
        }
    }
    matrices.reference_method = ExactReferenceMethod::UnrestrictedHybridGga;
    Ok(matrices)
}

/// Runs exact unrestricted pure-LDA TDA or coupled TDDFT from a UKS state.
pub fn unrestricted_lda_tddft_from_uks_with_functional<F: LdaKernelFunctional>(
    molecule: &mut Molecule,
    uks: &UksResult,
    uks_options: &RksOptions,
    functional: F,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!(uks.range_separation.is_none(), "range-separated TDDFT/TDA is not yet supported");
    ensure!(
        uks.converged,
        "exact unrestricted LDA response requires a converged UKS reference"
    );
    ensure!(
        uks.exact_exchange_fraction.abs() <= 1.0e-14,
        "exact unrestricted LDA response currently supports pure LDA references only"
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
        options.stability_tolerance.is_finite() && options.stability_tolerance > 0.0,
        "exact response stability_tolerance must be positive and finite"
    );

    let integrals = PreparedIntegrals::prepare(
        molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )
    .context("exact unrestricted LDA response requires retained exact packed AO ERIs")?;
    let (number_of_aos, alpha_mos) = uks.alpha_molecular_orbitals.dim();
    let (beta_aos, beta_mos) = uks.beta_molecular_orbitals.dim();
    ensure!(
        number_of_aos == beta_aos && number_of_aos == integrals.number_of_aos(),
        "UKS orbitals and AO ERIs do not match"
    );
    ensure!(
        uks.alpha_orbital_energies.len() == alpha_mos
            && uks.beta_orbital_energies.len() == beta_mos,
        "UKS orbital energies and coefficients do not match"
    );
    let alpha_occupied = uks.alpha_electrons;
    let beta_occupied = uks.beta_electrons;
    ensure!(
        alpha_occupied > 0
            && alpha_occupied < alpha_mos
            && beta_occupied > 0
            && beta_occupied < beta_mos,
        "UKS reference has an empty occupied-virtual spin response space"
    );

    let grid = MolecularGrid::build(molecule, &uks_options.grid)
        .context("failed to rebuild the exact unrestricted LDA response grid")?;
    ensure!(
        grid.len() == uks.grid_points,
        "response grid has {} points but the UKS result reports {}; use the original UKS grid options",
        grid.len(),
        uks.grid_points
    );
    let integrator = PreparedXcIntegrator::new(
        molecule,
        uks.basis_representation,
        grid,
        functional,
        options.max_memory_mb,
    )
    .context("failed to prepare the exact unrestricted LDA response quadrature")?;
    let alpha_occupied_coefficients = uks
        .alpha_molecular_orbitals
        .slice(s![.., 0..alpha_occupied]);
    let alpha_virtual_coefficients = uks
        .alpha_molecular_orbitals
        .slice(s![.., alpha_occupied..alpha_mos]);
    let beta_occupied_coefficients = uks.beta_molecular_orbitals.slice(s![.., 0..beta_occupied]);
    let beta_virtual_coefficients = uks
        .beta_molecular_orbitals
        .slice(s![.., beta_occupied..beta_mos]);
    // TDA and full TDDFT alike: the dense path builds the whole nS x nS
    // matrices, which a spectrum of a few roots never needs.
    if options.solver.matrix_free_for(
        alpha_occupied * (alpha_mos - alpha_occupied) + beta_occupied * (beta_mos - beta_occupied),
    ) {
        return solve_unrestricted_matrix_free(
            molecule,
            uks,
            &options,
            ExactReferenceMethod::UnrestrictedLda,
            0.0,
            |alpha, beta| {
                integrator.apply_unrestricted_kernel(
                    &uks.alpha_density,
                    &uks.beta_density,
                    alpha,
                    beta,
                )
            },
        );
    }
    let xc_response = integrator
        .build_unrestricted_ov_kernel_matrix(
            &uks.alpha_density,
            &uks.beta_density,
            alpha_occupied_coefficients,
            alpha_virtual_coefficients,
            beta_occupied_coefficients,
            beta_virtual_coefficients,
        )
        .context("failed to integrate the unrestricted LDA occupied-virtual XC kernel")?;

    finish_unrestricted_semilocal_response(
        molecule,
        uks,
        &options,
        xc_response,
        ExactReferenceMethod::UnrestrictedLda,
        None,
    )
}

fn finish_unrestricted_semilocal_response(
    molecule: &mut Molecule,
    uks: &UksResult,
    options: &ExactResponseOptions,
    xc_response: Array2<f64>,
    reference_method: ExactReferenceMethod,
    exact_exchange_fraction: Option<f64>,
) -> Result<ExactResponseResult> {
    let integrals = PreparedIntegrals::prepare_for_range(
        molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
        uks.range_separation,
    )
    .context("exact unrestricted semilocal response requires retained exact packed AO ERIs")?;
    let (number_of_aos, alpha_mos) = uks.alpha_molecular_orbitals.dim();
    let beta_mos = uks.beta_molecular_orbitals.ncols();
    let alpha_occupied = uks.alpha_electrons;
    let beta_occupied = uks.beta_electrons;
    let mut combined_coefficients = Array2::<f64>::zeros((number_of_aos, alpha_mos + beta_mos));
    combined_coefficients
        .slice_mut(s![.., 0..alpha_mos])
        .assign(&uks.alpha_molecular_orbitals);
    combined_coefficients
        .slice_mut(s![.., alpha_mos..alpha_mos + beta_mos])
        .assign(&uks.beta_molecular_orbitals);
    let alpha_alpha_ovov = integrals.block(
        &combined_coefficients,
        0..alpha_occupied,
        alpha_occupied..alpha_mos,
        0..alpha_occupied,
        alpha_occupied..alpha_mos,
        options.max_memory_mb,
    )
    .context("failed to transform unrestricted LDA alpha-alpha (ov|ov) integrals")?;
    let beta_offset = alpha_mos;
    let alpha_beta_ovov = integrals.block(
        &combined_coefficients,
        0..alpha_occupied,
        alpha_occupied..alpha_mos,
        beta_offset..beta_offset + beta_occupied,
        beta_offset + beta_occupied..beta_offset + beta_mos,
        options.max_memory_mb,
    )
    .context("failed to transform unrestricted LDA alpha-beta (ov|ov) integrals")?;
    let beta_beta_ovov = integrals.block(
        &combined_coefficients,
        beta_offset..beta_offset + beta_occupied,
        beta_offset + beta_occupied..beta_offset + beta_mos,
        beta_offset..beta_offset + beta_occupied,
        beta_offset + beta_occupied..beta_offset + beta_mos,
        options.max_memory_mb,
    )
    .context("failed to transform unrestricted LDA beta-beta (ov|ov) integrals")?;
    let mut matrices = if let Some(exact_exchange_fraction) = exact_exchange_fraction {
        let alpha_alpha_oovv = integrals.exchange_block(
            &combined_coefficients,
            0..alpha_occupied,
            0..alpha_occupied,
            alpha_occupied..alpha_mos,
            alpha_occupied..alpha_mos,
            options.max_memory_mb,
        )
        .context("failed to transform unrestricted hybrid-GGA alpha-alpha (oo|vv) integrals")?;
        let beta_beta_oovv = integrals.exchange_block(
            &combined_coefficients,
            beta_offset..beta_offset + beta_occupied,
            beta_offset..beta_offset + beta_occupied,
            beta_offset + beta_occupied..beta_offset + beta_mos,
            beta_offset + beta_occupied..beta_offset + beta_mos,
            options.max_memory_mb,
        )
        .context("failed to transform unrestricted hybrid-GGA beta-beta (oo|vv) integrals")?;
        build_exact_unrestricted_hybrid_gga_response_matrices(
            &uks.alpha_orbital_energies,
            &uks.beta_orbital_energies,
            alpha_occupied,
            beta_occupied,
            &alpha_alpha_ovov,
            &alpha_beta_ovov,
            &beta_beta_ovov,
            &alpha_alpha_oovv,
            &beta_beta_oovv,
            &xc_response,
            exact_exchange_fraction,
        )?
    } else {
        build_exact_unrestricted_lda_response_matrices(
            &uks.alpha_orbital_energies,
            &uks.beta_orbital_energies,
            alpha_occupied,
            beta_occupied,
            &alpha_alpha_ovov,
            &alpha_beta_ovov,
            &beta_beta_ovov,
            &xc_response,
        )?
    };
    if uks.range_separation.is_some() {
        let alpha_exchange=integrals.exchange_block(&combined_coefficients,
            0..alpha_occupied,alpha_occupied..alpha_mos,0..alpha_occupied,alpha_occupied..alpha_mos,
            options.max_memory_mb)?;
        let beta_exchange=integrals.exchange_block(&combined_coefficients,
            beta_offset..beta_offset+beta_occupied,beta_offset+beta_occupied..beta_offset+beta_mos,
            beta_offset..beta_offset+beta_occupied,beta_offset+beta_occupied..beta_offset+beta_mos,
            options.max_memory_mb)?;
        let fraction=exact_exchange_fraction.context("separated response is missing exchange")?;
        super::range_integrals::correct_exchange_b(&mut matrices.b,&alpha_alpha_ovov,&alpha_exchange,0,fraction);
        let offset=alpha_occupied*(alpha_mos-alpha_occupied);
        super::range_integrals::correct_exchange_b(&mut matrices.b,&beta_beta_ovov,&beta_exchange,offset,fraction);
    }
    matrices.reference_method = reference_method;

    let alpha_dipoles = occupied_virtual_dipoles(
        molecule,
        uks.basis_representation,
        &uks.alpha_molecular_orbitals,
        alpha_occupied,
    )?;
    let beta_dipoles = occupied_virtual_dipoles(
        molecule,
        uks.basis_representation,
        &uks.beta_molecular_orbitals,
        beta_occupied,
    )?;
    let alpha_virtuals = alpha_mos - alpha_occupied;
    let beta_virtuals = beta_mos - beta_occupied;
    let alpha_dimension = alpha_occupied * alpha_virtuals;
    let beta_dimension = beta_occupied * beta_virtuals;
    let mut configuration_dipoles = Array2::<f64>::zeros((alpha_dimension + beta_dimension, 3));
    for i in 0..alpha_occupied {
        for a in 0..alpha_virtuals {
            let ia = i * alpha_virtuals + a;
            for axis in 0..3 {
                configuration_dipoles[(ia, axis)] = alpha_dipoles[axis][(i, a)];
            }
        }
    }
    for i in 0..beta_occupied {
        for a in 0..beta_virtuals {
            let ia = alpha_dimension + i * beta_virtuals + a;
            for axis in 0..3 {
                configuration_dipoles[(ia, axis)] = beta_dipoles[axis][(i, a)];
            }
        }
    }
    solve_exact_response_with_configuration_dipoles(matrices, options, Some(&configuration_dipoles))
}

pub(super) fn solve_unrestricted_matrix_free<F>(
    molecule: &mut Molecule,
    uks: &UksResult,
    options: &ExactResponseOptions,
    method: ExactReferenceMethod,
    exact_exchange_fraction: f64,
    xc_action: F,
) -> Result<ExactResponseResult>
where
    F: Fn(&Array2<f64>, &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)>,
{
    let integrals = PreparedIntegrals::prepare_for_range(
        molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
        uks.range_separation,
    )
    .context("matrix-free unrestricted TDA requires retained packed AO ERIs")?;
    let alpha_dipoles = occupied_virtual_dipoles(
        molecule,
        uks.basis_representation,
        &uks.alpha_molecular_orbitals,
        uks.alpha_electrons,
    )?;
    let beta_dipoles = occupied_virtual_dipoles(
        molecule,
        uks.basis_representation,
        &uks.beta_molecular_orbitals,
        uks.beta_electrons,
    )?;
    let alpha_virtuals = uks.alpha_molecular_orbitals.ncols() - uks.alpha_electrons;
    let beta_virtuals = uks.beta_molecular_orbitals.ncols() - uks.beta_electrons;
    let alpha_dimension = uks.alpha_electrons * alpha_virtuals;
    let mut configuration_dipoles =
        Array2::zeros((alpha_dimension + uks.beta_electrons * beta_virtuals, 3));
    for i in 0..uks.alpha_electrons {
        for a in 0..alpha_virtuals {
            for axis in 0..3 {
                configuration_dipoles[(i * alpha_virtuals + a, axis)] = alpha_dipoles[axis][(i, a)];
            }
        }
    }
    for i in 0..uks.beta_electrons {
        for a in 0..beta_virtuals {
            for axis in 0..3 {
                configuration_dipoles[(alpha_dimension + i * beta_virtuals + a, axis)] =
                    beta_dipoles[axis][(i, a)];
            }
        }
    }
    if options.response_mode == ExactResponseMode::Coupled {
        let operator = UnrestrictedAoCoupledOperator::new(
            method,
            &uks.alpha_orbital_energies,
            &uks.beta_orbital_energies,
            uks.alpha_electrons,
            uks.beta_electrons,
            &uks.alpha_molecular_orbitals,
            &uks.beta_molecular_orbitals,
            &integrals,
            exact_exchange_fraction,
            xc_action,
        )?;
        solve_matrix_free_coupled(&operator, options, Some(&configuration_dipoles))
    } else {
        let operator = UnrestrictedAoTdaOperator::new(
            method,
            &uks.alpha_orbital_energies,
            &uks.beta_orbital_energies,
            uks.alpha_electrons,
            uks.beta_electrons,
            &uks.alpha_molecular_orbitals,
            &uks.beta_molecular_orbitals,
            &integrals,
            exact_exchange_fraction,
            xc_action,
        )?;
        solve_matrix_free_tda(&operator, options, Some(&configuration_dipoles))
    }
}

/// Runs exact unrestricted pure-GGA TDA or coupled TDDFT from a converged UKS
/// state. The supplied functional and grid options must be identical to those
/// used to obtain the UKS reference.
pub fn unrestricted_gga_tddft_from_uks_with_functional<F: GgaKernelFunctional>(
    molecule: &mut Molecule,
    uks: &UksResult,
    uks_options: &RksOptions,
    functional: F,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!(uks.range_separation.is_none(), "range-separated TDDFT/TDA is not yet supported");
    ensure!(
        uks.converged,
        "exact unrestricted GGA response requires a converged UKS reference"
    );
    ensure!(
        uks.exact_exchange_fraction.abs() <= 1.0e-14,
        "exact unrestricted GGA response currently supports pure GGA references only"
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
        options.stability_tolerance.is_finite() && options.stability_tolerance > 0.0,
        "exact response stability_tolerance must be positive and finite"
    );

    let integrals = PreparedIntegrals::prepare(
        molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )
    .context("exact unrestricted GGA response requires retained exact packed AO ERIs")?;
    let (number_of_aos, alpha_mos) = uks.alpha_molecular_orbitals.dim();
    let (beta_aos, beta_mos) = uks.beta_molecular_orbitals.dim();
    ensure!(
        number_of_aos == beta_aos && number_of_aos == integrals.number_of_aos(),
        "UKS orbitals and AO ERIs do not match"
    );
    ensure!(
        uks.alpha_orbital_energies.len() == alpha_mos
            && uks.beta_orbital_energies.len() == beta_mos,
        "UKS orbital energies and coefficients do not match"
    );
    let alpha_occupied = uks.alpha_electrons;
    let beta_occupied = uks.beta_electrons;
    ensure!(
        alpha_occupied > 0
            && alpha_occupied < alpha_mos
            && beta_occupied > 0
            && beta_occupied < beta_mos,
        "UKS reference has an empty occupied-virtual spin response space"
    );

    let grid = MolecularGrid::build(molecule, &uks_options.grid)
        .context("failed to rebuild the exact unrestricted GGA response grid")?;
    ensure!(
        grid.len() == uks.grid_points,
        "response grid has {} points but the UKS result reports {}; use the original UKS grid options",
        grid.len(),
        uks.grid_points
    );
    let integrator = PreparedGgaXcIntegrator::new(
        molecule,
        uks.basis_representation,
        grid,
        functional,
        options.max_memory_mb,
    )
    .context("failed to prepare the exact unrestricted GGA response quadrature")?;
    let alpha_occupied_coefficients = uks
        .alpha_molecular_orbitals
        .slice(s![.., 0..alpha_occupied]);
    let alpha_virtual_coefficients = uks
        .alpha_molecular_orbitals
        .slice(s![.., alpha_occupied..alpha_mos]);
    let beta_occupied_coefficients = uks.beta_molecular_orbitals.slice(s![.., 0..beta_occupied]);
    let beta_virtual_coefficients = uks
        .beta_molecular_orbitals
        .slice(s![.., beta_occupied..beta_mos]);
    // TDA and full TDDFT alike: the dense path builds the whole nS x nS
    // matrices, which a spectrum of a few roots never needs.
    if options.solver.matrix_free_for(
        alpha_occupied * (alpha_mos - alpha_occupied) + beta_occupied * (beta_mos - beta_occupied),
    ) {
        return solve_unrestricted_matrix_free(
            molecule,
            uks,
            &options,
            ExactReferenceMethod::UnrestrictedGga,
            0.0,
            |alpha, beta| {
                integrator.apply_unrestricted_kernel(
                    &uks.alpha_density,
                    &uks.beta_density,
                    alpha,
                    beta,
                )
            },
        );
    }
    let xc_response = integrator
        .build_unrestricted_ov_kernel_matrix(
            &uks.alpha_density,
            &uks.beta_density,
            alpha_occupied_coefficients,
            alpha_virtual_coefficients,
            beta_occupied_coefficients,
            beta_virtual_coefficients,
        )
        .context("failed to integrate the unrestricted GGA occupied-virtual XC kernel")?;
    finish_unrestricted_semilocal_response(
        molecule,
        uks,
        &options,
        xc_response,
        ExactReferenceMethod::UnrestrictedGga,
        None,
    )
}

/// Production LibXC adapter. `functional_specification` must name the same
/// pure GGA used in the UKS ground state, for example
/// `gga_x_pbe+gga_c_pbe`.
#[cfg(feature = "libxc")]
pub fn unrestricted_gga_tddft_from_uks(
    molecule: &mut Molecule,
    uks: &UksResult,
    uks_options: &RksOptions,
    functional_specification: &str,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    let functional = LibxcAssembledGga::parse(functional_specification)
        .context("failed to construct the LibXC unrestricted GGA response functional")?;
    unrestricted_gga_tddft_from_uks_with_functional(molecule, uks, uks_options, functional, options)
}

/// Runs unrestricted hybrid GGA TDA or coupled TDDFT from a converged UKS state.
/// Full Hartree acts between both spins; only same-spin exchange uses the
/// reference's weighted SR/LR kernel. A custom functional must reproduce the
/// reference's semilocal Hessian, including its hybrid mixing coefficients.
pub fn unrestricted_hybrid_gga_tddft_from_uks_with_functional<F: GgaKernelFunctional>(
    molecule: &mut Molecule,
    uks: &UksResult,
    uks_options: &RksOptions,
    functional: F,
    exact_exchange_fraction: f64,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!(
        uks.converged,
        "exact unrestricted hybrid-GGA response requires a converged UKS reference"
    );
    ensure!(
        exact_exchange_fraction.is_finite()
            && (exact_exchange_fraction > 0.0 || (uks.range_separation.is_some() && exact_exchange_fraction == 0.0))
            && exact_exchange_fraction <= 1.0,
        "hybrid fraction must be in (0,1], or zero for a long-range-only hybrid"
    );
    ensure!(
        (uks.exact_exchange_fraction - exact_exchange_fraction).abs() <= 1.0e-12,
        "UKS exact-exchange fraction ({:.12}) differs from the response functional ({exact_exchange_fraction:.12})",
        uks.exact_exchange_fraction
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
        options.stability_tolerance.is_finite() && options.stability_tolerance > 0.0,
        "exact response stability_tolerance must be positive and finite"
    );

    // The screened tensor includes a_SR/a_LR, so all exchange contractions
    // use unit prefactor. The SCF fraction above still checks provenance.
    let response_fraction=if uks.range_separation.is_some() {1.0} else {exact_exchange_fraction};
    let integrals = PreparedIntegrals::prepare_for_range(
        molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
        uks.range_separation,
    )
    .context("exact unrestricted hybrid-GGA response requires retained exact packed AO ERIs")?;
    let (number_of_aos, alpha_mos) = uks.alpha_molecular_orbitals.dim();
    let (beta_aos, beta_mos) = uks.beta_molecular_orbitals.dim();
    ensure!(
        number_of_aos == beta_aos && number_of_aos == integrals.number_of_aos(),
        "UKS orbitals and AO ERIs do not match"
    );
    ensure!(
        uks.alpha_orbital_energies.len() == alpha_mos
            && uks.beta_orbital_energies.len() == beta_mos,
        "UKS orbital energies and coefficients do not match"
    );
    let alpha_occupied = uks.alpha_electrons;
    let beta_occupied = uks.beta_electrons;
    ensure!(
        alpha_occupied > 0
            && alpha_occupied < alpha_mos
            && beta_occupied > 0
            && beta_occupied < beta_mos,
        "UKS reference has an empty occupied-virtual spin response space"
    );

    drop(integrals);
    let grid = MolecularGrid::build(molecule, &uks_options.grid)
        .context("failed to rebuild the exact unrestricted hybrid-GGA response grid")?;
    ensure!(
        grid.len() == uks.grid_points,
        "response grid has {} points but the UKS result reports {}; use the original UKS grid options",
        grid.len(),
        uks.grid_points
    );
    let integrator = PreparedGgaXcIntegrator::new(
        molecule,
        uks.basis_representation,
        grid,
        functional,
        options.max_memory_mb,
    )
    .context("failed to prepare the exact unrestricted hybrid-GGA response quadrature")?;
    let alpha_occupied_coefficients = uks
        .alpha_molecular_orbitals
        .slice(s![.., 0..alpha_occupied]);
    let alpha_virtual_coefficients = uks
        .alpha_molecular_orbitals
        .slice(s![.., alpha_occupied..alpha_mos]);
    let beta_occupied_coefficients = uks.beta_molecular_orbitals.slice(s![.., 0..beta_occupied]);
    let beta_virtual_coefficients = uks
        .beta_molecular_orbitals
        .slice(s![.., beta_occupied..beta_mos]);
    // TDA and full TDDFT alike: the dense path builds the whole nS x nS
    // matrices, which a spectrum of a few roots never needs.
    if options.solver.matrix_free_for(
        alpha_occupied * (alpha_mos - alpha_occupied) + beta_occupied * (beta_mos - beta_occupied),
    ) {
        return solve_unrestricted_matrix_free(
            molecule,
            uks,
            &options,
            ExactReferenceMethod::UnrestrictedHybridGga,
            response_fraction,
            |alpha, beta| {
                integrator.apply_unrestricted_kernel(
                    &uks.alpha_density,
                    &uks.beta_density,
                    alpha,
                    beta,
                )
            },
        );
    }
    let xc_response = integrator
        .build_unrestricted_ov_kernel_matrix(
            &uks.alpha_density,
            &uks.beta_density,
            alpha_occupied_coefficients,
            alpha_virtual_coefficients,
            beta_occupied_coefficients,
            beta_virtual_coefficients,
        )
        .context("failed to integrate the unrestricted hybrid-GGA occupied-virtual XC kernel")?;
    finish_unrestricted_semilocal_response(
        molecule,
        uks,
        &options,
        xc_response,
        ExactReferenceMethod::UnrestrictedHybridGga,
        Some(response_fraction),
    )
}

/// LibXC adapter for unrestricted global and separated GGA hybrids, checking
/// reference/kernel identity and rejecting the unimplemented VV10 Hessian.
#[cfg(feature = "libxc")]
pub fn unrestricted_hybrid_gga_tddft_from_uks(
    molecule: &mut Molecule,
    uks: &UksResult,
    uks_options: &RksOptions,
    functional_specification: &str,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    let functional = LibxcHybridGga::new_for_scf(functional_specification).context(
        "failed to construct the LibXC unrestricted global-hybrid GGA response functional",
    )?;
    ensure!(functional.range_separation()==uks.range_separation,
        "response and SCF use different range-separation parameters");
    ensure!(functional.vv10_parameters()?.is_none(),
        "VV10 nonlocal TDDFT/TDA kernel is not implemented");
    let exact_exchange_fraction = functional.exact_exchange_fraction();
    unrestricted_hybrid_gga_tddft_from_uks_with_functional(
        molecule,
        uks,
        uks_options,
        functional,
        exact_exchange_fraction,
        options,
    )
}

/// Production convenience adapter for the LibXC LDA choices used by UKS.
#[cfg(feature = "libxc")]
pub fn unrestricted_lda_tddft_from_uks(
    molecule: &mut Molecule,
    uks: &UksResult,
    uks_options: &RksOptions,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    let spec = match uks_options.functional {
        LdaFunctionalChoice::Svwn5 => "lda_x+lda_c_vwn",
        LdaFunctionalChoice::SlaterPw92 => "lda_x+lda_c_pw",
        LdaFunctionalChoice::Svwn5Legacy | LdaFunctionalChoice::SlaterPw92Legacy => {
            bail!(
                "exact unrestricted LDA TDDFT requires an analytical LibXC fxc kernel; choose a production LibXC LDA functional"
            )
        }
    };
    let functional = LibxcAssembledLda::parse(spec)
        .context("failed to construct the LibXC unrestricted LDA response functional")?;
    unrestricted_lda_tddft_from_uks_with_functional(molecule, uks, uks_options, functional, options)
}
