use anyhow::{ensure, Context, Result};
use ndarray::{s, Array2, Array4};

use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfResult};
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ao_dipole_matrices;

use super::integral_source::PreparedIntegrals;
use super::operator::{ExactTdaDavidsonOperator, RestrictedAoTdaOperator};
use super::coupled_operator::{CoupledOperator, RestrictedAoCoupledOperator};
use super::solver::{
    restricted_configuration_dipoles, solve_exact_response, solve_matrix_free_coupled, solve_matrix_free_tda,
};
use super::types::{
    ExactConfiguration, ExactReferenceMethod, ExactResponseMatrices, ExactResponseMode,
    ExactResponseOptions, ExactResponseResult, ExactResponseSolver, ExactSpinChannel,
};

/// Builds exact spin-adapted closed-shell response matrices from MO integrals.
///
/// Both tensors use chemists' notation and local occupied/virtual indices:
/// `ovov[i,a,j,b] = (ia|jb)` and `oovv[i,j,a,b] = (ij|ab)`. Configurations
/// are ordered with occupied `i` outermost and virtual `a` innermost. Keeping
/// these conventions explicit is the principal validation purpose of this
/// dense reference implementation.
pub fn build_exact_rhf_response_matrices(
    orbital_energies: &[f64],
    occupied_orbitals: usize,
    ovov: &Array4<f64>,
    oovv: &Array4<f64>,
    spin_channel: ExactSpinChannel,
) -> Result<ExactResponseMatrices> {
    ensure!(
        spin_channel != ExactSpinChannel::Unrestricted,
        "the RHF response builder requires a singlet or triplet spin-adapted channel"
    );
    let number_of_mos = orbital_energies.len();
    ensure!(
        occupied_orbitals > 0,
        "exact RHF response requires occupied orbitals"
    );
    ensure!(
        occupied_orbitals < number_of_mos,
        "exact RHF response requires at least one virtual orbital"
    );
    ensure!(
        orbital_energies.iter().all(|value| value.is_finite()),
        "exact RHF response received a non-finite orbital energy"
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
        "exact RHF (ov|ov) integral block has inconsistent dimensions"
    );
    ensure!(
        oovv.dim()
            == (
                occupied_orbitals,
                occupied_orbitals,
                virtual_orbitals,
                virtual_orbitals,
            ),
        "exact RHF (oo|vv) integral block has inconsistent dimensions"
    );
    ensure!(
        ovov.iter()
            .chain(oovv.iter())
            .all(|value| value.is_finite()),
        "exact RHF response received a non-finite transformed ERI"
    );

    let dimension = occupied_orbitals
        .checked_mul(virtual_orbitals)
        .context("exact RHF response dimension overflow")?;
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
                    let direct = ovov[(i, a_local, j, b_local)]; // (ia|jb)
                    let a_exchange = oovv[(i, j, a_local, b_local)]; // (ij|ab)
                    let b_exchange = ovov[(i, b_local, j, a_local)]; // (ib|ja)=(ib|aj)
                    let gap = if i == j && a_local == b_local {
                        configurations[ia].energy_gap
                    } else {
                        0.0
                    };
                    match spin_channel {
                        ExactSpinChannel::Singlet => {
                            a[(ia, jb)] = gap + 2.0 * direct - a_exchange;
                            b[(ia, jb)] = 2.0 * direct - b_exchange;
                        }
                        ExactSpinChannel::Triplet => {
                            a[(ia, jb)] = gap - a_exchange;
                            b[(ia, jb)] = -b_exchange;
                        }
                        ExactSpinChannel::Unrestricted => unreachable!(),
                    }
                }
            }
        }
    }
    Ok(ExactResponseMatrices {
        reference_method: ExactReferenceMethod::Rhf,
        configurations,
        a,
        b,
    })
}

/// Runs exact dense CIS/TDA or TDHF from a converged closed-shell RHF result.
///
/// The existing packed AO ERIs are transformed only into the `(ov|ov)` and
/// `(oo|vv)` blocks required by the spin-adapted equations. No dense AO
/// four-index tensor is materialized.
pub fn tdhf_from_rhf(
    molecule: &mut Molecule,
    rhf: &RhfResult,
    options: ExactResponseOptions,
) -> Result<ExactResponseResult> {
    ensure!(
        rhf.converged,
        "exact RHF response requires a converged RHF reference"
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
        rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )
    .context("failed to prepare RHF response two-electron integrals")?;
    let (number_of_aos, number_of_mos) = rhf.molecular_orbitals.dim();
    ensure!(
        number_of_aos == integrals.number_of_aos(),
        "RHF orbitals and response integrals do not match"
    );
    ensure!(
        rhf.orbital_energies.len() == number_of_mos,
        "RHF orbital energies and coefficients do not match"
    );
    let occupied = rhf.occupied_orbitals;
    ensure!(
        occupied > 0 && occupied < number_of_mos,
        "RHF reference has no occupied-virtual response space"
    );

    let mo_dipoles = occupied_virtual_dipoles(
        molecule,
        rhf.basis_representation,
        &rhf.molecular_orbitals,
        occupied,
    )?;
    if options.response_mode == ExactResponseMode::Tda
        && options.solver.matrix_free_for(occupied * (number_of_mos - occupied))
    {
        let operator = RestrictedAoTdaOperator::new(
            ExactReferenceMethod::Rhf,
            &rhf.orbital_energies,
            occupied,
            &rhf.molecular_orbitals,
            &integrals,
            options.spin_channel,
            1.0,
            |directions: &[Array2<f64>]| {
                Ok(vec![Array2::zeros((number_of_aos, number_of_aos)); directions.len()])
            },
        )?;
        let configuration_dipoles =
            restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
        return solve_matrix_free_tda(&operator, &options, Some(&configuration_dipoles));
    }
    if options.response_mode == ExactResponseMode::Coupled
        && options.solver.matrix_free_for(occupied * (number_of_mos - occupied))
    {
        let operator = RestrictedAoCoupledOperator::new(
            ExactReferenceMethod::Rhf,
            &rhf.orbital_energies,
            occupied,
            &rhf.molecular_orbitals,
            &integrals,
            options.spin_channel,
            1.0,
            |directions: &[Array2<f64>]| {
                Ok(vec![Array2::zeros((number_of_aos, number_of_aos)); directions.len()])
            },
        )?;
        let configuration_dipoles =
            restricted_configuration_dipoles(operator.configurations(), &options, &mo_dipoles)?;
        return solve_matrix_free_coupled(&operator, &options, Some(&configuration_dipoles));
    }

    let ovov = integrals
        .block(
            &rhf.molecular_orbitals,
            0..occupied,
            occupied..number_of_mos,
            0..occupied,
            occupied..number_of_mos,
            options.max_memory_mb,
        )
        .context("failed to transform RHF (ov|ov) response integrals")?;
    let oovv = integrals
        .block(
            &rhf.molecular_orbitals,
            0..occupied,
            0..occupied,
            occupied..number_of_mos,
            occupied..number_of_mos,
            options.max_memory_mb,
        )
        .context("failed to transform RHF (oo|vv) response integrals")?;
    let matrices = build_exact_rhf_response_matrices(
        &rhf.orbital_energies,
        occupied,
        &ovov,
        &oovv,
        options.spin_channel,
    )?;

    solve_exact_response(matrices, &options, Some(&mo_dipoles))
}

pub(super) fn occupied_virtual_dipoles(
    molecule: &mut Molecule,
    basis_representation: RhfBasisRepresentation,
    coefficients: &Array2<f64>,
    occupied: usize,
) -> Result<[Array2<f64>; 3]> {
    let number_of_mos = coefficients.ncols();
    ensure!(
        occupied > 0 && occupied < number_of_mos,
        "exact response dipoles require occupied and virtual orbitals"
    );
    let ao_dipoles = ao_dipole_matrices(molecule, basis_representation)
        .context("failed to build exact AO dipole integrals for molecular response")?;
    let occupied_coefficients = coefficients.slice(s![.., 0..occupied]);
    let virtual_coefficients = coefficients.slice(s![.., occupied..number_of_mos]);
    Ok(ao_dipoles.map(|ao| {
        occupied_coefficients
            .t()
            .dot(&ao.dot(&virtual_coefficients))
    }))
}
