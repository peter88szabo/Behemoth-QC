//! Density-fitted CASCI for distinct unrestricted Kohn--Sham orbitals.

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::Array4;

use crate::correlation::dft::UksResult;
use crate::correlation::xtb_correlation_methods::casci::SpinResolvedActiveSpaceIntegrals;
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::integrals::ri_metric::CoulombMetricFactor;
use crate::integrals::ri_three_center::build_ri_coulomb_integrals;
use crate::molecule::Molecule;

use super::ri::{
    factor_dot, select_columns, whitened_mo_pair_factors, RiCasciAuxiliaryRole, RiCasciOptions,
    RiCasciTimings,
};
use super::types::{AbInitioCasciActiveSpace, AbInitioCasciTimings};
use super::uks::{
    reference_determinant, solve_prepared_uks, UksActiveSpaceHamiltonian, UksCasciResult,
};

#[derive(Debug, Clone)]
pub struct UksRiCasciActiveSpaceHamiltonian {
    pub hamiltonian: UksActiveSpaceHamiltonian,
    pub auxiliary_basis: String,
    pub auxiliary_functions: usize,
    pub metric_rank: usize,
    pub auxiliary_role: RiCasciAuxiliaryRole,
    pub timings: RiCasciTimings,
}

#[derive(Debug, Clone)]
pub struct UksRiCasciResult {
    pub result: UksCasciResult,
    pub auxiliary_basis: String,
    pub auxiliary_functions: usize,
    pub metric_rank: usize,
    pub auxiliary_role: RiCasciAuxiliaryRole,
    pub timings: RiCasciTimings,
}

pub fn build_uks_ri_active_space_hamiltonian(
    molecule: &Molecule,
    reference: &UksResult,
    active_space: &AbInitioCasciActiveSpace,
    options: &RiCasciOptions,
) -> Result<UksRiCasciActiveSpaceHamiltonian> {
    ensure!(
        reference.converged,
        "RI-CASCI requires a converged UKS reference"
    );
    options.validate()?;
    let wall_start = Instant::now();
    let resolved = active_space.validate_and_resolve_unrestricted(
        reference.alpha_molecular_orbitals.ncols(),
        reference.alpha_electrons,
        reference.beta_electrons,
        "UKS",
    )?;
    let nao = reference.alpha_molecular_orbitals.nrows();
    ensure!(
        reference.beta_molecular_orbitals.nrows() == nao
            && reference.core_hamiltonian.dim() == (nao, nao),
        "RI UKS-CASCI reference matrices have inconsistent AO dimensions"
    );

    let integral_start = Instant::now();
    let auxiliary_basis = match options.auxiliary_role {
        RiCasciAuxiliaryRole::Correlation => RiAuxiliaryBasis::load_correlation(
            molecule,
            &options.auxiliary_basis,
            reference.basis_representation,
        )?,
        RiCasciAuxiliaryRole::CoulombExchange => RiAuxiliaryBasis::load_coulomb_exchange(
            molecule,
            &options.auxiliary_basis,
            reference.basis_representation,
        )?,
    };
    let auxiliary_functions = auxiliary_basis.number_of_functions();
    let ri_integrals =
        build_ri_coulomb_integrals(molecule, &auxiliary_basis, reference.basis_representation)?;
    ensure!(
        ri_integrals.three_center.number_of_aos() == nao,
        "RI-CASCI auxiliary domain and UKS reference have different AO dimensions"
    );
    let three_center_and_metric_seconds = integral_start.elapsed().as_secs_f64();

    let metric_start = Instant::now();
    let metric = CoulombMetricFactor::factor(&ri_integrals.metric)?;
    let metric_factorization_seconds = metric_start.elapsed().as_secs_f64();
    let metric_rank = metric.rank();

    let transform_start = Instant::now();
    let active = &resolved.active_orbitals;
    let core = &resolved.core_orbitals;
    let alpha_active = whitened_mo_pair_factors(
        &ri_integrals.three_center,
        &reference.alpha_molecular_orbitals,
        active,
        active,
        &metric,
        options.casci.max_memory_mb,
    )?;
    let beta_active = whitened_mo_pair_factors(
        &ri_integrals.three_center,
        &reference.beta_molecular_orbitals,
        active,
        active,
        &metric,
        options.casci.max_memory_mb,
    )?;
    let alpha_active_core = whitened_mo_pair_factors(
        &ri_integrals.three_center,
        &reference.alpha_molecular_orbitals,
        active,
        core,
        &metric,
        options.casci.max_memory_mb,
    )?;
    let beta_active_core = whitened_mo_pair_factors(
        &ri_integrals.three_center,
        &reference.beta_molecular_orbitals,
        active,
        core,
        &metric,
        options.casci.max_memory_mb,
    )?;
    let alpha_core = whitened_mo_pair_factors(
        &ri_integrals.three_center,
        &reference.alpha_molecular_orbitals,
        core,
        core,
        &metric,
        options.casci.max_memory_mb,
    )?;
    let beta_core = whitened_mo_pair_factors(
        &ri_integrals.three_center,
        &reference.beta_molecular_orbitals,
        core,
        core,
        &metric,
        options.casci.max_memory_mb,
    )?;
    let mo_factor_transformation_seconds = transform_start.elapsed().as_secs_f64();

    let contraction_start = Instant::now();
    let nactive = active.len();
    let ncore = core.len();
    let alpha_coefficients = select_columns(&reference.alpha_molecular_orbitals, active);
    let beta_coefficients = select_columns(&reference.beta_molecular_orbitals, active);
    let mut one_alpha = alpha_coefficients
        .t()
        .dot(&reference.core_hamiltonian.dot(&alpha_coefficients));
    let mut one_beta = beta_coefficients
        .t()
        .dot(&reference.core_hamiltonian.dot(&beta_coefficients));
    for p in 0..nactive {
        for q in 0..nactive {
            for i in 0..ncore {
                let aa_pq = p * nactive + q;
                let cc_ii = i * ncore + i;
                one_alpha[(p, q)] += factor_dot(&alpha_active, aa_pq, &alpha_core, cc_ii)
                    + factor_dot(&alpha_active, aa_pq, &beta_core, cc_ii)
                    - factor_dot(
                        &alpha_active_core,
                        p * ncore + i,
                        &alpha_active_core,
                        q * ncore + i,
                    );
                one_beta[(p, q)] += factor_dot(&beta_active, aa_pq, &beta_core, cc_ii)
                    + factor_dot(&beta_active, aa_pq, &alpha_core, cc_ii)
                    - factor_dot(
                        &beta_active_core,
                        p * ncore + i,
                        &beta_active_core,
                        q * ncore + i,
                    );
            }
        }
    }

    let alpha_core_coefficients = select_columns(&reference.alpha_molecular_orbitals, core);
    let beta_core_coefficients = select_columns(&reference.beta_molecular_orbitals, core);
    let alpha_core_one = alpha_core_coefficients
        .t()
        .dot(&reference.core_hamiltonian.dot(&alpha_core_coefficients));
    let beta_core_one = beta_core_coefficients
        .t()
        .dot(&reference.core_hamiltonian.dot(&beta_core_coefficients));
    let mut core_energy = reference.nuclear_repulsion_energy;
    for i in 0..ncore {
        core_energy += alpha_core_one[(i, i)] + beta_core_one[(i, i)];
        for j in 0..ncore {
            let ii = i * ncore + i;
            let jj = j * ncore + j;
            core_energy += 0.5
                * (factor_dot(&alpha_core, ii, &alpha_core, jj)
                    - factor_dot(&alpha_core, i * ncore + j, &alpha_core, j * ncore + i));
            core_energy += 0.5
                * (factor_dot(&beta_core, ii, &beta_core, jj)
                    - factor_dot(&beta_core, i * ncore + j, &beta_core, j * ncore + i));
            core_energy += factor_dot(&alpha_core, ii, &beta_core, jj);
        }
    }

    let mut two_alpha_alpha = Array4::zeros((nactive, nactive, nactive, nactive));
    let mut two_alpha_beta = Array4::zeros((nactive, nactive, nactive, nactive));
    let mut two_beta_beta = Array4::zeros((nactive, nactive, nactive, nactive));
    for p in 0..nactive {
        for q in 0..nactive {
            for r in 0..nactive {
                for s in 0..nactive {
                    let pq = p * nactive + q;
                    let rs = r * nactive + s;
                    two_alpha_alpha[(p, q, r, s)] =
                        factor_dot(&alpha_active, pq, &alpha_active, rs);
                    two_alpha_beta[(p, q, r, s)] = factor_dot(&alpha_active, pq, &beta_active, rs);
                    two_beta_beta[(p, q, r, s)] = factor_dot(&beta_active, pq, &beta_active, rs);
                }
            }
        }
    }
    let alpha_beta_overlap = alpha_coefficients
        .t()
        .dot(&reference.overlap.dot(&beta_coefficients));
    let hamiltonian_contraction_seconds = contraction_start.elapsed().as_secs_f64();
    let timings = RiCasciTimings {
        three_center_and_metric_seconds,
        metric_factorization_seconds,
        mo_factor_transformation_seconds,
        hamiltonian_contraction_seconds,
        wall_time_seconds: wall_start.elapsed().as_secs_f64(),
    };
    let integrals = SpinResolvedActiveSpaceIntegrals {
        n_orbitals: nactive,
        n_alpha: resolved.n_alpha,
        n_beta: resolved.n_beta,
        core_energy,
        one_alpha,
        one_beta,
        two_alpha_alpha,
        two_alpha_beta,
        two_beta_beta,
        alpha_beta_overlap,
    };
    integrals.validate()?;
    let reference_determinant = reference_determinant(
        &resolved,
        reference.alpha_electrons,
        reference.beta_electrons,
    );
    Ok(UksRiCasciActiveSpaceHamiltonian {
        hamiltonian: UksActiveSpaceHamiltonian {
            integrals,
            active_orbitals: resolved.active_orbitals,
            core_orbitals: resolved.core_orbitals,
            reference_determinant,
            timings: AbInitioCasciTimings {
                core_hamiltonian_seconds: hamiltonian_contraction_seconds,
                active_eri_transformation_seconds: three_center_and_metric_seconds
                    + metric_factorization_seconds
                    + mo_factor_transformation_seconds,
                diagonalization_seconds: 0.0,
                wall_time_seconds: timings.wall_time_seconds,
            },
        },
        auxiliary_basis: auxiliary_basis.name().to_string(),
        auxiliary_functions,
        metric_rank,
        auxiliary_role: options.auxiliary_role,
        timings,
    })
}

pub fn unrestricted_kohn_sham_ri_casci(
    molecule: &Molecule,
    reference: &UksResult,
    active_space: &AbInitioCasciActiveSpace,
    options: &RiCasciOptions,
) -> Result<UksRiCasciResult> {
    let wall_start = Instant::now();
    let prepared =
        build_uks_ri_active_space_hamiltonian(molecule, reference, active_space, options)?;
    let UksRiCasciActiveSpaceHamiltonian {
        hamiltonian,
        auxiliary_basis,
        auxiliary_functions,
        metric_rank,
        auxiliary_role,
        mut timings,
    } = prepared;
    let result = solve_prepared_uks(reference, hamiltonian, &options.casci, wall_start)?;
    timings.wall_time_seconds = wall_start.elapsed().as_secs_f64();
    Ok(UksRiCasciResult {
        result,
        auxiliary_basis,
        auxiliary_functions,
        metric_rank,
        auxiliary_role,
        timings,
    })
}
