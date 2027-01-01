//! Density-fitted active-space Hamiltonians for RHF and common-orbital ROHF.
//!
//! The provider applies the Coulomb-metric (V) approximation
//! `(pq|rs) = sum_Q B(pq,Q) B(rs,Q)` to every inactive-core and active-space
//! two-electron term. It is therefore a complete, internally consistent
//! RI-CASCI Hamiltonian rather than an exact CASCI calculation following an
//! RI-JK SCF reference.

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};

use crate::correlation::dft::RksResult;
use crate::correlation::ri_mp2::factors::transform_three_center_block;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::hamiltonian::hartree_fock::{RhfResult, RohfResult};
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::integrals::ri_metric::CoulombMetricFactor;
use crate::integrals::ri_three_center::build_ri_coulomb_integrals;
use crate::molecule::Molecule;

use super::common::{closed_shell_reference_determinant_energy, solve_prepared_active_space};
use super::types::{
    AbInitioActiveSpaceHamiltonian, AbInitioCasciActiveSpace, AbInitioCasciOptions,
    AbInitioCasciResult, AbInitioCasciTimings, ResolvedActiveSpace,
};

/// Intended fitting domain of the RI-CASCI auxiliary basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiCasciAuxiliaryRole {
    /// Correlation-fitting/RIFIT basis, normally the preferred RI-CASCI choice.
    Correlation,
    /// Combined Coulomb/exchange/JKFIT basis, useful with RI-JK references.
    CoulombExchange,
}

/// RI-CASCI integral and determinant-solver controls.
#[derive(Debug, Clone)]
pub struct RiCasciOptions {
    pub auxiliary_basis: String,
    pub auxiliary_role: RiCasciAuxiliaryRole,
    pub casci: AbInitioCasciOptions,
}

impl RiCasciOptions {
    pub fn correlation(auxiliary_basis: impl Into<String>) -> Self {
        Self {
            auxiliary_basis: auxiliary_basis.into(),
            auxiliary_role: RiCasciAuxiliaryRole::Correlation,
            casci: AbInitioCasciOptions::default(),
        }
    }

    pub fn coulomb_exchange(auxiliary_basis: impl Into<String>) -> Self {
        Self {
            auxiliary_basis: auxiliary_basis.into(),
            auxiliary_role: RiCasciAuxiliaryRole::CoulombExchange,
            casci: AbInitioCasciOptions::default(),
        }
    }

    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            !self.auxiliary_basis.trim().is_empty(),
            "RI-CASCI requires a nonempty auxiliary-basis name"
        );
        ensure!(
            self.casci.max_memory_mb > 0,
            "RI-CASCI max_memory_mb must be positive"
        );
        Ok(())
    }
}

impl Default for RiCasciOptions {
    fn default() -> Self {
        Self::correlation("cc-pvdz-rifit")
    }
}

/// Timing decomposition specific to fitted-integral construction.
#[derive(Debug, Clone, Copy, Default)]
pub struct RiCasciTimings {
    pub three_center_and_metric_seconds: f64,
    pub metric_factorization_seconds: f64,
    pub mo_factor_transformation_seconds: f64,
    pub hamiltonian_contraction_seconds: f64,
    pub wall_time_seconds: f64,
}

/// Prepared fitted active-space Hamiltonian and reproducibility metadata.
#[derive(Debug, Clone)]
pub struct RiCasciActiveSpaceHamiltonian {
    pub hamiltonian: AbInitioActiveSpaceHamiltonian,
    pub auxiliary_basis: String,
    pub auxiliary_functions: usize,
    pub metric_rank: usize,
    pub auxiliary_role: RiCasciAuxiliaryRole,
    pub timings: RiCasciTimings,
}

/// Solved RI-CASCI result and auxiliary-domain metadata.
#[derive(Debug, Clone)]
pub struct RiCasciResult {
    pub result: AbInitioCasciResult,
    pub auxiliary_basis: String,
    pub auxiliary_functions: usize,
    pub metric_rank: usize,
    pub auxiliary_role: RiCasciAuxiliaryRole,
    pub timings: RiCasciTimings,
}

/// Fitted CASCI result from RKS orbitals with the distinct DFT energy retained.
#[derive(Debug, Clone)]
pub struct RksRiCasciResult {
    pub result: RiCasciResult,
    pub rks_reference_energy: f64,
    pub rks_molecular_correction_energy: f64,
}

/// Builds a fitted RHF active-space Hamiltonian, including frozen core.
pub fn build_rhf_ri_active_space_hamiltonian(
    molecule: &Molecule,
    reference: &RhfResult,
    active_space: &AbInitioCasciActiveSpace,
    options: &RiCasciOptions,
) -> Result<RiCasciActiveSpaceHamiltonian> {
    ensure!(
        reference.converged,
        "RI-CASCI requires a converged RHF reference"
    );
    let resolved = active_space.validate_and_resolve_rhf(
        reference.molecular_orbitals.ncols(),
        reference.occupied_orbitals,
    )?;
    build_common_ri_active_space_hamiltonian(
        molecule,
        &reference.molecular_orbitals,
        &reference.core_hamiltonian,
        reference.nuclear_repulsion_energy,
        reference.basis_representation,
        resolved,
        options,
    )
}

/// Builds a fitted common-orbital ROHF Hamiltonian, including frozen core.
pub fn build_rohf_ri_active_space_hamiltonian(
    molecule: &Molecule,
    reference: &RohfResult,
    active_space: &AbInitioCasciActiveSpace,
    options: &RiCasciOptions,
) -> Result<RiCasciActiveSpaceHamiltonian> {
    ensure!(
        reference.converged,
        "RI-CASCI requires a converged ROHF reference"
    );
    let resolved = active_space.validate_and_resolve_rohf(
        reference.molecular_orbitals.ncols(),
        reference.alpha_electrons,
        reference.beta_electrons,
    )?;
    build_common_ri_active_space_hamiltonian(
        molecule,
        &reference.molecular_orbitals,
        &reference.core_hamiltonian,
        reference.nuclear_repulsion_energy,
        reference.basis_representation,
        resolved,
        options,
    )
}

/// Builds a fitted active-space Hamiltonian in converged RKS orbitals.
pub fn build_rks_ri_active_space_hamiltonian(
    molecule: &Molecule,
    reference: &RksResult,
    active_space: &AbInitioCasciActiveSpace,
    options: &RiCasciOptions,
) -> Result<RiCasciActiveSpaceHamiltonian> {
    ensure!(
        reference.converged,
        "RI-CASCI requires a converged RKS reference"
    );
    let resolved = active_space.validate_and_resolve_rhf(
        reference.molecular_orbitals.ncols(),
        reference.occupied_orbitals,
    )?;
    build_common_ri_active_space_hamiltonian(
        molecule,
        &reference.molecular_orbitals,
        &reference.core_hamiltonian,
        reference.nuclear_repulsion_energy,
        reference.basis_representation,
        resolved,
        options,
    )
}

/// Runs density-fitted CASCI from an RHF reference.
pub fn restricted_hartree_fock_ri_casci(
    molecule: &Molecule,
    reference: &RhfResult,
    active_space: &AbInitioCasciActiveSpace,
    options: &RiCasciOptions,
) -> Result<RiCasciResult> {
    let wall_start = Instant::now();
    let prepared =
        build_rhf_ri_active_space_hamiltonian(molecule, reference, active_space, options)?;
    solve_ri(reference.total_energy, prepared, options, wall_start)
}

/// Runs density-fitted CASCI from a common-orbital ROHF reference.
pub fn restricted_open_shell_hartree_fock_ri_casci(
    molecule: &Molecule,
    reference: &RohfResult,
    active_space: &AbInitioCasciActiveSpace,
    options: &RiCasciOptions,
) -> Result<RiCasciResult> {
    let wall_start = Instant::now();
    let prepared =
        build_rohf_ri_active_space_hamiltonian(molecule, reference, active_space, options)?;
    solve_ri(reference.total_energy, prepared, options, wall_start)
}

/// Runs density-fitted CASCI in converged RKS orbitals.
pub fn restricted_kohn_sham_ri_casci(
    molecule: &Molecule,
    reference: &RksResult,
    active_space: &AbInitioCasciActiveSpace,
    options: &RiCasciOptions,
) -> Result<RksRiCasciResult> {
    let wall_start = Instant::now();
    let prepared =
        build_rks_ri_active_space_hamiltonian(molecule, reference, active_space, options)?;
    let determinant_energy = closed_shell_reference_determinant_energy(
        &prepared.hamiltonian,
        reference.occupied_orbitals,
    )?;
    let result = solve_ri(determinant_energy, prepared, options, wall_start)?;
    Ok(RksRiCasciResult {
        result,
        rks_reference_energy: reference.total_energy,
        rks_molecular_correction_energy: reference.molecular_corrections.energy,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_common_ri_active_space_hamiltonian(
    molecule: &Molecule,
    molecular_orbitals: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    nuclear_repulsion_energy: f64,
    representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
    resolved: ResolvedActiveSpace,
    options: &RiCasciOptions,
) -> Result<RiCasciActiveSpaceHamiltonian> {
    options.validate()?;
    let wall_start = Instant::now();
    let nao = molecular_orbitals.nrows();
    ensure!(
        nao > 0 && core_hamiltonian.dim() == (nao, nao),
        "RI-CASCI reference matrices have inconsistent AO dimensions"
    );

    let integral_start = Instant::now();
    let auxiliary_basis = match options.auxiliary_role {
        RiCasciAuxiliaryRole::Correlation => {
            RiAuxiliaryBasis::load_correlation(molecule, &options.auxiliary_basis, representation)?
        }
        RiCasciAuxiliaryRole::CoulombExchange => RiAuxiliaryBasis::load_coulomb_exchange(
            molecule,
            &options.auxiliary_basis,
            representation,
        )?,
    };
    let auxiliary_functions = auxiliary_basis.number_of_functions();
    let integrals = build_ri_coulomb_integrals(molecule, &auxiliary_basis, representation)?;
    ensure!(
        integrals.three_center.number_of_aos() == nao,
        "RI-CASCI auxiliary domain and reference have different AO dimensions"
    );
    let three_center_and_metric_seconds = integral_start.elapsed().as_secs_f64();

    let metric_start = Instant::now();
    let metric = CoulombMetricFactor::factor(&integrals.metric)?;
    let metric_factorization_seconds = metric_start.elapsed().as_secs_f64();
    let metric_rank = metric.rank();

    let transform_start = Instant::now();
    let active_active = whitened_mo_pair_factors(
        &integrals.three_center,
        molecular_orbitals,
        &resolved.active_orbitals,
        &resolved.active_orbitals,
        &metric,
        options.casci.max_memory_mb,
    )?;
    let active_core = whitened_mo_pair_factors(
        &integrals.three_center,
        molecular_orbitals,
        &resolved.active_orbitals,
        &resolved.core_orbitals,
        &metric,
        options.casci.max_memory_mb,
    )?;
    let core_core = whitened_mo_pair_factors(
        &integrals.three_center,
        molecular_orbitals,
        &resolved.core_orbitals,
        &resolved.core_orbitals,
        &metric,
        options.casci.max_memory_mb,
    )?;
    let mo_factor_transformation_seconds = transform_start.elapsed().as_secs_f64();

    let contraction_start = Instant::now();
    let nactive = resolved.active_orbitals.len();
    let ncore = resolved.core_orbitals.len();
    let active_coefficients = select_columns(molecular_orbitals, &resolved.active_orbitals);
    let mut one_body = active_coefficients
        .t()
        .dot(&core_hamiltonian.dot(&active_coefficients));
    for p in 0..nactive {
        for q in 0..nactive {
            for i in 0..ncore {
                one_body[(p, q)] += 2.0
                    * factor_dot(&active_active, p * nactive + q, &core_core, i * ncore + i)
                    - factor_dot(&active_core, p * ncore + i, &active_core, q * ncore + i);
            }
        }
    }

    let core_coefficients = select_columns(molecular_orbitals, &resolved.core_orbitals);
    let core_one_body = core_coefficients
        .t()
        .dot(&core_hamiltonian.dot(&core_coefficients));
    let mut core_energy = nuclear_repulsion_energy;
    for i in 0..ncore {
        core_energy += 2.0 * core_one_body[(i, i)];
        for j in 0..ncore {
            core_energy += 2.0 * factor_dot(&core_core, i * ncore + i, &core_core, j * ncore + j)
                - factor_dot(&core_core, i * ncore + j, &core_core, j * ncore + i);
        }
    }

    let mut two_body = Array4::<f64>::zeros((nactive, nactive, nactive, nactive));
    for p in 0..nactive {
        for q in 0..nactive {
            for r in 0..nactive {
                for s in 0..nactive {
                    two_body[(p, q, r, s)] = factor_dot(
                        &active_active,
                        p * nactive + q,
                        &active_active,
                        r * nactive + s,
                    );
                }
            }
        }
    }
    let hamiltonian_contraction_seconds = contraction_start.elapsed().as_secs_f64();
    let timings = RiCasciTimings {
        three_center_and_metric_seconds,
        metric_factorization_seconds,
        mo_factor_transformation_seconds,
        hamiltonian_contraction_seconds,
        wall_time_seconds: wall_start.elapsed().as_secs_f64(),
    };
    let integrals = ActiveSpaceIntegrals::new(
        nactive,
        resolved.n_alpha,
        resolved.n_beta,
        core_energy,
        one_body,
        two_body,
    )?;
    let hamiltonian = AbInitioActiveSpaceHamiltonian {
        integrals,
        active_orbitals: resolved.active_orbitals,
        core_orbitals: resolved.core_orbitals,
        timings: AbInitioCasciTimings {
            core_hamiltonian_seconds: hamiltonian_contraction_seconds,
            active_eri_transformation_seconds: three_center_and_metric_seconds
                + metric_factorization_seconds
                + mo_factor_transformation_seconds,
            diagonalization_seconds: 0.0,
            wall_time_seconds: timings.wall_time_seconds,
        },
    };
    Ok(RiCasciActiveSpaceHamiltonian {
        hamiltonian,
        auxiliary_basis: auxiliary_basis.name().to_string(),
        auxiliary_functions,
        metric_rank,
        auxiliary_role: options.auxiliary_role,
        timings,
    })
}

pub(super) fn whitened_mo_pair_factors(
    integrals: &crate::integrals::ri_three_center::PackedThreeCenterIntegrals,
    molecular_orbitals: &Array2<f64>,
    left: &[usize],
    right: &[usize],
    metric: &CoulombMetricFactor,
    max_memory_mb: usize,
) -> Result<Array2<f64>> {
    if left.is_empty() || right.is_empty() {
        return Ok(Array2::zeros((left.len() * right.len(), metric.rank())));
    }
    let raw =
        transform_three_center_block(integrals, molecular_orbitals, left, right, max_memory_mb)?;
    metric.whiten_rows(&raw)
}

fn solve_ri(
    reference_energy: f64,
    prepared: RiCasciActiveSpaceHamiltonian,
    options: &RiCasciOptions,
    wall_start: Instant,
) -> Result<RiCasciResult> {
    let RiCasciActiveSpaceHamiltonian {
        hamiltonian,
        auxiliary_basis,
        auxiliary_functions,
        metric_rank,
        auxiliary_role,
        mut timings,
    } = prepared;
    let result =
        solve_prepared_active_space(reference_energy, hamiltonian, &options.casci, wall_start)?;
    timings.wall_time_seconds = wall_start.elapsed().as_secs_f64();
    Ok(RiCasciResult {
        result,
        auxiliary_basis,
        auxiliary_functions,
        metric_rank,
        auxiliary_role,
        timings,
    })
}

pub(super) fn factor_dot(
    left: &Array2<f64>,
    left_row: usize,
    right: &Array2<f64>,
    right_row: usize,
) -> f64 {
    left.row(left_row).dot(&right.row(right_row))
}

pub(super) fn select_columns(coefficients: &Array2<f64>, orbitals: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((coefficients.nrows(), orbitals.len()), |(ao, local)| {
        coefficients[(ao, orbitals[local])]
    })
}
