//! CASCI from unrestricted Kohn--Sham orbitals.
//!
//! UKS supplies separate alpha and beta spatial orbitals. The CI Hamiltonian
//! is rebuilt from the physical one- and two-electron operators; Vxc and Exc
//! are not included.

use std::time::Instant;

use anyhow::{ensure, Context, Result};
use ndarray::Array2;

use crate::correlation::dft::UksResult;
use crate::correlation::xtb_correlation_methods::casci::{
    solve_spin_resolved_casci, spin_squared_expectation_with_alpha_beta_overlap, Determinant,
    SpinLabel, SpinResolvedActiveSpaceIntegrals, SpinResolvedCasciHamiltonian,
};
use crate::hamiltonian::hartree_fock::build_open_shell_focks_with_exact_exchange_fraction;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::molecule_integrals::PackedAoEri;

use super::output::print_casci_result;
use super::types::{
    AbInitioCasciActiveSpace, AbInitioCasciOptions, AbInitioCasciResult, AbInitioCasciTimings,
    ResolvedActiveSpace,
};

#[derive(Debug, Clone)]
pub struct UksActiveSpaceHamiltonian {
    pub integrals: SpinResolvedActiveSpaceIntegrals,
    pub active_orbitals: Vec<usize>,
    pub core_orbitals: Vec<usize>,
    pub reference_determinant: Determinant,
    pub timings: AbInitioCasciTimings,
}

#[derive(Debug, Clone)]
pub struct UksCasciResult {
    /// The reference energy inside this object is the physical-Hamiltonian
    /// expectation value of the UKS determinant, not the DFT total energy.
    pub result: AbInitioCasciResult,
    pub uks_reference_energy: f64,
    pub uks_molecular_correction_energy: f64,
    /// True when <S^2> includes the frozen occupied and external orbital
    /// complements, rather than only the active determinant space.
    pub spin_diagnostic_full_space: bool,
}

pub fn build_uks_active_space_hamiltonian(
    reference: &UksResult,
    ao_eris: &PackedAoEri,
    active_space: &AbInitioCasciActiveSpace,
    max_memory_mb: usize,
) -> Result<UksActiveSpaceHamiltonian> {
    validate_reference(reference, ao_eris)?;
    ensure!(max_memory_mb > 0, "CASCI max_memory_mb must be positive");
    let wall_start = Instant::now();
    let resolved = active_space.validate_and_resolve_unrestricted(
        reference.alpha_molecular_orbitals.ncols(),
        reference.alpha_electrons,
        reference.beta_electrons,
        "UKS",
    )?;

    let core_start = Instant::now();
    let alpha_core_density =
        one_spin_density(&reference.alpha_molecular_orbitals, &resolved.core_orbitals);
    let beta_core_density =
        one_spin_density(&reference.beta_molecular_orbitals, &resolved.core_orbitals);
    let (alpha_core_fock, beta_core_fock) = build_open_shell_focks_with_exact_exchange_fraction(
        &reference.core_hamiltonian,
        &alpha_core_density,
        &beta_core_density,
        ao_eris,
        1.0,
    )
    .context("failed to build the frozen-core UKS-CASCI operators")?;
    let core_energy = reference.nuclear_repulsion_energy
        + 0.5
            * alpha_core_density
                .iter()
                .zip(reference.core_hamiltonian.iter())
                .zip(alpha_core_fock.iter())
                .map(|((&d, &h), &f)| d * (h + f))
                .sum::<f64>()
        + 0.5
            * beta_core_density
                .iter()
                .zip(reference.core_hamiltonian.iter())
                .zip(beta_core_fock.iter())
                .map(|((&d, &h), &f)| d * (h + f))
                .sum::<f64>();

    let alpha_active = select_columns(
        &reference.alpha_molecular_orbitals,
        &resolved.active_orbitals,
    );
    let beta_active = select_columns(
        &reference.beta_molecular_orbitals,
        &resolved.active_orbitals,
    );
    let one_alpha = alpha_active.t().dot(&alpha_core_fock.dot(&alpha_active));
    let one_beta = beta_active.t().dot(&beta_core_fock.dot(&beta_active));
    let alpha_beta_overlap = alpha_active.t().dot(&reference.overlap.dot(&beta_active));
    let core_hamiltonian_seconds = core_start.elapsed().as_secs_f64();

    let eri_start = Instant::now();
    let n = resolved.active_orbitals.len();
    let mut combined = Array2::zeros((alpha_active.nrows(), 2 * n));
    for p in 0..n {
        combined.column_mut(p).assign(&alpha_active.column(p));
        combined.column_mut(n + p).assign(&beta_active.column(p));
    }
    let alpha = 0..n;
    let beta = n..2 * n;
    let two_alpha_alpha = transform_ao_eri_block_with_memory(
        ao_eris,
        &combined,
        alpha.clone(),
        alpha.clone(),
        alpha.clone(),
        alpha.clone(),
        max_memory_mb,
    )
    .context("failed to transform alpha-alpha UKS-CASCI ERIs")?;
    let two_alpha_beta = transform_ao_eri_block_with_memory(
        ao_eris,
        &combined,
        alpha.clone(),
        alpha,
        beta.clone(),
        beta.clone(),
        max_memory_mb,
    )
    .context("failed to transform alpha-beta UKS-CASCI ERIs")?;
    let two_beta_beta = transform_ao_eri_block_with_memory(
        ao_eris,
        &combined,
        beta.clone(),
        beta.clone(),
        beta.clone(),
        beta,
        max_memory_mb,
    )
    .context("failed to transform beta-beta UKS-CASCI ERIs")?;
    let active_eri_transformation_seconds = eri_start.elapsed().as_secs_f64();

    let reference_determinant = reference_determinant(
        &resolved,
        reference.alpha_electrons,
        reference.beta_electrons,
    );
    let integrals = SpinResolvedActiveSpaceIntegrals {
        n_orbitals: n,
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
    Ok(UksActiveSpaceHamiltonian {
        integrals,
        active_orbitals: resolved.active_orbitals,
        core_orbitals: resolved.core_orbitals,
        reference_determinant,
        timings: AbInitioCasciTimings {
            core_hamiltonian_seconds,
            active_eri_transformation_seconds,
            diagonalization_seconds: 0.0,
            wall_time_seconds: wall_start.elapsed().as_secs_f64(),
        },
    })
}

pub fn unrestricted_kohn_sham_casci(
    reference: &UksResult,
    ao_eris: &PackedAoEri,
    active_space: &AbInitioCasciActiveSpace,
    options: &AbInitioCasciOptions,
) -> Result<UksCasciResult> {
    let wall_start = Instant::now();
    let prepared = build_uks_active_space_hamiltonian(
        reference,
        ao_eris,
        active_space,
        options.max_memory_mb,
    )?;
    solve_prepared_uks(reference, prepared, options, wall_start)
}

pub(super) fn solve_prepared_uks(
    reference: &UksResult,
    prepared: UksActiveSpaceHamiltonian,
    options: &AbInitioCasciOptions,
    wall_start: Instant,
) -> Result<UksCasciResult> {
    let reference_energy = SpinResolvedCasciHamiltonian::new(prepared.integrals.clone())?
        .diagonal_for_determinant(prepared.reference_determinant)?;
    let diagonalization_start = Instant::now();
    let mut casci = solve_spin_resolved_casci(prepared.integrals.clone(), options.solver.clone())?;
    let spin_diagnostic_full_space =
        update_full_space_spin_diagnostics(reference, &prepared, &mut casci)?;
    let diagonalization_seconds = diagonalization_start.elapsed().as_secs_f64();
    let ground_energy = casci
        .states
        .first()
        .context("CASCI solver returned no states")?
        .energy;
    let result = AbInitioCasciResult {
        casci,
        reference_energy,
        correlation_energy: ground_energy - reference_energy,
        active_orbitals: prepared.active_orbitals,
        core_orbitals: prepared.core_orbitals,
        core_energy: prepared.integrals.core_energy,
        solver_mode: options.solver.solver,
        timings: AbInitioCasciTimings {
            diagonalization_seconds,
            wall_time_seconds: wall_start.elapsed().as_secs_f64(),
            ..prepared.timings
        },
    };
    if options.print {
        print_casci_result(&result);
    }
    Ok(UksCasciResult {
        result,
        uks_reference_energy: reference.total_energy,
        uks_molecular_correction_energy: reference.molecular_corrections.energy,
        spin_diagnostic_full_space,
    })
}

fn update_full_space_spin_diagnostics(
    reference: &UksResult,
    prepared: &UksActiveSpaceHamiltonian,
    casci: &mut crate::correlation::xtb_correlation_methods::casci::CasciResult,
) -> Result<bool> {
    let nmo = reference.alpha_molecular_orbitals.ncols();
    if nmo > 64 {
        return Ok(false);
    }
    let full_overlap = reference
        .alpha_molecular_orbitals
        .t()
        .dot(&reference.overlap.dot(&reference.beta_molecular_orbitals));
    let mut fixed_bits = 0_u64;
    for &orbital in &prepared.core_orbitals {
        fixed_bits |= 1_u64 << orbital;
    }
    let full_determinants = casci
        .determinants
        .iter()
        .map(|det| {
            let mut alpha_bits = fixed_bits;
            let mut beta_bits = fixed_bits;
            for (local, &global) in prepared.active_orbitals.iter().enumerate() {
                if det.alpha_bits & (1_u64 << local) != 0 {
                    alpha_bits |= 1_u64 << global;
                }
                if det.beta_bits & (1_u64 << local) != 0 {
                    beta_bits |= 1_u64 << global;
                }
            }
            Determinant::new(alpha_bits, beta_bits)
        })
        .collect::<Vec<_>>();
    for state in &mut casci.states {
        state.spin_squared = spin_squared_expectation_with_alpha_beta_overlap(
            &full_determinants,
            nmo,
            reference.alpha_electrons,
            reference.beta_electrons,
            &full_overlap,
            &state.ci_vector,
        )?;
        state.spin_label = SpinLabel::from_spin_squared(state.spin_squared);
    }
    Ok(true)
}

pub(super) fn reference_determinant(
    resolved: &ResolvedActiveSpace,
    alpha_electrons: usize,
    beta_electrons: usize,
) -> Determinant {
    let mut alpha_bits = 0_u64;
    let mut beta_bits = 0_u64;
    for (local, &global) in resolved.active_orbitals.iter().enumerate() {
        if global < alpha_electrons {
            alpha_bits |= 1_u64 << local;
        }
        if global < beta_electrons {
            beta_bits |= 1_u64 << local;
        }
    }
    Determinant::new(alpha_bits, beta_bits)
}

fn one_spin_density(coefficients: &Array2<f64>, orbitals: &[usize]) -> Array2<f64> {
    let mut density = Array2::zeros((coefficients.nrows(), coefficients.nrows()));
    for &orbital in orbitals {
        for mu in 0..coefficients.nrows() {
            for nu in 0..coefficients.nrows() {
                density[(mu, nu)] += coefficients[(mu, orbital)] * coefficients[(nu, orbital)];
            }
        }
    }
    density
}

fn select_columns(coefficients: &Array2<f64>, orbitals: &[usize]) -> Array2<f64> {
    let mut selected = Array2::zeros((coefficients.nrows(), orbitals.len()));
    for (target, &source) in orbitals.iter().enumerate() {
        selected
            .column_mut(target)
            .assign(&coefficients.column(source));
    }
    selected
}

fn validate_reference(reference: &UksResult, ao_eris: &PackedAoEri) -> Result<()> {
    ensure!(
        reference.converged,
        "CASCI requires a converged UKS reference"
    );
    let (nao, nmo) = reference.alpha_molecular_orbitals.dim();
    ensure!(
        nao > 0 && nmo > 0,
        "UKS alpha MO coefficient matrix is empty"
    );
    ensure!(
        reference.beta_molecular_orbitals.dim() == (nao, nmo),
        "UKS alpha and beta MO dimensions differ"
    );
    ensure!(
        reference.alpha_electrons <= nmo && reference.beta_electrons <= reference.alpha_electrons,
        "UKS occupations do not fit the MO dimension"
    );
    ensure!(
        reference.core_hamiltonian.dim() == (nao, nao) && reference.overlap.dim() == (nao, nao),
        "UKS AO matrices and MO coefficients do not match"
    );
    ensure!(
        ao_eris.number_of_aos() == nao,
        "packed AO ERIs and UKS MO coefficients do not match"
    );
    Ok(())
}
