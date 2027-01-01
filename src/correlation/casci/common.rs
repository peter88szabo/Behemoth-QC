//! Shared construction and solution machinery for common-orbital references.

use std::time::Instant;

use anyhow::{ensure, Context, Result};
use ndarray::Array2;

use crate::correlation::xtb_correlation_methods::casci::{solve_casci, ActiveSpaceIntegrals};
use crate::hamiltonian::hartree_fock::build_fock_matrix_with_exact_exchange_fraction;
use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::molecule_integrals::PackedAoEri;

use super::output::print_casci_result;
use super::types::{
    AbInitioActiveSpaceHamiltonian, AbInitioCasciOptions, AbInitioCasciResult,
    AbInitioCasciTimings, ResolvedActiveSpace,
};

pub(crate) fn build_common_orbital_active_space_hamiltonian(
    molecular_orbitals: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    nuclear_repulsion_energy: f64,
    ao_eris: &PackedAoEri,
    resolved: ResolvedActiveSpace,
    max_memory_mb: usize,
) -> Result<AbInitioActiveSpaceHamiltonian> {
    let wall_start = Instant::now();
    ensure!(max_memory_mb > 0, "CASCI max_memory_mb must be positive");

    let core_start = Instant::now();
    let core_density =
        closed_shell_density_for_orbitals(molecular_orbitals, &resolved.core_orbitals);
    let core_fock = build_fock_matrix_with_exact_exchange_fraction(
        core_hamiltonian,
        &core_density,
        ao_eris,
        1.0,
    )
    .context("failed to build the frozen-core potential for CASCI")?;
    let core_energy = nuclear_repulsion_energy
        + core_density
            .iter()
            .zip(core_hamiltonian.iter())
            .zip(core_fock.iter())
            .map(|((&density, &h), &f)| 0.5 * density * (h + f))
            .sum::<f64>();

    let active_coefficients = select_columns(molecular_orbitals, &resolved.active_orbitals);
    let fock_active = core_fock.dot(&active_coefficients);
    let one_body = active_coefficients.t().dot(&fock_active);
    let core_hamiltonian_seconds = core_start.elapsed().as_secs_f64();

    let eri_start = Instant::now();
    let number_of_active_orbitals = resolved.active_orbitals.len();
    let active_range = 0..number_of_active_orbitals;
    let two_body = transform_ao_eri_block_with_memory(
        ao_eris,
        &active_coefficients,
        active_range.clone(),
        active_range.clone(),
        active_range.clone(),
        active_range,
        max_memory_mb,
    )
    .context("failed to transform the active-space electron-repulsion integrals")?;
    let active_eri_transformation_seconds = eri_start.elapsed().as_secs_f64();

    let integrals = ActiveSpaceIntegrals::new(
        number_of_active_orbitals,
        resolved.n_alpha,
        resolved.n_beta,
        core_energy,
        one_body,
        two_body,
    )?;
    Ok(AbInitioActiveSpaceHamiltonian {
        integrals,
        active_orbitals: resolved.active_orbitals,
        core_orbitals: resolved.core_orbitals,
        timings: AbInitioCasciTimings {
            core_hamiltonian_seconds,
            active_eri_transformation_seconds,
            diagonalization_seconds: 0.0,
            wall_time_seconds: wall_start.elapsed().as_secs_f64(),
        },
    })
}

pub(super) fn solve_prepared_active_space(
    reference_energy: f64,
    prepared: AbInitioActiveSpaceHamiltonian,
    options: &AbInitioCasciOptions,
    wall_start: Instant,
) -> Result<AbInitioCasciResult> {
    let core_energy = prepared.integrals.core_energy;
    let diagonalization_start = Instant::now();
    // The shared xTB-CASCI solver intentionally preserves Davidson iteration
    // output, convergence behavior, spin diagnostics, and determinant order.
    let casci = solve_casci(prepared.integrals, options.solver.clone())?;
    let diagonalization_seconds = diagonalization_start.elapsed().as_secs_f64();
    let ground_energy = casci
        .states
        .first()
        .context("CASCI solver returned no electronic states")?
        .energy;
    let result = AbInitioCasciResult {
        casci,
        reference_energy,
        correlation_energy: ground_energy - reference_energy,
        active_orbitals: prepared.active_orbitals,
        core_orbitals: prepared.core_orbitals,
        core_energy,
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
    Ok(result)
}

/// Evaluates the closed-shell reference determinant with the same active-space
/// Hamiltonian that will be diagonalized. This is especially important for an
/// RKS orbital reference: the DFT energy and `<Phi_KS|H_electronic|Phi_KS>` are
/// different quantities, so only the latter is a meaningful zero for the CI
/// lowering reported by CASCI.
pub(super) fn closed_shell_reference_determinant_energy(
    prepared: &AbInitioActiveSpaceHamiltonian,
    occupied_orbitals: usize,
) -> Result<f64> {
    let occupied = prepared
        .active_orbitals
        .iter()
        .enumerate()
        .filter_map(|(local, &global)| (global < occupied_orbitals).then_some(local))
        .collect::<Vec<_>>();
    let integrals = &prepared.integrals;
    ensure!(
        2 * occupied.len() == integrals.n_alpha + integrals.n_beta,
        "closed-shell reference occupation does not match the active-electron count"
    );

    let mut energy = integrals.core_energy;
    for &i in &occupied {
        energy += 2.0 * integrals.one_body[(i, i)];
        for &j in &occupied {
            energy += 2.0 * integrals.two_body[(i, i, j, j)] - integrals.two_body[(i, j, j, i)];
        }
    }
    ensure!(
        energy.is_finite(),
        "closed-shell reference determinant energy is not finite"
    );
    Ok(energy)
}

fn closed_shell_density_for_orbitals(
    coefficients: &Array2<f64>,
    occupied_orbitals: &[usize],
) -> Array2<f64> {
    let number_of_aos = coefficients.nrows();
    let mut density = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    for &orbital in occupied_orbitals {
        for mu in 0..number_of_aos {
            let c_mu = coefficients[(mu, orbital)];
            for nu in 0..=mu {
                let value = density[(mu, nu)] + 2.0 * c_mu * coefficients[(nu, orbital)];
                density[(mu, nu)] = value;
                density[(nu, mu)] = value;
            }
        }
    }
    density
}

fn select_columns(coefficients: &Array2<f64>, orbitals: &[usize]) -> Array2<f64> {
    let mut selected = Array2::<f64>::zeros((coefficients.nrows(), orbitals.len()));
    for (selected_column, &source_column) in orbitals.iter().enumerate() {
        selected
            .column_mut(selected_column)
            .assign(&coefficients.column(source_column));
    }
    selected
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn selected_closed_shell_density_uses_only_requested_orbitals() {
        let coefficients = array![[1.0, 0.0], [0.0, 1.0]];
        let density = closed_shell_density_for_orbitals(&coefficients, &[1]);
        assert_eq!(density, array![[0.0, 0.0], [0.0, 2.0]]);
    }
}
