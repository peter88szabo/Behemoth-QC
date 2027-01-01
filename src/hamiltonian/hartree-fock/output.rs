use crate::utils::frontier_orbital_table::frontier_orbital_table;
use crate::utils::calculation_output::print_scf_converged_banner;

use super::options::{HartreeFockTwoElectronMode, RhfEriAlgorithm, RhfOptions};
use super::result::{RhfIteration, RhfResult};

const CALCULATION_RULE: &str =
    "============================================================================";
const TABLE_RULE: &str =
    "------------------------------------------------------------------------------------------------------------";

/// Prints the molecular dimensions and the controls that define the SCF run.
///
/// Keeping all presentation code in this file leaves the SCF driver focused on
/// the mathematical iteration and gives every RHF caller the same output format.
pub(super) fn print_calculation_header(
    electron_count: usize,
    occupied_orbitals: usize,
    number_of_aos: usize,
    use_integral_direct_fock: bool,
    options: &RhfOptions,
    energy_engine_name: Option<&str>,
) {
    println!();
    println!("{CALCULATION_RULE}");
    println!("{:^76}", "RHF self-consistent-field calculation");
    println!("{CALCULATION_RULE}");
    println!("  Number of electrons             {electron_count:>12}");
    println!("  Doubly occupied orbitals        {occupied_orbitals:>12}");
    println!("  Number of AO basis functions    {number_of_aos:>12}");
    println!(
        "  Fock matrix dimension          {:>12} x {:<12}",
        number_of_aos, number_of_aos
    );
    println!(
        "  Maximum memory                 {:>20} MiB",
        options.max_memory_mb
    );
    println!(
        "  AO angular representation      {:>24}",
        options.basis_representation.name()
    );
    println!(
        "  AO ERI algorithm               {:>24}",
        energy_engine_name.unwrap_or_else(|| options.eri_algorithm.name())
    );
    println!(
        "  Fock construction             {:>24}",
        match options.two_electron_mode {
            HartreeFockTwoElectronMode::Rijk(_) => "RI-JK",
            HartreeFockTwoElectronMode::Exact
                if matches!(
                    options.eri_algorithm,
                    RhfEriAlgorithm::ObaraSaika | RhfEriAlgorithm::HybridObaraSaika
                ) && use_integral_direct_fock =>
            {
                "integral-direct"
            }
            HartreeFockTwoElectronMode::Exact => "packed AO ERIs",
        }
    );
    println!(
        "  AO ERI tensor retained        {:>24}",
        if options.retain_ao_eri_tensor {
            "yes"
        } else {
            "no"
        }
    );
    println!(
        "  OS screening tolerance        {:>24.3e}",
        options.eri_screening_tolerance
    );
    println!(
        "  Shell quartet screening       {:>24}",
        options.eri_shell_screening.name()
    );
    println!(
        "  Maximum SCF iterations          {:>12}",
        options.max_iterations
    );
    println!(
        "  Initial density               {:>24}",
        options.initial_guess.name()
    );
    println!("  Fermi smearing              disabled (integer occupations)");
    println!(
        "  SCF accelerator              {:>24}",
        if options.use_diis {
            options.scf_accelerator.name()
        } else {
            "none"
        }
    );
    if options.use_diis
        && matches!(
            options.scf_accelerator,
            super::options::RhfScfAccelerator::Diis
                | super::options::RhfScfAccelerator::AdaptiveDiis
        )
    {
        println!(
            "  DIIS starting iteration        {:>12}",
            options.diis_start_iteration
        );
        println!(
            "  DIIS subspace size             {:>12}",
            options.diis_subspace
        );
    }
    println!();
    println!("  SCF convergence tolerances");
    println!(
        "  Energy change                  {:>12.3e} Hartree",
        options.energy_tolerance
    );
    println!(
        "  Density RMS change             {:>12.3e}",
        options.density_tolerance
    );
    println!(
        "  Orbital gradient RMS           {:>12.3e}",
        options.orbital_gradient_tolerance
    );
    if options.level_shift > 0.0 {
        println!(
            "  Virtual level shift            {:>12.3e} Hartree",
            options.level_shift
        );
    }
    println!("{CALCULATION_RULE}");
    println!();
    println!("Building one- and two-electron AO integrals");
}

/// Prints column labels immediately before the first SCF density update.
pub(super) fn print_iteration_header() {
    println!();
    println!("SCF iteration history");
    println!("{TABLE_RULE}");
    println!(
        "{:>5}  {:>20}  {:>16}  {:>16}  {:>18}",
        "Iter", "Total Energy (Eh)", "Delta E (Eh)", "RMS Delta P", "RMS Commutator"
    );
    println!("{TABLE_RULE}");
}

/// Prints one completed density update while the SCF calculation is running.
pub(super) fn print_iteration(iteration: &RhfIteration) {
    // The first SCF cycle has no preceding energy from which a change can be
    // calculated. A dash communicates that the value is unavailable.
    let energy_change = if iteration.energy_change.is_finite() {
        format!("{:.6e}", iteration.energy_change)
    } else {
        "-".to_string()
    };

    println!(
        "{:5}  {:20.12}  {:>16}  {:16.6e}  {:18.6e}",
        iteration.iteration,
        iteration.total_energy,
        energy_change,
        iteration.density_rms,
        iteration.commutator_rms
    );
}

/// Closes the table and reports the final residuals after successful convergence.
pub(super) fn print_converged(iteration: &RhfIteration, wall_time_seconds: f64) {
    println!("{TABLE_RULE}");
    print_scf_converged_banner("RHF", iteration.iteration);
    println!(
        "Final energy change:       {:12.5e} Hartree",
        iteration.energy_change
    );
    println!("Final density RMS change:  {:12.5e}", iteration.density_rms);
    println!(
        "Final commutator RMS:      {:12.5e}",
        iteration.commutator_rms
    );
    println!("RHF wall time:            {:12.6} s", wall_time_seconds);
    println!();
}
/// Closes the table when the maximum iteration count is reached.
pub(super) fn print_not_converged(iteration: &RhfIteration, wall_time_seconds: f64) {
    println!("{TABLE_RULE}");
    println!(
        "SCF did not converge after {} iterations",
        iteration.iteration
    );
    println!(
        "Final energy change:       {:12.5e} Hartree",
        iteration.energy_change
    );
    println!("Final density RMS change:  {:12.5e}", iteration.density_rms);
    println!(
        "Final commutator RMS:      {:12.5e}",
        iteration.commutator_rms
    );
    println!("RHF wall time:            {:12.6} s", wall_time_seconds);
    println!();
}

/// Prints the converged energy decomposition and canonical orbital spectrum.
pub(super) fn print_final_result(result: &RhfResult) {
    println!("Final RHF energy");
    println!("------------------------------------------------------");
    println!(
        "Electronic energy:        {:>18.10} Hartree",
        result.electronic_energy
    );
    println!(
        "Nuclear repulsion energy: {:>18.10} Hartree",
        result.nuclear_repulsion_energy
    );
    println!(
        "SCF total energy:         {:>18.10} Hartree",
        result.total_energy
    );
    println!("======================================================");
    println!("SCF iterations:           {:>18}", result.iterations);
    println!("------------------------------------------------------");
    println!();
    println!("Timings");
    println!("------------------------------------------------------");
    println!(
        "One-electron integrals:       {:>10.3} s",
        result.one_electron_integral_seconds
    );
    println!(
        "AO ERI build:                 {:>10.3} s",
        result.ao_eri_build_seconds
    );
    println!(
        "Initial guess:                {:>10.3} s",
        result.initial_guess_seconds
    );
    println!(
        "Fock construction:            {:>10.3} s",
        result.fock_build_seconds
    );
    println!(
        "Fock diagonalization:         {:>10.3} s",
        result.fock_diagonalization_seconds
    );
    println!(
        "Remaining SCF work:           {:>10.3} s",
        result.scf_solver_seconds
    );
    println!(
        "Complete SCF phase:           {:>10.3} s",
        result.scf_seconds
    );
    println!(
        "Whole RHF:                    {:>10.3} s",
        result.wall_time_seconds
    );
    println!("------------------------------------------------------");
    println!();
    print!(
        "{}",
        frontier_orbital_table(&result.orbital_energies, result.occupied_orbitals, 2)
    );
    println!();
}
