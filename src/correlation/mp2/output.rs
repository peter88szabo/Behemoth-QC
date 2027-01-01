use crate::utils::calculation_output::print_major_section;

use super::options::Mp2Options;
use super::result::Mp2Result;

const RULE: &str =
    "================================================================================";

/// Prints a compact summary of the noniterative MP2 correction.
pub(super) fn print_mp2_result(result: &Mp2Result, options: &Mp2Options) {
    print_major_section("Closed-shell MP2 correlation energy");
    println!(
        "  Maximum memory                 {:>16} MiB",
        options.max_memory_mb
    );
    println!(
        "  Frozen occupied orbitals       {:>16}",
        result.frozen_occupied_orbitals
    );
    println!(
        "  Correlated occupied orbitals   {:>16}",
        result.correlated_occupied_orbitals
    );
    println!(
        "  Virtual orbitals               {:>16}",
        result.virtual_orbitals
    );
    println!(
        "  Excitation terms               {:>16}",
        result.excitation_terms
    );
    println!(
        "  Denominator tolerance          {:>16.3e} Hartree",
        options.denominator_tolerance
    );
    println!(
        "  Smallest denominator           {:>16.6e} Hartree",
        result.smallest_denominator
    );
    println!("{RULE}");
    println!(
        "  RHF reference energy           {:>20.12} Hartree",
        result.reference_energy
    );
    println!(
        "  Opposite-spin correlation      {:>20.12} Hartree",
        result.opposite_spin_correlation_energy
    );
    println!(
        "  Same-spin correlation          {:>20.12} Hartree",
        result.same_spin_correlation_energy
    );
    println!(
        "  MP2 correlation energy         {:>20.12} Hartree",
        result.correlation_energy
    );
    println!(
        "  MP2 total energy               {:>20.12} Hartree",
        result.total_energy
    );
    println!();
    println!("MP2 timings");
    println!("{RULE}");
    println!(
        "  AO-to-MO transformation time     {:>20.6} s",
        result.integral_transformation_seconds
    );
    println!(
        "  MP2 energy assembly time         {:>20.6} s",
        result.energy_evaluation_seconds
    );
    println!(
        "  MP2 wall time                   {:>20.6} s",
        result.wall_time_seconds
    );
    println!("{RULE}");
    println!();
}
