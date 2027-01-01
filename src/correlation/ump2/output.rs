use crate::utils::calculation_output::print_major_section;

use super::result::UmpResult;

const RULE: &str =
    "================================================================================";

/// Prints a compact summary of the noniterative UMP2 correction.
pub(super) fn print_ump2_result(result: &UmpResult) {
    print_major_section("Unrestricted UHF-reference MP2 correlation energy");
    println!(
        "  Frozen alpha occupied orbitals  {:>15}",
        result.frozen_alpha_occupied_orbitals
    );
    println!(
        "  Frozen beta occupied orbitals   {:>15}",
        result.frozen_beta_occupied_orbitals
    );
    println!(
        "  Correlated alpha occupied       {:>15}",
        result.correlated_alpha_occupied_orbitals
    );
    println!(
        "  Correlated beta occupied        {:>15}",
        result.correlated_beta_occupied_orbitals
    );
    println!(
        "  Alpha virtual orbitals          {:>15}",
        result.alpha_virtual_orbitals
    );
    println!(
        "  Beta virtual orbitals           {:>15}",
        result.beta_virtual_orbitals
    );
    println!(
        "  Smallest denominator            {:>15.6e} Hartree",
        result.smallest_denominator
    );
    println!("{RULE}");
    println!(
        "  UHF reference energy            {:>20.12} Hartree",
        result.reference_energy
    );
    println!(
        "  Alpha-alpha correlation         {:>20.12} Hartree",
        result.alpha_alpha_correlation_energy
    );
    println!(
        "  Beta-beta correlation           {:>20.12} Hartree",
        result.beta_beta_correlation_energy
    );
    println!(
        "  Alpha-beta correlation          {:>20.12} Hartree",
        result.alpha_beta_correlation_energy
    );
    println!(
        "  UMP2 correlation energy         {:>20.12} Hartree",
        result.correlation_energy
    );
    println!(
        "  UMP2 total energy               {:>20.12} Hartree",
        result.total_energy
    );
    println!();
    println!("UMP2 timings");
    println!("{RULE}");
    println!(
        "  AO-to-MO transformation time     {:>20.6} s",
        result.integral_transformation_seconds
    );
    println!(
        "  UMP2 energy assembly time        {:>20.6} s",
        result.energy_evaluation_seconds
    );
    println!(
        "  UMP2 wall time                  {:>20.6} s",
        result.wall_time_seconds
    );
    println!("{RULE}");
    println!();
}
