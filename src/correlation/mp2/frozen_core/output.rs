use crate::utils::calculation_output::print_major_section;

use super::options::FrozenCoreMp2Options;
use super::result::FrozenCoreMp2Result;

const RULE: &str =
    "================================================================================";

/// Prints the conventional frozen-core MP2 energy and its exact model space.
pub(crate) fn print_frozen_core_mp2_result(
    result: &FrozenCoreMp2Result,
    options: &FrozenCoreMp2Options,
) {
    print_major_section("Closed-shell frozen-core MP2 correlation energy");
    println!(
        "  Maximum memory                 {:>16} MiB",
        options.max_memory_mb
    );
    let one_based = |indices: &[usize]| indices.iter().map(|&index| index + 1).collect::<Vec<_>>();
    println!(
        "  Frozen occupied MOs           {:?}",
        one_based(result.orbital_spaces.frozen_occupied())
    );
    println!(
        "  Active occupied MOs           {:?}",
        one_based(result.orbital_spaces.active_occupied())
    );
    println!(
        "  Active virtual MOs            {:?}",
        one_based(result.orbital_spaces.active_virtual())
    );
    println!(
        "  Denominator tolerance          {:>16.3e} Hartree",
        options.denominator_tolerance
    );
    println!(
        "  Smallest denominator           {:>16.6e} Hartree",
        result.mp2.smallest_denominator
    );
    println!("{RULE}");
    println!(
        "  RHF reference energy           {:>20.12} Hartree",
        result.mp2.reference_energy
    );
    println!(
        "  Opposite-spin correlation      {:>20.12} Hartree",
        result.mp2.opposite_spin_correlation_energy
    );
    println!(
        "  Same-spin correlation          {:>20.12} Hartree",
        result.mp2.same_spin_correlation_energy
    );
    println!(
        "  MP2 correlation energy         {:>20.12} Hartree",
        result.mp2.correlation_energy
    );
    println!(
        "  MP2 total energy               {:>20.12} Hartree",
        result.mp2.total_energy
    );
    println!();
    println!("MP2 timings");
    println!("{RULE}");
    println!(
        "  AO-to-MO transformation time  {:>21.6} s",
        result.mp2.integral_transformation_seconds
    );
    println!(
        "  MP2 energy assembly time      {:>21.6} s",
        result.mp2.energy_evaluation_seconds
    );
    println!(
        "  Frozen-core MP2 wall time     {:>21.6} s",
        result.mp2.wall_time_seconds
    );
    println!("{RULE}");
    println!();
}
