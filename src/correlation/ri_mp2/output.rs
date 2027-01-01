use crate::utils::calculation_output::print_major_section;

use super::options::RiMp2Options;
use super::result::RiMp2Result;

pub(crate) fn print_ri_mp2_result(result: &RiMp2Result, options: &RiMp2Options) {
    if options.verbosity == 0 {
        return;
    }
    print_major_section("Frozen-core RI-MP2 correlation energy");
    println!(
        "Auxiliary basis:                 {}",
        result.auxiliary_basis
    );
    println!(
        "Auxiliary functions:       {:>12}",
        result.auxiliary_functions
    );
    println!(
        "Frozen occupied MOs:      {:>12}",
        result.orbital_spaces.frozen_occupied().len()
    );
    println!(
        "Active occupied MOs:      {:>12}",
        result.orbital_spaces.active_occupied().len()
    );
    println!(
        "Virtual MOs:              {:>12}",
        result.orbital_spaces.active_virtual().len()
    );
    println!("------------------------------------------------------------");
    println!(
        "Opposite-spin correlation: {:>18.10} Hartree",
        result.mp2.opposite_spin_correlation_energy
    );
    println!(
        "Same-spin correlation:     {:>18.10} Hartree",
        result.mp2.same_spin_correlation_energy
    );
    println!(
        "RI-MP2 correlation energy:  {:>18.10} Hartree",
        result.mp2.correlation_energy
    );
    println!(
        "RHF plus RI-MP2 energy:     {:>18.10} Hartree",
        result.mp2.total_energy
    );
    println!();
    println!("Timings");
    println!("------------------------------------------------------------");
    println!(
        "Three-center and metric:    {:>12.3} s",
        result.timings.three_center_and_metric_seconds
    );
    println!(
        "Metric factorization:       {:>12.3} s",
        result.timings.metric_factorization_seconds
    );
    println!(
        "AO to MO and whitening:     {:>12.3} s",
        result.timings.ao_to_mo_and_whitening_seconds
    );
    println!(
        "Occupied-pair energy:       {:>12.3} s",
        result.timings.pair_energy_seconds
    );
    println!(
        "Complete RI-MP2 phase:      {:>12.3} s",
        result.timings.wall_time_seconds
    );
    println!("------------------------------------------------------------");
    println!();
}
