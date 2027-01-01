use crate::correlation::mp2::Mp2GradientOptions;
use crate::molecule::Molecule;
use crate::utils::calculation_output::print_major_section;

use super::gradient_result::RiMp2GradientResult;

const RULE: &str =
    "================================================================================";

pub(crate) fn print_ri_mp2_gradient_result(
    molecule: &Molecule,
    result: &RiMp2GradientResult,
    options: &Mp2GradientOptions,
) {
    if options.verbosity == 0 {
        return;
    }
    let gradient = &result.mp2_gradient;
    print_major_section("Frozen-core RI-MP2 analytical gradient");
    println!(
        "  Auxiliary basis                 {:>20}",
        result.auxiliary_basis
    );
    println!(
        "  Auxiliary functions             {:>20}",
        result.auxiliary_functions
    );
    println!(
        "  Frozen occupied orbitals        {:>20}",
        result.orbital_spaces.frozen_occupied().len()
    );
    println!(
        "  RHF reference energy            {:>20.12} Hartree",
        gradient.mp2.reference_energy
    );
    println!(
        "  RI-MP2 correlation energy       {:>20.12} Hartree",
        gradient.mp2.correlation_energy
    );
    println!(
        "  RHF plus RI-MP2 energy          {:>20.12} Hartree",
        gradient.mp2.total_energy
    );
    println!("{RULE}");
    println!(
        "  Z-vector iterations             {:>20}",
        gradient.z_iterations
    );
    println!(
        "  Z relative residual             {:>20.6e}",
        gradient.z_relative_residual
    );
    println!(
        "  Z maximum residual              {:>20.6e}",
        gradient.z_maximum_residual
    );
    println!(
        "  Z relative tolerance            {:>20.3e}",
        options.z_relative_tolerance
    );
    println!(
        "  Z maximum tolerance             {:>20.3e}",
        options.z_maximum_tolerance
    );
    println!("{RULE}");
    println!("Nuclear gradient");
    println!("Units: Hartree/bohr");
    println!(" Atom  Element             X                  Y                  Z");
    println!("{RULE}");
    for (atom, components) in gradient.gradient.iter().enumerate() {
        println!(
            "{:5}  {:>7}  {:18.10} {:18.10} {:18.10}",
            atom + 1,
            molecule.atom[atom].element,
            components[0],
            components[1],
            components[2]
        );
    }
    println!("{RULE}");
    println!();
    println!("Timings");
    println!(
        "  Three-center and metric         {:>20.6} s",
        result.timings.three_center_and_metric_seconds
    );
    println!(
        "  Metric factorization            {:>20.6} s",
        result.timings.metric_factorization_seconds
    );
    println!(
        "  Factors and amplitudes          {:>20.6} s",
        result.timings.factor_and_amplitude_seconds
    );
    println!(
        "  Dense response intermediates    {:>20.6} s",
        result.timings.dense_response_intermediates_seconds
    );
    println!(
        "  Fitted Y and overlap terms      {:>20.6} s",
        result.timings.fitted_y_and_overlap_seconds
    );
    println!(
        "  Z-vector solve                  {:>20.6} s",
        result.timings.z_vector_seconds
    );
    println!(
        "  Relaxed density                 {:>20.6} s",
        result.timings.relaxed_density_seconds
    );
    println!(
        "  Fitted integral adjoints        {:>20.6} s",
        result.timings.fitted_adjoint_seconds
    );
    println!(
        "  One-electron derivatives        {:>20.6} s",
        result.timings.one_electron_derivative_seconds
    );
    println!(
        "  Separable two-electron deriv.    {:>20.6} s",
        result.timings.separable_two_electron_derivative_seconds
    );
    println!(
        "  Three-center and metric deriv.  {:>20.6} s",
        result
            .timings
            .fitted_three_center_and_metric_derivative_seconds
    );
    println!(
        "  Nuclear repulsion               {:>20.6} s",
        result.timings.nuclear_repulsion_seconds
    );
    println!(
        "  Complete RI-MP2 gradient        {:>20.6} s",
        result.timings.gradient_seconds
    );
    println!(
        "  RHF plus RI-MP2 gradient        {:>20.6} s",
        result.timings.rhf_plus_gradient_seconds
    );
    println!("{RULE}");
}
