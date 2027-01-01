//! Standard diagnostics for a frozen-core MP2 analytical gradient.

use crate::correlation::mp2::Mp2GradientOptions;
use crate::molecule::Molecule;
use crate::utils::calculation_output::print_major_section;

use super::gradient_result::FrozenCoreMp2GradientResult;

const RULE: &str =
    "================================================================================";

pub(crate) fn print_frozen_core_gradient_result(
    molecule: &Molecule,
    result: &FrozenCoreMp2GradientResult,
    options: &Mp2GradientOptions,
) {
    let gradient = &result.mp2_gradient;
    print_major_section("Closed-shell frozen-core MP2 analytical gradient");
    println!(
        "  RHF reference energy            {:>20.12} Hartree",
        gradient.mp2.reference_energy
    );
    println!(
        "  MP2 correlation energy          {:>20.12} Hartree",
        gradient.mp2.correlation_energy
    );
    println!(
        "  MP2 total energy                {:>20.12} Hartree",
        gradient.mp2.total_energy
    );
    println!(
        "  Frozen occupied orbitals        {:>20}",
        gradient.mp2.frozen_occupied_orbitals
    );
    println!(
        "  Active occupied orbitals        {:>20}",
        gradient.mp2.correlated_occupied_orbitals
    );
    println!(
        "  Core-active density norm        {:>20.6e}",
        result.core_active_density_norm
    );
    println!("{RULE}");
    println!(
        "  Z-vector iterations             {:>20}",
        gradient.z_iterations
    );
    println!(
        "  Z-vector Euclidean norm         {:>20.6e}",
        gradient.z_vector_norm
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
        "  Gradient integral transformation {:>19.6} s",
        gradient.timings.pair_integral_transformation_seconds
    );
    println!(
        "  Amplitude formation             {:>20.6} s",
        gradient.timings.amplitude_formation_seconds
    );
    println!(
        "  Amplitude AO back-transform     {:>20.6} s",
        gradient.timings.amplitude_back_transformation_seconds
    );
    println!(
        "  Dense densities and source      {:>20.6} s",
        gradient.timings.dense_intermediate_seconds
    );
    println!(
        "  Quarter-transformed source      {:>20.6} s",
        gradient.timings.quarter_transformed_y_seconds
    );
    println!(
        "  Z-vector solve                  {:>20.6} s",
        gradient.timings.z_vector_seconds
    );
    println!(
        "  Relaxed density and overlap W   {:>20.6} s",
        gradient.timings.effective_density_seconds
    );
    println!(
        "  MP2 ERI derivative coefficients {:>20.6} s",
        gradient.timings.two_electron_coefficient_seconds
    );
    println!(
        "  One-electron derivatives        {:>20.6} s",
        gradient.timings.one_electron_derivative_seconds
    );
    println!(
        "  Two-electron derivatives        {:>20.6} s",
        gradient.timings.two_electron_derivative_seconds
    );
    println!(
        "  Complete frozen-core gradient   {:>20.6} s",
        gradient.timings.gradient_seconds
    );
    println!(
        "  RHF plus frozen-core gradient   {:>20.6} s",
        gradient.timings.rhf_plus_gradient_seconds
    );
    println!("{RULE}");
    println!();
}
