//! Standard diagnostic report for a closed-shell MP2 analytical gradient.

use crate::molecule::Molecule;
use crate::utils::calculation_output::print_major_section;

use super::gradient_options::Mp2GradientOptions;
use super::gradient_result::Mp2GradientResult;

const RULE: &str =
    "================================================================================";

pub(crate) fn print_mp2_gradient_result(
    molecule: &Molecule,
    result: &Mp2GradientResult,
    options: &Mp2GradientOptions,
) {
    print_major_section("Closed-shell all-electron MP2 analytical gradient");
    println!(
        "  RHF reference energy            {:>20.12} Hartree",
        result.mp2.reference_energy
    );
    println!(
        "  Opposite-spin correlation       {:>20.12} Hartree",
        result.mp2.opposite_spin_correlation_energy
    );
    println!(
        "  Same-spin correlation           {:>20.12} Hartree",
        result.mp2.same_spin_correlation_energy
    );
    println!(
        "  MP2 correlation energy          {:>20.12} Hartree",
        result.mp2.correlation_energy
    );
    println!(
        "  MP2 total energy                {:>20.12} Hartree",
        result.mp2.total_energy
    );
    println!("{RULE}");
    println!(
        "  Z-vector iterations             {:>20}",
        result.z_iterations
    );
    println!(
        "  Z-vector Euclidean norm         {:>20.6e}",
        result.z_vector_norm
    );
    println!(
        "  Z relative residual             {:>20.6e}",
        result.z_relative_residual
    );
    println!(
        "  Z maximum residual              {:>20.6e}",
        result.z_maximum_residual
    );
    println!(
        "  Z GMRES fallback                {:>20}",
        if result.z_used_gmres_fallback {
            "used"
        } else {
            "not used"
        }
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
    for (atom, components) in result.gradient.iter().enumerate() {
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
        "  Kvv and Kvo transformation      {:>20.6} s",
        result.timings.pair_integral_transformation_seconds
    );
    println!(
        "  Amplitude formation             {:>20.6} s",
        result.timings.amplitude_formation_seconds
    );
    println!(
        "  Amplitude AO back-transform     {:>20.6} s",
        result.timings.amplitude_back_transformation_seconds
    );
    println!(
        "  Dense X, A and Y terms          {:>20.6} s",
        result.timings.dense_intermediate_seconds
    );
    println!(
        "  Quarter-transformed Y           {:>20.6} s",
        result.timings.quarter_transformed_y_seconds
    );
    println!(
        "  Z-vector solve                  {:>20.6} s",
        result.timings.z_vector_seconds
    );
    println!(
        "  Relaxed density and overlap W   {:>20.6} s",
        result.timings.effective_density_seconds
    );
    println!(
        "  MP2 ERI derivative coefficients {:>20.6} s",
        result.timings.two_electron_coefficient_seconds
    );
    println!(
        "  One-electron derivatives        {:>20.6} s",
        result.timings.one_electron_derivative_seconds
    );
    println!(
        "  Two-electron derivatives        {:>20.6} s",
        result.timings.two_electron_derivative_seconds
    );
    println!(
        "  Nuclear repulsion               {:>20.6} s",
        result.timings.nuclear_repulsion_seconds
    );
    println!(
        "  Complete MP2 gradient           {:>20.6} s",
        result.timings.gradient_seconds
    );
    println!(
        "  RHF plus MP2 gradient           {:>20.6} s",
        result.timings.rhf_plus_gradient_seconds
    );
    println!("{RULE}");
    println!();
}
