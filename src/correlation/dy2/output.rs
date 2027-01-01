use crate::utils::calculation_output::print_major_section;

use super::options::Dy2Options;
use super::result::Dy2Result;
use super::spectrum::RootStatus;

const RULE: &str =
    "================================================================================";

/// Prints a compact summary of a DY2 or MP2-MP2 correlation correction.
pub(super) fn print_dy2_result(result: &Dy2Result, options: &Dy2Options) {
    print_major_section("Closed-shell denominator-dressed MP2 correlation");
    println!(
        "  Method                          {:>16}",
        result.denominator_model.label()
    );
    println!(
        "  Dressed orbitals                {:>16}",
        result.dressed_orbital_selection.label()
    );
    println!(
        "  Dressed orbital count          {:>16}",
        result.spectrum.dressed_orbitals
    );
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
        "  Smallest HF denominator        {:>16.6e} Hartree",
        result.smallest_hartree_fock_denominator
    );
    println!(
        "  Smallest dressed denominator   {:>16.6e} Hartree",
        result.smallest_dressed_denominator
    );
    println!(
        "  HF HOMO-LUMO gap               {:>16.6e} Hartree",
        result.spectrum.hartree_fock_gap()
    );
    println!(
        "  Dressed HOMO-LUMO gap          {:>16.6e} Hartree",
        result.spectrum.quasiparticle_gap()
    );
    let (smallest_shift, largest_shift) = result.spectrum.shift_extrema();
    println!(
        "  Smallest quasiparticle shift   {:>16.6e} Hartree",
        smallest_shift
    );
    println!(
        "  Largest quasiparticle shift    {:>16.6e} Hartree",
        largest_shift
    );
    println!(
        "  Largest Dyson residual         {:>16.3e} Hartree",
        result.spectrum.largest_residual()
    );
    println!(
        "  Self-energy passes             {:>16}",
        result.spectrum.self_energy_passes
    );
    println!(
        "  Continuation stages used       {:>16}",
        result.spectrum.continuation_stages
    );

    let low_weight = result.spectrum.low_weight_orbitals(options.low_z_warning);
    if !low_weight.is_empty() {
        println!(
            "  WARNING: {} orbital(s) have a quasiparticle weight below {:.3}: {}",
            low_weight.len(),
            options.low_z_warning,
            low_weight
                .iter()
                .map(|orbital| (orbital + 1).to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    if options.verbosity > 1 {
        print_spectrum_table(result);
    }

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
        "  Dressed correlation energy     {:>20.12} Hartree",
        result.correlation_energy
    );
    println!(
        "  Dressed total energy           {:>20.12} Hartree",
        result.total_energy
    );
    println!();
    println!("Denominator-dressed MP2 timings");
    println!("{RULE}");
    println!(
        "  Occupied-virtual transformation  {:>18.6} s",
        result.integral_transformation_seconds
    );
    println!(
        "  Root solution (self-energy)      {:>18.6} s",
        result.root_solution_seconds
    );
    println!(
        "  Energy assembly time             {:>18.6} s",
        result.energy_evaluation_seconds
    );
    println!(
        "  Total wall time                  {:>18.6} s",
        result.wall_time_seconds
    );
    println!("{RULE}");
    println!();
}

/// Prints the per-orbital quasiparticle diagnostic table.
fn print_spectrum_table(result: &Dy2Result) {
    let spectrum = &result.spectrum;
    println!("{RULE}");
    println!(
        "  {:>4} {:>16} {:>16} {:>14} {:>10} {:>12} {:>10}",
        "MO", "eps_HF (Eh)", "eps_QP (Eh)", "shift (Eh)", "Z", "pole dist.", "status"
    );
    for orbital in 0..spectrum.hartree_fock_energies.len() {
        let occupied_marker = if orbital < spectrum.occupied_orbitals {
            "occ"
        } else {
            "vir"
        };
        let status = spectrum.status[orbital];
        let pole_distance = spectrum.nearest_pole_distances[orbital];
        let pole_field = if status == RootStatus::Frozen || !pole_distance.is_finite() {
            "n/a".to_string()
        } else {
            format!("{pole_distance:.3e}")
        };
        println!(
            "  {:>4} {:>16.8} {:>16.8} {:>14.6e} {:>10.4} {:>12} {:>10} ({occupied_marker})",
            orbital + 1,
            spectrum.hartree_fock_energies[orbital],
            spectrum.quasiparticle_energies[orbital],
            spectrum.shifts[orbital],
            spectrum.z_factors[orbital],
            pole_field,
            status.label(),
        );
    }
}
