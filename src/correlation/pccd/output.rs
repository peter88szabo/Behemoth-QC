use super::result::PccdResult;

/// Prints the pCCD summary in the established Behemoth result format.
pub(super) fn print_pccd_result(result: &PccdResult) {
    println!();
    println!("  Restricted pCCD (pair coupled-cluster doubles)");
    println!("  ---------------------------------------------");
    println!(
        "  Active space                     {} occupied x {} virtual",
        result.active_occupied, result.active_virtual
    );
    if result.frozen_occupied > 0 || result.frozen_virtual > 0 {
        println!(
            "  Frozen orbitals                  {} core, {} virtual",
            result.frozen_occupied, result.frozen_virtual
        );
    }
    println!(
        "  Amplitude iterations             {} ({})",
        result.iterations,
        if result.converged {
            "converged"
        } else {
            "NOT converged"
        }
    );
    println!(
        "  Largest amplitude residual       {:>20.12e}",
        result.residual_norm
    );
    match result.auxiliary_basis.as_deref() {
        Some(basis) => println!("  Integral source                  density fitted, {basis}"),
        None => println!("  Integral source                  exact four-centre"),
    }
    println!();
    if result.orbital_optimised {
        println!(
            "  SCF reference energy             {:>20.10} Eh",
            result.scf_energy
        );
        println!(
            "  Optimised determinant energy     {:>20.10} Eh",
            result.reference_energy
        );
    } else {
        println!(
            "  Reference energy                 {:>20.10} Eh",
            result.reference_energy
        );
    }
    println!(
        "  pCCD correlation energy          {:>20.10} Eh",
        result.correlation_energy
    );
    println!(
        "  Total pCCD energy                {:>20.10} Eh",
        result.total_energy
    );

    if result.orbital_optimised {
        println!(
            "  Orbital macro-iterations         {} (|g| = {:.3e})",
            result.orbital_iterations, result.orbital_gradient_norm
        );
    }

    if !result.orbital_optimised {
        println!();
        println!("  +---------------------------------------------------------------+");
        println!("  | This energy is NOT size consistent.                           |");
        println!("  |                                                               |");
        println!("  | pCCD is size extensive through its exponential pair ansatz,   |");
        println!("  | but size consistency additionally requires the orbitals to be |");
        println!("  | optimised for it. These amplitudes sit on frozen reference    |");
        println!("  | orbitals, so this is a well-defined correlation energy for    |");
        println!("  | those orbitals and not the pCCD model energy.                 |");
        println!("  +---------------------------------------------------------------+");
    }

    result.timings.report();
}
