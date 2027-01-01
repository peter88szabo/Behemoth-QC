//! Printing a CCSD result.

use super::result::CcsdResult;

pub fn print_ccsd_result(result: &CcsdResult) {
    println!();
    println!("  Closed-shell CCSD ({})", result.integrals);
    println!(
        "    correlated orbitals     {} occupied, {} virtual",
        result.active_occupied_orbitals, result.active_virtual_orbitals
    );
    if result.frozen_occupied_orbitals > 0 {
        println!(
            "    frozen core             {} orbitals (default; `@ccsd frozen_core = none` correlates all electrons)",
            result.frozen_occupied_orbitals
        );
    }
    if result.frozen_virtual_orbitals > 0 {
        println!("    frozen virtuals         {}", result.frozen_virtual_orbitals);
    }
    println!("    E(reference)            {:>20.10} Eh", result.reference_energy);
    println!("    E(MP2) correlation      {:>20.10} Eh", result.mp2_correlation_energy);
    println!("    E(CCSD) correlation     {:>20.10} Eh", result.correlation_energy);
    println!("    E(CCSD) total           {:>20.10} Eh", result.total_energy);
    if let Some(checks) = result.triples_diagnostics {
        checks.report();
    }
    if let Some(triples) = result.triples_correction {
        println!("    E(T) correction         {:>20.10} Eh", triples);
        println!("    E(CCSD(T)) total        {:>20.10} Eh", result.total_energy + triples);
    }
    println!("    T1 diagnostic           {:>20.6}", result.t1_diagnostic);
    println!("    final ||Ω/D||₂          {:>20.6e}", result.amplitude_residual_norm);
    if result.converged {
        println!("    converged in {} iterations", result.iterations);
    } else {
        println!("    NOT CONVERGED after {} iterations", result.iterations);
    }
    result.timings.report();
}
