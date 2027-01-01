use crate::correlation::xtb_correlation_methods::casci::determinant_occupation_columns;

use super::types::AbInitioCasciResult;
use super::SolverMode;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// Prints the established xTB-CASCI convergence, root, spin, residual, and
/// leading-determinant layout for an ab initio result.
pub fn print_casci_result(result: &AbInitioCasciResult) {
    println!(
        "CASCI determinant count: {}",
        result.casci.determinants.len()
    );
    match result.solver_mode {
        SolverMode::Davidson => println!(
            "CASCI Davidson converged: {} in {} iterations",
            result.casci.converged, result.casci.iterations
        ),
        SolverMode::Dense => println!(
            "CASCI solver converged: {} in {} iterations",
            result.casci.converged, result.casci.iterations
        ),
    }
    println!("Lowest CASCI roots:");
    for state in &result.casci.states {
        println!(
            "  root {:>2}: E = {:>18.10} Hartree, dE = {:>10.5} eV, <S^2> = {:>8.4} {:>9}, residual = {:>9.2e}",
            state.root,
            state.energy,
            state.excitation_energy * HARTREE_TO_EV,
            state.spin_squared,
            state.spin_label,
            state.residual_norm
        );
        if !state.leading_determinants.is_empty() {
            println!(
                "        {:>11} {:>10} {:>12} {:>18} {:>18}",
                "det(config)", "weight", "CI-coeff", "alpha", "beta"
            );
            for determinant in &state.leading_determinants {
                let (alpha, beta) = determinant_occupation_columns(
                    determinant.determinant,
                    result.casci.n_orbitals,
                );
                println!(
                    "        {:>11} {:>10.5} {:>12.6} {:>18} {:>18}",
                    determinant.index, determinant.weight, determinant.coefficient, alpha, beta
                );
            }
        }
    }
}
