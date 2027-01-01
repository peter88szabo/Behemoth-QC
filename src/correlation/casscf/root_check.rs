//! After the optimisation: are the optimised roots still the lowest ones?
//!
//! Every CI solve after the first starts from the previous roots (PySCF's
//! `ci0`), and Davidson started there never leaves the symmetry sectors those
//! roots span. A state of another spatial symmetry that comes down below an
//! averaged root while the orbitals relax is therefore invisible to the
//! macro-iterations. The first, cold solve is protected by the P-space start
//! and the root probe ([`super::ci_solve`]); this is the same protection at
//! the end: one cold CI solve at the converged orbitals. If it finds a lower
//! root than the optimisation converged on, the orbitals were optimised for
//! the wrong states, and the optimisation restarts from these orbitals (its
//! first solve is cold, so it takes the lower roots).
//!
//! With root tracking the user follows states by overlap, and a lower root is
//! expected; it is reported, not acted on.

use std::time::Instant;

use anyhow::Result;

use super::ci_root_probe::MISSED_MARGIN;
use super::driver::{ci_options_for, solve_for};
use super::integral_source::CasscfIntegralSource;
use super::options::CasscfOptions;
use super::result::CasscfResult;
use crate::hamiltonian::hartree_fock::RhfResult;

/// Re-optimisations after a failed check, at most.
const MAX_RESTARTS: usize = 2;

/// `optimise`, then the cold check at the final orbitals (and a restart when
/// it fails), if `options.ci_root_check`.
pub(super) fn optimise_with_root_check(
    reference: &RhfResult,
    ao_eris: &dyn CasscfIntegralSource,
    options: &CasscfOptions,
    optimise: impl Fn(&RhfResult, &CasscfOptions) -> Result<CasscfResult>,
) -> Result<CasscfResult> {
    let wall = Instant::now();
    let mut result = optimise(reference, options)?;
    if !options.ci_root_check {
        return Ok(result);
    }
    let mut check_seconds = 0.0;
    let mut earlier = super::options::CasscfTimings::default();
    for attempt in 0..=MAX_RESTARTS {
        let start = Instant::now();
        let cold = solve_for(&result.molecular_orbitals, reference, ao_eris, options, &ci_options_for(options), None)?;
        check_seconds += start.elapsed().as_secs_f64();
        let lower: Vec<(usize, f64, f64)> = result
            .state_energies
            .iter()
            .zip(&cold.state_energies)
            .enumerate()
            .filter(|(_, (optimised, fresh))| **fresh < **optimised - MISSED_MARGIN)
            .map(|(k, (optimised, fresh))| (k, *optimised, *fresh))
            .collect();
        if options.verbosity > 0 {
            println!(
                "  root check: cold CI at the final orbitals ({:.2} s) -> {}",
                start.elapsed().as_secs_f64(),
                if lower.is_empty() { "the optimised roots are the lowest".to_string() } else { format!("{} lower root(s)", lower.len()) }
            );
        }
        if lower.is_empty() {
            break;
        }
        for (k, optimised, fresh) in &lower {
            println!(
                "  NOTE: state {k}: a cold CI solve at the final orbitals finds {fresh:.10} Eh, below the optimised {optimised:.10} Eh \
                 (a state the warm-started CI could not reach, typically of another spatial symmetry)."
            );
        }
        if options.root_tracking || attempt == MAX_RESTARTS {
            println!(
                "  NOTE: {}; the result is for the states that were optimised.",
                if options.root_tracking { "root tracking is on, so the followed states are kept" } else { "re-optimisation limit reached" }
            );
            break;
        }
        println!("  re-optimising from these orbitals with the lower roots (@casscf root_check = off skips this check)");
        accumulate(&mut earlier, &result.timings);
        let mut start_reference = reference.clone();
        start_reference.molecular_orbitals = result.molecular_orbitals.clone();
        result = optimise(&start_reference, options)?;
    }
    accumulate(&mut result.timings, &earlier);
    result.timings.root_check_seconds += check_seconds;
    result.timings.wall_seconds = wall.elapsed().as_secs_f64();
    Ok(result)
}

fn accumulate(into: &mut super::options::CasscfTimings, from: &super::options::CasscfTimings) {
    into.transformation_seconds += from.transformation_seconds;
    into.ci_seconds += from.ci_seconds;
    into.density_seconds += from.density_seconds;
    into.gradient_seconds += from.gradient_seconds;
    into.hessian_seconds += from.hessian_seconds;
    into.hessian_products += from.hessian_products;
    into.energy_evaluations += from.energy_evaluations;
    into.root_check_seconds += from.root_check_seconds;
}
