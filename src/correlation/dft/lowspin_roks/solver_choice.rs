//! Solver selection for low-spin ROKS.
//!
//! All three engines ([`super::sgm`], [`super::generalized_fock_diis`],
//! [`super::bfgs`]) solve the *same* stationarity condition -- see this
//! module's parent doc comment. Picking one is a numerical choice, not a
//! choice of physical method, which is why this lives as one small
//! dispatcher rather than three independent entry points a caller has to
//! know about ahead of time.

use anyhow::Result;
use ndarray::Array2;

use super::bfgs::{minimize_energy_via_bfgs, BfgsOptions};
use super::evaluator::RoksEvaluation;
use super::generalized_fock_diis::{solve_generalized_fock_diis, GfDiisOptions};
use super::sgm::{minimize_square_gradient, SgmOptions};
use super::spec::RoksStateSpec;

/// Which engine to run. Default is GFDIIS: on the O2 validation case it
/// reached the same answer as the other two in 6-10 iterations versus their
/// 80-150+, making it the fast default rather than the correctness reference
/// (SGM) or the cross-validation-only third check (BFGS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RoksSolver {
    Sgm,
    #[default]
    Gfdiis,
    Bfgs,
}

/// Per-solver tunables, held together so a caller can carry one value and
/// dispatch on `solver` without needing to already know which of the three
/// `*Options` structs is the live one.
#[derive(Debug, Clone)]
pub struct RoksSolverOptions {
    pub solver: RoksSolver,
    pub sgm: SgmOptions,
    pub gfdiis: GfDiisOptions,
    pub bfgs: BfgsOptions,
    /// Try the other engines when the selected one fails to converge.
    ///
    /// This is low-spin ROKS's form of the SCF rescue. The other drivers fall
    /// back from DIIS to direct minimisation; here every engine already *is* a
    /// direct minimisation, so there is nothing to switch to except a different
    /// one. That is worth doing because they fail differently: SGM minimises
    /// `||g||^2` and can stall on a plateau where the gradient stops shrinking,
    /// GFDIIS can oscillate, and BFGS can collapse onto a different state. A
    /// case that defeats one routinely yields to another.
    ///
    /// On by default -- a failed solve is useless, so there is nothing to lose.
    pub rescue: bool,
    /// Zero is silent; one announces a rescue and which engine took over.
    pub verbosity: u8,
}

impl Default for RoksSolverOptions {
    fn default() -> Self {
        Self {
            solver: RoksSolver::default(),
            sgm: SgmOptions::default(),
            gfdiis: GfDiisOptions::default(),
            bfgs: BfgsOptions::default(),
            rescue: true,
            verbosity: 0,
        }
    }
}

impl RoksSolver {
    /// The order engines are tried in when a rescue is needed.
    ///
    /// GFDIIS first because it is much the fastest when it works, then BFGS,
    /// then SGM as the correctness reference of last resort.
    const RESCUE_ORDER: [RoksSolver; 3] =
        [RoksSolver::Gfdiis, RoksSolver::Bfgs, RoksSolver::Sgm];

    fn name(self) -> &'static str {
        match self {
            RoksSolver::Sgm => "SGM",
            RoksSolver::Gfdiis => "GFDIIS",
            RoksSolver::Bfgs => "BFGS",
        }
    }
}

/// Outcome of whichever solver ran, reduced to the fields every caller needs.
#[derive(Debug, Clone)]
pub struct RoksSolverSolution {
    pub orbitals: Array2<f64>,
    pub evaluation: RoksEvaluation,
    pub converged: bool,
    pub iterations: usize,
    /// Only ever `true` for [`RoksSolver::Bfgs`] -- see
    /// [`super::bfgs::BfgsSolution::collapsed`]. SGM and GFDIIS have no
    /// analogous failure mode, so this is always `false` for them.
    pub collapsed: bool,
}

/// Runs the selected engine, falling back to the others if it fails.
///
/// A rescue is announced in the output stream, because a result produced by a
/// different engine than the one asked for is a result whose provenance has
/// changed -- and that is not something a reader should have to infer.
pub fn solve<E>(
    initial_orbitals: Array2<f64>,
    overlap: &Array2<f64>,
    spec: &RoksStateSpec,
    options: &RoksSolverOptions,
    mut evaluate: E,
) -> Result<RoksSolverSolution>
where
    E: FnMut(&Array2<f64>) -> Result<RoksEvaluation>,
{
    let first = run_one(
        initial_orbitals.clone(),
        overlap,
        spec,
        options.solver,
        options,
        &mut evaluate,
    );
    match &first {
        Ok(solution) if solution.converged && !solution.collapsed => return first,
        _ if !options.rescue => return first,
        _ => {}
    }

    if options.verbosity > 0 {
        println!();
        println!("  ==========================================================");
        println!("   SCF-rescue switched on");
        println!("  ==========================================================");
        match &first {
            Ok(solution) if solution.collapsed => println!(
                "   {} collapsed onto a different state after {} iterations.",
                options.solver.name(),
                solution.iterations
            ),
            Ok(solution) => println!(
                "   {} did not converge in {} iterations.",
                options.solver.name(),
                solution.iterations
            ),
            Err(error) => println!("   {} failed: {error}", options.solver.name()),
        }
        println!("   Trying the remaining low-spin ROKS engines in turn.");
        println!("  ----------------------------------------------------------");
    }

    // Every engine solves the same stationarity condition, so a solution from
    // any of them is the same physical answer -- only the route differs.
    for solver in RoksSolver::RESCUE_ORDER {
        if solver == options.solver {
            continue;
        }
        let attempt = run_one(
            initial_orbitals.clone(),
            overlap,
            spec,
            solver,
            options,
            &mut evaluate,
        );
        match attempt {
            Ok(solution) if solution.converged && !solution.collapsed => {
                if options.verbosity > 0 {
                    println!(
                        "   {} converged in {} iterations, E = {:.12} Eh",
                        solver.name(),
                        solution.iterations,
                        solution.evaluation.energy
                    );
                    println!("  ==========================================================");
                    println!();
                }
                return Ok(solution);
            }
            _ => {
                if options.verbosity > 0 {
                    println!("   {} did not converge either.", solver.name());
                }
            }
        }
    }

    if options.verbosity > 0 {
        println!("   No low-spin ROKS engine converged.");
        println!("  ==========================================================");
        println!();
    }
    first
}

/// Runs exactly one engine, with no rescue.
fn run_one<E>(
    initial_orbitals: Array2<f64>,
    overlap: &Array2<f64>,
    spec: &RoksStateSpec,
    solver: RoksSolver,
    options: &RoksSolverOptions,
    mut evaluate: E,
) -> Result<RoksSolverSolution>
where
    E: FnMut(&Array2<f64>) -> Result<RoksEvaluation>,
{
    match solver {
        RoksSolver::Sgm => {
            let solution =
                minimize_square_gradient(initial_orbitals, spec, &options.sgm, &mut evaluate)?;
            Ok(RoksSolverSolution {
                orbitals: solution.orbitals,
                evaluation: solution.evaluation,
                converged: solution.converged,
                iterations: solution.iterations,
                collapsed: false,
            })
        }
        RoksSolver::Gfdiis => {
            let solution = solve_generalized_fock_diis(
                initial_orbitals,
                overlap,
                spec,
                &options.gfdiis,
                &mut evaluate,
            )?;
            Ok(RoksSolverSolution {
                orbitals: solution.orbitals,
                evaluation: solution.evaluation,
                converged: solution.converged,
                iterations: solution.iterations,
                collapsed: false,
            })
        }
        RoksSolver::Bfgs => {
            let solution = minimize_energy_via_bfgs(
                initial_orbitals,
                overlap,
                spec,
                &options.bfgs,
                &mut evaluate,
            )?;
            Ok(RoksSolverSolution {
                orbitals: solution.orbitals,
                evaluation: solution.evaluation,
                converged: solution.converged,
                iterations: solution.iterations,
                collapsed: solution.collapsed,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::lowspin_roks::test_surrogate::{givens, SurrogateFunctional};

    fn identity_overlap(dimension: usize) -> Array2<f64> {
        Array2::<f64>::eye(dimension)
    }

    #[test]
    fn a_starved_engine_is_rescued_by_the_others() {
        // Starve the selected engine so it cannot converge, and check the chain
        // takes over and still reaches the known stationary point. Every engine
        // solves the same condition, so a rescue must not change the answer --
        // only which route got there.
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let overlap = identity_overlap(dimension);
        let start = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 1, 2, 0.15))
            .dot(&givens(dimension, 2, 3, -0.12));

        for starved in [RoksSolver::Sgm, RoksSolver::Gfdiis, RoksSolver::Bfgs] {
            let mut options = RoksSolverOptions {
                solver: starved,
                rescue: true,
                verbosity: 0,
                ..RoksSolverOptions::default()
            };
            // One iteration is not enough for any of them.
            options.sgm.max_iterations = 1;
            options.gfdiis.max_iterations = 1;
            options.bfgs.max_iterations = 1;

            // With every engine starved the rescue must fail honestly.
            let exhausted = solve(start.clone(), &overlap, &spec, &options, |c| {
                surrogate.evaluate(c)
            })
            .expect("a starved solve still returns a result");
            assert!(
                !exhausted.converged,
                "{starved:?}: nothing should converge in one iteration"
            );

            // Give the *other* engines room; the selected one stays starved.
            let mut rescued_options = options.clone();
            match starved {
                RoksSolver::Sgm => {
                    rescued_options.gfdiis.max_iterations = 200;
                    rescued_options.bfgs.max_iterations = 200;
                }
                RoksSolver::Gfdiis => {
                    rescued_options.sgm.max_iterations = 400;
                    rescued_options.bfgs.max_iterations = 200;
                }
                RoksSolver::Bfgs => {
                    rescued_options.sgm.max_iterations = 400;
                    rescued_options.gfdiis.max_iterations = 200;
                }
            }
            let rescued = solve(start.clone(), &overlap, &spec, &rescued_options, |c| {
                surrogate.evaluate(c)
            })
            .expect("the rescue runs");
            assert!(
                rescued.converged,
                "{starved:?}: the rescue chain failed to converge"
            );
            assert!(
                (rescued.evaluation.energy - (-0.5)).abs() < 1.0e-6,
                "{starved:?}: rescued to E={:.10}, expected -0.5",
                rescued.evaluation.energy
            );
        }
    }

    #[test]
    fn the_roks_rescue_can_be_switched_off() {
        // With the rescue off a starved engine must fail as it always did,
        // which is what anyone investigating that failure needs.
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let overlap = identity_overlap(dimension);
        let start = Array2::<f64>::eye(dimension).dot(&givens(dimension, 1, 2, 0.15));

        let mut options = RoksSolverOptions {
            solver: RoksSolver::Sgm,
            rescue: false,
            ..RoksSolverOptions::default()
        };
        options.sgm.max_iterations = 1;

        let solution = solve(start, &overlap, &spec, &options, |c| surrogate.evaluate(c))
            .expect("returns a result");
        assert!(
            !solution.converged,
            "with the rescue off a starved SGM must stay unconverged"
        );
    }

    #[test]
    fn every_solver_choice_reaches_the_same_known_stationary_point() {
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let overlap = identity_overlap(dimension);
        let start = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 1, 2, 0.15))
            .dot(&givens(dimension, 2, 3, -0.12));

        for solver in [RoksSolver::Sgm, RoksSolver::Gfdiis, RoksSolver::Bfgs] {
            let options = RoksSolverOptions {
                solver,
                ..RoksSolverOptions::default()
            };
            let solution = solve(start.clone(), &overlap, &spec, &options, |c| {
                surrogate.evaluate(c)
            })
            .unwrap_or_else(|error| panic!("{solver:?} failed: {error}"));
            assert!(solution.converged, "{solver:?} did not converge");
            assert!(
                !solution.collapsed,
                "{solver:?} reported a spurious collapse"
            );
            assert!(
                (solution.evaluation.energy - (-0.5)).abs() < 1.0e-6,
                "{solver:?} converged to E={:.10}, expected -0.5",
                solution.evaluation.energy
            );
        }
    }
}
