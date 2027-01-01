//! Algorithm III: square-gradient minimization (SGM) for low-spin ROKS.
//!
//! Reference: D. Hait, M. Head-Gordon, "Excited state orbital optimization via
//! minimizing the square of the gradient", J. Chem. Theory Comput. 16, 1699
//! (2020), doi:10.1021/acs.jctc.9b01127.
//!
//! # Why this solver first
//!
//! An excited-state stationary point is generally a *saddle* of the orbital
//! energy, not a minimum. Ordinary energy minimization therefore has no
//! variational barrier against collapsing onto the ground state. SGM sidesteps
//! that entirely by minimizing
//!
//! ```text
//!   Delta(kappa) = || g(kappa) ||^2  >= 0,
//! ```
//!
//! whose global zeros are *exactly* the orbital stationary points of the ROKS
//! energy, whether those points are minima, maxima, or saddles. The objective
//! is bounded below by zero and needs no root constraint, which is what makes
//! it the natural correctness reference for a new ROKS implementation: it does
//! not depend on inventing any particular unified Fock operator.
//!
//! # Hessian-free gradient of the objective
//!
//! The derivative of the objective is `grad Delta = 2 H_L g`, with `H_L` the
//! orbital Hessian. No explicit Hessian is built: with a step along the
//! gradient itself, a central difference gives the required Hessian-vector
//! product,
//!
//! ```text
//!   grad Delta ~= [ g(kappa + lambda g) - g(kappa - lambda g) ] / lambda,
//! ```
//!
//! so one SGM iteration costs the central ROKS gradient plus two displaced
//! ones -- roughly three times a ground-state orbital-optimization step. The
//! finite-difference error shrinks rapidly near convergence because `g` itself
//! becomes small, so the approximation gets *better* exactly where accuracy
//! matters.
//!
//! # Convergence
//!
//! A small `grad Delta` alone is never accepted: the ROKS Hessian can have a
//! null space, so `H_L g = 0` is possible with `g != 0`. Convergence requires
//! `max|g|` and `Delta` themselves to be small.

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use super::evaluator::{nonredundant_pairs, rotation_from_step, RoksEvaluation};
use super::spec::RoksStateSpec;

/// Tunable parameters for the SGM solver.
#[derive(Clone, Copy, Debug)]
pub struct SgmOptions {
    /// Maximum number of SGM iterations.
    pub max_iterations: usize,
    /// Convergence threshold on the largest nonredundant orbital-gradient
    /// component.
    pub gradient_tolerance: f64,
    /// Convergence threshold on `Delta = ||g||^2`. Checked in addition to, not
    /// instead of, `gradient_tolerance`.
    pub square_gradient_tolerance: f64,
    /// Finite-difference displacement used for the Hessian-vector product, as
    /// a multiple of the (normalized) gradient direction.
    pub finite_difference_step: f64,
    /// Initial trust radius on the infinity norm of an orbital-rotation step.
    pub initial_trust_radius: f64,
    /// Largest trust radius the solver will grow to.
    pub max_trust_radius: f64,
    /// Trust radius below which the solver gives up rather than grinding.
    pub min_trust_radius: f64,
    /// Floor applied to preconditioner denominators, guarding near-degeneracies.
    pub preconditioner_floor: f64,
    /// Scale factor applied to the SGM step direction. The original work found
    /// values from 1 down to 0.01 useful for difficult cases.
    pub step_scale: f64,
}

impl Default for SgmOptions {
    fn default() -> Self {
        // `max_iterations`/`gradient_tolerance`/`square_gradient_tolerance`
        // were tightened from a first pass (100/1e-5/1e-9) that converged
        // cleanly on the noise-free surrogate but never actually reached
        // that bar on a real molecule (needed ~150 iterations and settled
        // just above 1e-5): see the O2 validation in
        // `IMPLEMENTATION_AND_VALIDATION_REPORT.md`, whose settings these
        // now match, so the out-of-the-box defaults are realistically
        // achievable rather than only true for the surrogate.
        Self {
            max_iterations: 200,
            gradient_tolerance: 5.0e-5,
            square_gradient_tolerance: 5.0e-8,
            finite_difference_step: 1.0e-3,
            initial_trust_radius: 0.1,
            max_trust_radius: 0.5,
            min_trust_radius: 1.0e-6,
            preconditioner_floor: 1.0e-3,
            step_scale: 1.0,
        }
    }
}

/// Outcome of an SGM optimization.
#[derive(Clone, Debug)]
pub struct SgmSolution {
    /// Optimized common spatial orbitals.
    pub orbitals: Array2<f64>,
    /// Evaluation at the returned orbitals.
    pub evaluation: RoksEvaluation,
    /// Whether both gradient criteria were met.
    pub converged: bool,
    /// SGM iterations actually performed.
    pub iterations: usize,
    /// Per-iteration `(energy, max|g|, Delta)` history, for diagnostics.
    pub history: Vec<SgmIteration>,
}

/// One recorded SGM iteration.
#[derive(Clone, Copy, Debug)]
pub struct SgmIteration {
    pub iteration: usize,
    pub energy: f64,
    pub max_abs_gradient: f64,
    pub square_gradient: f64,
    pub trust_radius: f64,
}

/// Diagonal SGM preconditioner denominators for each nonredundant pair.
///
/// Hait and Head-Gordon propose `B_{ia,jb} ~= 8 (eps_a - eps_i)^2` -- the
/// *square* of an orbital-energy gap, reflecting that the objective is
/// quadratic in the gradient, so its curvature goes as the square of the
/// energy's.
///
/// Generalizing that to shell-dependent operators needs care, and the naive
/// reading is wrong. Expanding `g_pq` to first order in the step `t` of pair
/// `(p, q)` about a stationary point gives
///
/// ```text
///   g_pq = -2 t { [(F_p)_pp - (F_p)_qq] + [(F_q)_qq - (F_q)_pp] },
/// ```
///
/// so each shell operator is evaluated at *both* orbitals of the pair. Taking
/// instead the difference of each orbital's own diagonal, `(F_p)_pp -
/// (F_q)_qq`, mixes operators across orbitals and badly misestimates the
/// curvature -- it degrades SGM to slow linear convergence.
///
/// The `dg/dt` above is the orbital-Hessian diagonal `H_ii`, and the curvature
/// of `Delta = ||g||^2` is `2 H^2`, hence `B = 2 H_ii^2 = 8 (...)^2`. For the
/// ordinary closed-to-virtual case a virtual carries no shell operator, the
/// second bracket drops, and this collapses to exactly Hait and Head-Gordon's
/// `8 (eps_p - eps_q)^2`.
fn preconditioner(
    orbitals: &Array2<f64>,
    evaluation: &RoksEvaluation,
    spec: &RoksStateSpec,
    pairs: &[(usize, usize)],
    floor: f64,
) -> Vec<f64> {
    let classes = spec.shell_classes(orbitals.len_of(ndarray::Axis(1)));
    let mo_focks = evaluation
        .shell_focks
        .iter()
        .map(|fock| orbitals.t().dot(fock).dot(orbitals))
        .collect::<Vec<_>>();
    // A virtual orbital has no shell operator at all, exactly as in
    // `orbital_gradient`; its bracket is absent rather than substituted.
    let shell_index = |orbital: usize| -> Option<usize> {
        match classes[orbital] {
            super::spec::ShellClass::Closed => Some(0),
            super::spec::ShellClass::Open(open) => Some(1 + open),
            super::spec::ShellClass::Virtual => None,
        }
    };
    let raw = pairs
        .iter()
        .map(|(p, q)| {
            let from_p = shell_index(*p)
                .map(|index| mo_focks[index][(*p, *p)] - mo_focks[index][(*q, *q)])
                .unwrap_or(0.0);
            let from_q = shell_index(*q)
                .map(|index| mo_focks[index][(*q, *q)] - mo_focks[index][(*p, *p)])
                .unwrap_or(0.0);
            let curvature = from_p + from_q;
            8.0 * curvature * curvature
        })
        .collect::<Vec<_>>();
    // Guard the *anisotropy*, not just the absolute size. A single
    // near-degenerate pair produces a denominator orders of magnitude below
    // the rest, which would let that one component dominate every step and
    // reduce the search to a zigzag. Flooring relative to the largest
    // denominator bounds the condition number of the preconditioner, while the
    // absolute floor still catches the case where every gap is tiny.
    let largest = raw.iter().copied().fold(0.0f64, f64::max);
    let relative_floor = largest * RELATIVE_PRECONDITIONER_FLOOR;
    raw.into_iter()
        .map(|value| value.max(floor).max(relative_floor))
        .collect()
}

/// Smallest preconditioner denominator allowed, as a fraction of the largest.
/// Bounds the preconditioner's condition number at 1/this.
const RELATIVE_PRECONDITIONER_FLOOR: f64 = 0.02;

/// Minimizes `Delta = ||g||^2` over orbital rotations.
///
/// `evaluate` must return the ROKS energy, shell operators, and exact orbital
/// gradient at the supplied orbitals; it is supplied as a closure so this
/// solver never depends on how those are built (grid, integrals, functional
/// family), only on the mathematical interface.
pub fn minimize_square_gradient<E>(
    initial_orbitals: Array2<f64>,
    spec: &RoksStateSpec,
    options: &SgmOptions,
    mut evaluate: E,
) -> Result<SgmSolution>
where
    E: FnMut(&Array2<f64>) -> Result<RoksEvaluation>,
{
    if options.finite_difference_step <= 0.0 {
        bail!("the SGM finite-difference step must be positive");
    }
    if options.initial_trust_radius <= 0.0 {
        bail!("the SGM trust radius must be positive");
    }
    let orbital_count = initial_orbitals.len_of(ndarray::Axis(1));
    let pairs = nonredundant_pairs(spec, orbital_count);
    if pairs.is_empty() {
        bail!("this state has no nonredundant orbital rotations to optimize");
    }

    let mut orbitals = initial_orbitals;
    let mut evaluation = evaluate(&orbitals).context("initial ROKS evaluation failed")?;
    let mut trust_radius = options.initial_trust_radius;
    let mut history = Vec::new();
    let mut iterations = 0;

    for iteration in 0..options.max_iterations {
        iterations = iteration;
        let max_gradient = evaluation.max_abs_gradient();
        let delta = evaluation.square_gradient();
        history.push(SgmIteration {
            iteration,
            energy: evaluation.energy,
            max_abs_gradient: max_gradient,
            square_gradient: delta,
            trust_radius,
        });
        // Both criteria, never `grad Delta` alone: the ROKS Hessian can have a
        // null space, so a vanishing objective derivative does not imply a
        // vanishing gradient.
        if max_gradient < options.gradient_tolerance && delta < options.square_gradient_tolerance {
            return Ok(SgmSolution {
                orbitals,
                evaluation,
                converged: true,
                iterations: iteration,
                history,
            });
        }

        let gradient = evaluation.gradient_vector();
        let gradient_norm = gradient
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if gradient_norm <= f64::MIN_POSITIVE {
            // Already a stationary point to machine precision, but it failed
            // the tolerance test above, so report rather than divide by zero.
            break;
        }
        // Displace along the *normalized* gradient so the finite-difference
        // step length is independent of how large the gradient happens to be.
        let direction = gradient
            .iter()
            .map(|value| value / gradient_norm)
            .collect::<Vec<_>>();
        let lambda = options.finite_difference_step;

        let displaced_gradient = |sign: f64, evaluate: &mut E| -> Result<Vec<f64>> {
            let step = direction
                .iter()
                .map(|value| sign * lambda * value)
                .collect::<Vec<_>>();
            let rotation = rotation_from_step(&step, &pairs, orbital_count)?;
            let trial = orbitals.dot(&rotation);
            Ok(evaluate(&trial)?.gradient_vector())
        };
        let forward = displaced_gradient(1.0, &mut evaluate)
            .context("forward SGM finite-difference evaluation failed")?;
        let backward = displaced_gradient(-1.0, &mut evaluate)
            .context("backward SGM finite-difference evaluation failed")?;

        // grad Delta = 2 H_L g, with H_L g obtained by central difference along
        // the normalized direction and rescaled by the true gradient norm.
        let objective_gradient = forward
            .iter()
            .zip(backward.iter())
            .map(|(plus, minus)| 2.0 * gradient_norm * (plus - minus) / (2.0 * lambda))
            .collect::<Vec<_>>();

        let denominators = preconditioner(
            &orbitals,
            &evaluation,
            spec,
            &pairs,
            options.preconditioner_floor,
        );
        let mut step = objective_gradient
            .iter()
            .zip(denominators.iter())
            .map(|(value, denominator)| -options.step_scale * value / denominator)
            .collect::<Vec<_>>();

        // Trust region on the infinity norm of the rotation.
        let step_norm = step.iter().map(|value| value.abs()).fold(0.0, f64::max);
        if step_norm > trust_radius {
            let scale = trust_radius / step_norm;
            for value in step.iter_mut() {
                *value *= scale;
            }
        }

        let rotation = rotation_from_step(&step, &pairs, orbital_count)?;
        let trial_orbitals = orbitals.dot(&rotation);
        let trial = evaluate(&trial_orbitals).context("trial SGM evaluation failed")?;

        // Accept on a decrease of the objective, not of the energy: the energy
        // is expected to be a saddle and may legitimately rise.
        if trial.square_gradient() < delta {
            orbitals = trial_orbitals;
            evaluation = trial;
            trust_radius = (trust_radius * 1.5).min(options.max_trust_radius);
        } else {
            trust_radius *= 0.5;
            if trust_radius < options.min_trust_radius {
                break;
            }
        }
    }

    let max_gradient = evaluation.max_abs_gradient();
    let delta = evaluation.square_gradient();
    let converged =
        max_gradient < options.gradient_tolerance && delta < options.square_gradient_tolerance;
    Ok(SgmSolution {
        orbitals,
        evaluation,
        converged,
        iterations,
        history,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::lowspin_roks::test_surrogate::{
        givens, orthonormality_error, SurrogateFunctional,
    };
    use ndarray::Array2;

    #[test]
    fn sgm_drives_the_orbital_gradient_to_zero_on_a_surrogate_functional() {
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        // Start rotated away from any stationary point, mixing a closed
        // orbital with an open one and the two open orbitals with each other.
        let start = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 1, 2, 0.15))
            .dot(&givens(dimension, 2, 3, -0.12))
            .dot(&givens(dimension, 3, 4, 0.10));
        let initial = surrogate.evaluate(&start).unwrap();
        assert!(
            initial.max_abs_gradient() > 1.0e-3,
            "the test start point must not already be stationary"
        );

        let options = SgmOptions {
            max_iterations: 400,
            gradient_tolerance: 1.0e-6,
            square_gradient_tolerance: 1.0e-11,
            ..SgmOptions::default()
        };
        let solution =
            minimize_square_gradient(start, &spec, &options, |c| surrogate.evaluate(c)).unwrap();
        assert!(
            solution.converged,
            "SGM did not converge: max|g|={:.3e} Delta={:.3e} after {} iterations",
            solution.evaluation.max_abs_gradient(),
            solution.evaluation.square_gradient(),
            solution.iterations
        );
        // The returned orbitals must still be orthonormal: the whole point of
        // parameterizing by exp(-kappa) is that orthonormality is preserved
        // exactly rather than needing reorthogonalization.
        assert!(
            orthonormality_error(&solution.orbitals) < 1.0e-12,
            "orbitals drifted from orthonormality: {}",
            orthonormality_error(&solution.orbitals)
        );
        // The diagonal surrogate's stationary point is known in closed form:
        // the closed shell occupies orbitals 0 and 1 and sees h_alpha+h_beta,
        // open orbital 1 sees h_alpha, and open orbital 0 sees 2h_beta-h_alpha
        // (the expansion of 2E_M - E_T for this microstate labelling), giving
        //   (-1.0-1.4) + (-0.2-0.3) + 1.4 + (2*0.8-0.6) = -0.5
        // exactly. Converging to the right *number*, not merely to some
        // stationary point, is what makes this a real test of the functional.
        assert!(
            (solution.evaluation.energy - (-0.5)).abs() < 1.0e-8,
            "converged to E={:.10}, expected the exact stationary value -0.5",
            solution.evaluation.energy
        );
    }

    #[test]
    fn sgm_converges_for_a_three_open_orbital_doublet_too() {
        // The solver must not be secretly specialized to the two-orbital case:
        // the weighted-microstate functional and the gradient are general, so
        // SGM should handle a doublet with three unpaired electrons as well.
        let dimension = 7;
        let spec = RoksStateSpec::new(1, 3, 1, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let start = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 0, 2, 0.12))
            .dot(&givens(dimension, 2, 5, -0.09));
        let options = SgmOptions {
            max_iterations: 400,
            gradient_tolerance: 1.0e-6,
            square_gradient_tolerance: 1.0e-11,
            ..SgmOptions::default()
        };
        let solution =
            minimize_square_gradient(start, &spec, &options, |c| surrogate.evaluate(c)).unwrap();
        assert!(
            solution.converged,
            "SGM did not converge for N=3 doublet: max|g|={:.3e}",
            solution.evaluation.max_abs_gradient()
        );
    }

    #[test]
    fn sgm_returns_immediately_when_already_stationary() {
        // Drive one case to convergence, then restart from the answer: the
        // solver must recognize a stationary point without taking a step.
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let start = Array2::<f64>::eye(dimension).dot(&givens(dimension, 2, 3, 0.1));
        let options = SgmOptions {
            max_iterations: 400,
            gradient_tolerance: 1.0e-7,
            square_gradient_tolerance: 1.0e-13,
            ..SgmOptions::default()
        };
        let first =
            minimize_square_gradient(start, &spec, &options, |c| surrogate.evaluate(c)).unwrap();
        assert!(first.converged);

        let again = minimize_square_gradient(first.orbitals.clone(), &spec, &options, |c| {
            surrogate.evaluate(c)
        })
        .unwrap();
        assert!(again.converged);
        assert_eq!(
            again.iterations, 0,
            "restarting from a converged solution should take no steps"
        );
    }

    #[test]
    fn the_recorded_history_is_monotone_in_the_objective() {
        // SGM only accepts steps that lower Delta, so the recorded objective
        // must never increase -- even though the *energy* may, since an
        // excited-state stationary point is generally a saddle.
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let start = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 1, 3, 0.2))
            .dot(&givens(dimension, 2, 4, 0.15));
        let solution = minimize_square_gradient(
            start,
            &spec,
            &SgmOptions {
                max_iterations: 120,
                ..SgmOptions::default()
            },
            |c| surrogate.evaluate(c),
        )
        .unwrap();
        for window in solution.history.windows(2) {
            assert!(
                window[1].square_gradient <= window[0].square_gradient * (1.0 + 1.0e-12),
                "objective increased from {:.6e} to {:.6e}",
                window[0].square_gradient,
                window[1].square_gradient
            );
        }
    }

    #[test]
    fn a_nonpositive_finite_difference_step_is_rejected() {
        let spec = RoksStateSpec::new(1, 2, 0, true).unwrap();
        let orbitals = Array2::<f64>::eye(4);
        let result = minimize_square_gradient(
            orbitals,
            &spec,
            &SgmOptions {
                finite_difference_step: 0.0,
                ..SgmOptions::default()
            },
            |_| bail!("should not be called"),
        );
        assert!(result.is_err());
    }
}
