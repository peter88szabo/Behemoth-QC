//! Algorithm II: direct BFGS minimization of the ROKS energy itself.
//!
//! The implementation notes are explicit that this algorithm is *unsafe
//! alone*: an excited-state stationary point is generally a saddle of the
//! orbital energy, so plain minimization of `E` has no built-in barrier
//! against sliding downhill, through the saddle's negative-curvature
//! direction, onto the ground state. [`super::sgm`] and
//! [`super::generalized_fock_diis`] both sidestep that by targeting the
//! orbital *gradient* instead of the energy. This module targets the energy
//! directly, as the notes describe, but adds one honest safeguard: rather
//! than pretending to *prevent* collapse (not generally possible for a plain
//! descent method), it *detects* it, via an occupied-subspace overlap
//! diagnostic against the initial guess, and reports that explicitly instead
//! of silently returning a converged-looking but wrong state.
//!
//! # Why implement it at all
//!
//! Not for production -- [`super::generalized_fock_diis`] is already the fast
//! path and [`super::sgm`] the dependency-free reference. This solver's value
//! is as a *third*, algorithmically unrelated way of finding the same
//! stationary point (ordinary quasi-Newton descent, rather than
//! square-gradient minimization or a generalized-Fock eigenproblem), so
//! three-way agreement on a real molecule is a stronger correctness signal
//! than two.
//!
//! # BFGS on the orbital-rotation parameters
//!
//! The orbitals are parameterized exactly as in the other two solvers,
//! `C(kappa) = C_0 exp(-kappa)` restricted to the nonredundant pairs
//! ([`super::evaluator::rotation_from_step`]). The problem is small enough
//! (at most a few hundred nonredundant pairs for realistic basis sets) that a
//! dense inverse-Hessian approximation is used directly, updated by the
//! standard Sherman-Morrison BFGS formula
//!
//! ```text
//!   H_{k+1} = (I - rho s y^T) H_k (I - rho y s^T) + rho s s^T,   rho = 1 / (y^T s),
//! ```
//!
//! with `s` the accepted step and `y` the resulting gradient change. Two
//! standard safeguards keep this well-defined even near a saddle, where the
//! true Hessian has negative curvature:
//!
//! - **Curvature skip.** The update is applied only when `y^T s` is
//!   sufficiently positive; otherwise `H` is left unchanged for this step,
//!   which is the standard way to keep a BFGS inverse-Hessian approximation
//!   positive definite when the true curvature is not.
//! - **Descent fallback.** If the resulting BFGS direction is not itself a
//!   descent direction (`g . step >= 0`, which a not-quite-positive-definite
//!   `H` can produce), the step falls back to plain steepest descent for that
//!   iteration.
//!
//! Steps are accepted with a trust-region-and-Armijo test in the same shape
//! [`super::sgm`] uses for its own trust region: propose a step scaled to the
//! current trust radius, accept it only if it gives a sufficient decrease in
//! `E`, and grow or shrink the trust radius accordingly. This is *not* a
//! classical line search; it was chosen for consistency with the other two
//! solvers' iteration structure and because it naturally bounds how far the
//! `exp(-kappa)` parameterization is ever asked to extrapolate in one step.
//!
//! # Collapse detection
//!
//! At every iteration, the determinant of the overlap between the *current*
//! occupied (closed + open) orbital subspace and the *initial* one,
//! `det(C_0,occ^T S C_occ)`, is tracked. For an orthonormal subspace this lies
//! in `[-1, 1]`; a value near +-1 means the occupied subspace has barely
//! rotated away from the initial guess, while a small value means it has
//! rotated substantially -- exactly the signature of sliding toward an
//! unrelated (commonly the ground) state. If it drops below
//! [`BfgsOptions::minimum_occupied_subspace_overlap`], the run stops
//! immediately and reports [`BfgsSolution::collapsed`] rather than continuing
//! toward a wrong answer.

use anyhow::{bail, Context, Result};
use ndarray::{Array1, Array2, Axis};

use super::evaluator::{determinant, nonredundant_pairs, rotation_from_step, RoksEvaluation};
use super::spec::RoksStateSpec;

/// Tunable parameters for the direct-BFGS solver.
#[derive(Clone, Copy, Debug)]
pub struct BfgsOptions {
    pub max_iterations: usize,
    /// Convergence threshold on the largest nonredundant orbital-gradient
    /// component -- the same quantity SGM and GFDIIS converge, so all three
    /// solvers can be compared on equal terms.
    pub gradient_tolerance: f64,
    /// Initial trust radius on the infinity norm of an orbital-rotation step.
    pub initial_trust_radius: f64,
    /// Largest trust radius the solver will grow to.
    pub max_trust_radius: f64,
    /// Trust radius below which the solver gives up rather than grinding.
    /// Set lower than [`super::sgm::SgmOptions`]'s equivalent: on the O2
    /// physical test this needed to shrink to about `1e-9` (not `1e-6`)
    /// before enough steps were accepted to reach `gradient_tolerance` --
    /// near convergence, the true energy decrease along a shrinking trust
    /// region becomes small enough that the sufficient-decrease test needs
    /// a genuinely tiny step to still register above whatever noise floor
    /// the underlying grid/SCF evaluation has.
    pub min_trust_radius: f64,
    /// Armijo sufficient-decrease constant (`c1`). A proposed step is
    /// accepted only if it lowers the energy by at least this fraction of
    /// the directional derivative predicted at the current point.
    pub sufficient_decrease: f64,
    /// Relative curvature floor for the BFGS update: the update is skipped
    /// (not applied) unless `y^T s > curvature_floor * |s| * |y|`, which is
    /// what keeps the inverse-Hessian approximation positive definite when
    /// the true curvature is not (expected near a saddle).
    pub curvature_floor: f64,
    /// Collapse guard: the run stops and reports
    /// [`BfgsSolution::collapsed`] once `|det(C_0,occ^T S C_occ)|` drops
    /// below this threshold.
    pub minimum_occupied_subspace_overlap: f64,
}

impl Default for BfgsOptions {
    fn default() -> Self {
        // `max_iterations`/`gradient_tolerance` match the O2 validation's
        // settings, not a tighter first pass (150/1e-5): see the
        // `min_trust_radius` note above -- the same real-molecule numerical
        // floor applies to the gradient tolerance itself, so the tighter bar
        // is not reliably reachable outside the noise-free surrogate.
        Self {
            max_iterations: 200,
            gradient_tolerance: 5.0e-5,
            initial_trust_radius: 0.1,
            max_trust_radius: 0.5,
            min_trust_radius: 1.0e-9,
            sufficient_decrease: 1.0e-4,
            curvature_floor: 1.0e-8,
            minimum_occupied_subspace_overlap: 0.3,
        }
    }
}

/// One recorded BFGS iteration.
#[derive(Clone, Copy, Debug)]
pub struct BfgsIteration {
    pub iteration: usize,
    pub energy: f64,
    pub max_abs_gradient: f64,
    pub trust_radius: f64,
    /// `det(C_0,occ^T S C_occ)`; see the module-level collapse-detection
    /// discussion.
    pub occupied_subspace_overlap: f64,
}

/// Outcome of a direct-BFGS optimization.
#[derive(Clone, Debug)]
pub struct BfgsSolution {
    pub orbitals: Array2<f64>,
    pub evaluation: RoksEvaluation,
    /// True only if the gradient tolerance was met *and* no collapse was
    /// detected.
    pub converged: bool,
    /// True if the run was stopped early because the occupied subspace
    /// drifted past [`BfgsOptions::minimum_occupied_subspace_overlap`] --
    /// the expected failure mode this algorithm is not safe against on its
    /// own.
    pub collapsed: bool,
    pub iterations: usize,
    pub history: Vec<BfgsIteration>,
}

/// `det(reference_occ^T S current_occ)` for the leading `occupied_count`
/// columns of each orbital set -- the collapse-detection diagnostic.
fn occupied_subspace_overlap(
    orbitals: &Array2<f64>,
    reference_orbitals: &Array2<f64>,
    overlap: &Array2<f64>,
    occupied_count: usize,
) -> Result<f64> {
    let current_occupied = orbitals
        .slice(ndarray::s![.., 0..occupied_count])
        .to_owned();
    let reference_occupied = reference_orbitals
        .slice(ndarray::s![.., 0..occupied_count])
        .to_owned();
    let block = reference_occupied.t().dot(overlap).dot(&current_occupied);
    determinant(&block)
}

/// Outer product `a b^T` of two vectors, as a dense matrix.
fn outer(a: &Array1<f64>, b: &Array1<f64>) -> Array2<f64> {
    let (rows, cols) = (a.len(), b.len());
    Array2::from_shape_fn((rows, cols), |(i, j)| a[i] * b[j])
}

/// Minimizes the ROKS energy directly over orbital rotations via BFGS.
///
/// `evaluate` has the same contract as for SGM and GFDIIS: given orbitals, it
/// returns the ROKS energy, shell operators, and exact orbital gradient.
/// `overlap` is the fixed AO overlap matrix, needed only for the
/// collapse-detection diagnostic.
pub fn minimize_energy_via_bfgs<E>(
    initial_orbitals: Array2<f64>,
    overlap: &Array2<f64>,
    spec: &RoksStateSpec,
    options: &BfgsOptions,
    mut evaluate: E,
) -> Result<BfgsSolution>
where
    E: FnMut(&Array2<f64>) -> Result<RoksEvaluation>,
{
    if options.initial_trust_radius <= 0.0 {
        bail!("the BFGS trust radius must be positive");
    }
    let orbital_count = initial_orbitals.len_of(Axis(1));
    let pairs = nonredundant_pairs(spec, orbital_count);
    if pairs.is_empty() {
        bail!("this state has no nonredundant orbital rotations to optimize");
    }
    let dimension = pairs.len();
    let occupied_count = spec.closed + spec.open;

    let reference_orbitals = initial_orbitals.clone();
    let mut orbitals = initial_orbitals;
    let mut evaluation = evaluate(&orbitals).context("initial ROKS evaluation failed")?;
    let mut inverse_hessian = Array2::<f64>::eye(dimension);
    let mut trust_radius = options.initial_trust_radius;
    let mut history = Vec::new();
    let mut iterations = 0;
    let mut collapsed = false;

    for iteration in 0..options.max_iterations {
        iterations = iteration;
        let max_gradient = evaluation.max_abs_gradient();
        let subspace_overlap =
            occupied_subspace_overlap(&orbitals, &reference_orbitals, overlap, occupied_count)
                .context("occupied-subspace overlap diagnostic failed")?;
        history.push(BfgsIteration {
            iteration,
            energy: evaluation.energy,
            max_abs_gradient: max_gradient,
            trust_radius,
            occupied_subspace_overlap: subspace_overlap,
        });

        if subspace_overlap.abs() < options.minimum_occupied_subspace_overlap {
            collapsed = true;
            break;
        }
        if max_gradient < options.gradient_tolerance {
            return Ok(BfgsSolution {
                orbitals,
                evaluation,
                converged: true,
                collapsed: false,
                iterations: iteration,
                history,
            });
        }

        let gradient = Array1::from(evaluation.gradient_vector());
        let mut step = -inverse_hessian.dot(&gradient);
        // Descent fallback: a not-quite-positive-definite H (possible near a
        // saddle even with the curvature-skip guard on the *update*) can
        // still produce a non-descent direction. Steepest descent is always
        // a descent direction whenever the gradient itself is nonzero.
        if gradient.dot(&step) >= 0.0 {
            let norm = gradient.dot(&gradient).sqrt().max(f64::MIN_POSITIVE);
            step = gradient.mapv(|value| -value / norm);
        }

        let step_norm = step.iter().map(|value| value.abs()).fold(0.0, f64::max);
        if step_norm > trust_radius {
            step.mapv_inplace(|value| value * trust_radius / step_norm);
        }
        let directional_derivative = gradient.dot(&step);

        let step_vec = step.to_vec();
        let rotation = rotation_from_step(&step_vec, &pairs, orbital_count)?;
        let trial_orbitals = orbitals.dot(&rotation);
        let trial = evaluate(&trial_orbitals).context("trial BFGS evaluation failed")?;

        if trial.energy <= evaluation.energy + options.sufficient_decrease * directional_derivative
        {
            let new_gradient = Array1::from(trial.gradient_vector());
            let y = &new_gradient - &gradient;
            let s_dot_y = step.dot(&y);
            let curvature_ok = s_dot_y
                > options.curvature_floor
                    * step.dot(&step).sqrt()
                    * y.dot(&y).sqrt().max(f64::MIN_POSITIVE);
            if curvature_ok {
                let rho = 1.0 / s_dot_y;
                let identity = Array2::<f64>::eye(dimension);
                let left = &identity - &outer(&step, &y).mapv(|value| value * rho);
                let right = &identity - &outer(&y, &step).mapv(|value| value * rho);
                inverse_hessian = left.dot(&inverse_hessian).dot(&right)
                    + outer(&step, &step).mapv(|value| value * rho);
            }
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
    let converged = !collapsed && max_gradient < options.gradient_tolerance;
    Ok(BfgsSolution {
        orbitals,
        evaluation,
        converged,
        collapsed,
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

    fn identity_overlap(dimension: usize) -> Array2<f64> {
        Array2::<f64>::eye(dimension)
    }

    #[test]
    fn bfgs_converges_to_the_known_stationary_point_of_the_diagonal_surrogate() {
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let overlap = identity_overlap(dimension);
        let start = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 1, 2, 0.15))
            .dot(&givens(dimension, 2, 3, -0.12))
            .dot(&givens(dimension, 3, 4, 0.10));
        let options = BfgsOptions {
            max_iterations: 200,
            gradient_tolerance: 1.0e-7,
            ..BfgsOptions::default()
        };
        let solution =
            minimize_energy_via_bfgs(start, &overlap, &spec, &options, |c| surrogate.evaluate(c))
                .unwrap();
        assert!(
            solution.converged,
            "BFGS did not converge: max|g|={:.3e} collapsed={} after {} iterations",
            solution.evaluation.max_abs_gradient(),
            solution.collapsed,
            solution.iterations
        );
        assert!(!solution.collapsed);
        assert!(
            orthonormality_error(&solution.orbitals) < 1.0e-10,
            "orbitals drifted from orthonormality: {}",
            orthonormality_error(&solution.orbitals)
        );
        assert!(
            (solution.evaluation.energy - (-0.5)).abs() < 1.0e-8,
            "converged to E={:.10}, expected the exact stationary value -0.5",
            solution.evaluation.energy
        );
    }

    #[test]
    fn bfgs_and_sgm_agree_on_the_diagonal_surrogate_from_the_same_start() {
        use crate::correlation::dft::lowspin_roks::sgm::{minimize_square_gradient, SgmOptions};

        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let overlap = identity_overlap(dimension);
        let start = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 1, 2, 0.15))
            .dot(&givens(dimension, 2, 3, -0.12));

        let bfgs_solution = minimize_energy_via_bfgs(
            start.clone(),
            &overlap,
            &spec,
            &BfgsOptions {
                gradient_tolerance: 1.0e-7,
                ..BfgsOptions::default()
            },
            |c| surrogate.evaluate(c),
        )
        .unwrap();
        assert!(bfgs_solution.converged);

        let sgm_solution = minimize_square_gradient(
            start,
            &spec,
            &SgmOptions {
                gradient_tolerance: 1.0e-7,
                square_gradient_tolerance: 1.0e-13,
                ..SgmOptions::default()
            },
            |c| surrogate.evaluate(c),
        )
        .unwrap();
        assert!(sgm_solution.converged);

        assert!(
            (bfgs_solution.evaluation.energy - sgm_solution.evaluation.energy).abs() < 1.0e-8,
            "BFGS and SGM disagree: {:.10} vs {:.10}",
            bfgs_solution.evaluation.energy,
            sgm_solution.evaluation.energy
        );
    }

    #[test]
    fn bfgs_returns_immediately_when_already_stationary() {
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let overlap = identity_overlap(dimension);
        let start = Array2::<f64>::eye(dimension).dot(&givens(dimension, 2, 3, 0.1));
        let options = BfgsOptions {
            gradient_tolerance: 1.0e-7,
            ..BfgsOptions::default()
        };
        let first =
            minimize_energy_via_bfgs(start, &overlap, &spec, &options, |c| surrogate.evaluate(c))
                .unwrap();
        assert!(first.converged);

        let again =
            minimize_energy_via_bfgs(first.orbitals.clone(), &overlap, &spec, &options, |c| {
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
    fn occupied_subspace_overlap_is_one_at_the_reference_point() {
        let dimension = 6;
        let orbitals = Array2::<f64>::eye(dimension);
        let overlap = identity_overlap(dimension);
        let value = occupied_subspace_overlap(&orbitals, &orbitals, &overlap, 4).unwrap();
        assert!((value.abs() - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn a_nonpositive_trust_radius_is_rejected() {
        let spec = RoksStateSpec::new(1, 2, 0, true).unwrap();
        let orbitals = Array2::<f64>::eye(4);
        let overlap = identity_overlap(4);
        let result = minimize_energy_via_bfgs(
            orbitals,
            &overlap,
            &spec,
            &BfgsOptions {
                initial_trust_radius: 0.0,
                ..BfgsOptions::default()
            },
            |_| bail!("should not be called"),
        );
        assert!(result.is_err());
    }
}
