//! Stratmann's paired solver for TDDFT without the Tamm-Dancoff
//! approximation.
//!
//! R. E. Stratmann, G. E. Scuseria and M. J. Frisch, *J. Chem. Phys.* **109**,
//! 8218 (1998), section II D.
//!
//! # What it solves
//!
//! Dropping the Tamm-Dancoff approximation gives the paired, non-Hermitian
//! eigenvalue problem
//!
//! ```text
//! (A+B) |X+Y> = omega |X-Y>
//! (A-B) |X-Y> = omega |X+Y>
//! ```
//!
//! Solving that directly as a general non-Hermitian problem -- which earlier
//! iterative schemes did -- converges slowly and lets the reduced eigenvalues
//! drift complex through rounding. Stratmann instead keeps `(A+B)` and
//! `(A-B)` separate, projects each into the trial subspace, and combines them
//! **inside** the small space where the arithmetic is cheap and stable:
//!
//! ```text
//! M+ = b^T (A+B) b        M- = b^T (A-B) b
//! H  = M-^(1/2) M+ M-^(1/2)        H T = omega^2 T
//! ```
//!
//! `H` is symmetric, so the reduced problem is an ordinary symmetric
//! eigenproblem with real, positive eigenvalues `omega^2`. The paper notes
//! that this Hermitian route is what its authors prefer in practice over the
//! non-Hermitian reduced product `M- M+`, and reports (its Table I) both
//! monotonic convergence and fewer iterations than Olsen's algorithm.
//!
//! The subspace vectors come back out as
//!
//! ```text
//! |R> = omega^(-1/2) b M-^(1/2) T  ->  |X+Y>
//! |L> = omega^(+1/2) b M-^(-1/2) T ->  |X-Y>
//! ```
//!
//! # Cost
//!
//! Only `(A+B) b` and `(A-B) b` are ever needed, and both come from one call
//! to [`CoupledOperator::apply_block`] per new trial vector. Once a product
//! has been formed it is kept, so the expensive work happens exactly once per
//! expansion vector and every later iteration reuses it.
//!
//! # Stability
//!
//! `M-` must be positive definite for its square root to exist. That is the
//! standard RPA stability condition: `A-B` loses positive-definiteness
//! exactly when the reference determinant is not a minimum. A failure here is
//! therefore diagnostic rather than numerical, and is reported as such.

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array1, Array2, Axis};

use super::coupled_operator::CoupledOperator;
use crate::numeric::linalg::{Backend, LinAlg};

/// Controls for the paired solver.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StratmannOptions {
    /// Convergence threshold on the largest residual norm.
    pub tolerance: f64,
    pub maximum_iterations: usize,
    /// Trial vectors per requested root in the starting subspace.
    pub guesses_per_root: usize,
    /// Rebuild the subspace from the current best vectors once it exceeds
    /// this multiple of the root count.
    pub maximum_subspace_per_root: usize,
}

impl Default for StratmannOptions {
    fn default() -> Self {
        Self {
            tolerance: 1.0e-6,
            maximum_iterations: 100,
            guesses_per_root: 2,
            maximum_subspace_per_root: 20,
        }
    }
}

/// Converged roots of the coupled problem.
pub(crate) struct CoupledSolution {
    pub excitation_energies: Vec<f64>,
    /// `|X+Y>` for each root, one column per root.
    pub x_plus_y: Array2<f64>,
    /// `|X-Y>` for each root.
    pub x_minus_y: Array2<f64>,
    pub iterations: usize,
    pub maximum_residual: f64,
    /// Smallest eigenvalue seen in `b^T (A-B) b`, the stability diagnostic.
    pub minimum_a_minus_b: f64,
}

/// Symmetric square root and inverse square root of a small symmetric
/// positive-definite matrix.
fn symmetric_roots(
    linalg: &LinAlg,
    matrix: &Array2<f64>,
    floor: f64,
) -> Result<(Array2<f64>, Array2<f64>, f64)> {
    let symmetric = (matrix + &matrix.t()) * 0.5;
    let (eigenvalues, vectors) = linalg
        .eigh(&symmetric)
        .context("failed to diagonalise the reduced (A-B) matrix")?;
    let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    if smallest <= floor {
        bail!(
            "the reduced (A-B) matrix is not positive definite (smallest eigenvalue {smallest:.3e}); \
             the reference determinant is not a stable minimum, so the coupled response equations \
             have no real solution. Check the SCF for an instability, or use TDA"
        );
    }
    let mut root = vectors.clone();
    let mut inverse_root = vectors.clone();
    for (column, &eigenvalue) in eigenvalues.iter().enumerate() {
        let scale = eigenvalue.sqrt();
        root.column_mut(column).map_inplace(|value| *value *= scale);
        inverse_root
            .column_mut(column)
            .map_inplace(|value| *value /= scale);
    }
    Ok((
        root.dot(&vectors.t()),
        inverse_root.dot(&vectors.t()),
        smallest,
    ))
}

/// Orthonormalise candidates, retaining independent directions up to the
/// subspace limit. A pair of left and right residuals can supply only one
/// new direction. Count actual additions, including in the last free slot.
/// Normalise before projection so the dependence test is relative to the
/// direction length even for a small preconditioned residual.
fn append_orthonormal(
    basis: &mut Vec<Array1<f64>>,
    candidates: Vec<Array1<f64>>,
    floor: f64,
    limit: usize,
) -> usize {
    let mut added = 0;
    for mut candidate in candidates {
        if basis.len() >= limit {
            break;
        }
        let initial_norm=candidate.dot(&candidate).sqrt();
        if !initial_norm.is_finite() || initial_norm==0.0 {continue;}
        candidate.map_inplace(|value| *value/=initial_norm);
        for existing in basis.iter() {
            let overlap = candidate.dot(existing);
            candidate.scaled_add(-overlap, existing);
        }
        // Twice, because one pass loses orthogonality when the candidate is
        // nearly inside the existing span.
        for existing in basis.iter() {
            let overlap = candidate.dot(existing);
            candidate.scaled_add(-overlap, existing);
        }
        let norm = candidate.dot(&candidate).sqrt();
        if norm > floor {
            candidate.map_inplace(|value| *value /= norm);
            basis.push(candidate);
            added += 1;
        }
    }
    added
}

/// Solves the coupled response equations for the lowest `roots` excitations.
pub(crate) fn solve_stratmann(
    operator: &dyn CoupledOperator,
    roots: usize,
    options: &StratmannOptions,
) -> Result<CoupledSolution> {
    solve_stratmann_from(operator, roots, options, None)
}

/// [`solve_stratmann`] with start vectors: the columns of `guess` (for
/// example the extrapolated `X+Y` and `X-Y` of the previous MD steps,
/// `guess_extrapolation.rs`) open the subspace, orthonormalised, and the
/// unit vectors of the smallest gaps fill it to its usual size.
pub(crate) fn solve_stratmann_from(
    operator: &dyn CoupledOperator,
    roots: usize,
    options: &StratmannOptions,
    guess: Option<&Array2<f64>>,
) -> Result<CoupledSolution> {
    solve_stratmann_with_filter(operator, roots, options, guess, |_| Ok(()))
}

/// Solve with an optional transformation of new Davidson directions after
/// the usual gap division and before orthogonalization. The transformation
/// sees a block of trial vectors only. It never changes the Hamiltonian,
/// Ritz energies (hartree), residual test or restart policy. Production
/// callers use the identity. This also lets diagnostics compare trial-space
/// preconditioners without duplicating the paired eigensolver.
pub(super) fn solve_stratmann_with_filter(
    operator: &dyn CoupledOperator,
    roots: usize,
    options: &StratmannOptions,
    guess: Option<&Array2<f64>>,
    mut filter: impl FnMut(&mut [Array1<f64>]) -> Result<()>,
) -> Result<CoupledSolution> {
    let dimension = operator.dimension();
    ensure!(roots > 0, "the coupled solver needs at least one root");
    ensure!(
        roots <= dimension,
        "{roots} roots requested but the response space has dimension {dimension}"
    );
    ensure!(
        options.tolerance.is_finite() && options.tolerance > 0.0,
        "the coupled solver tolerance must be positive and finite"
    );
    ensure!(
        options.maximum_iterations > 0,
        "the coupled solver needs at least one iteration"
    );
    let linalg = LinAlg::new(Backend::Auto)?;
    let gaps = operator.gaps().clone();

    // Start from the unit vectors of the smallest orbital-energy gaps: for a
    // weakly correlated reference those dominate the lowest excitations.
    let mut order: Vec<usize> = (0..dimension).collect();
    order.sort_by(|&a, &b| gaps[a].total_cmp(&gaps[b]));
    let start = roots.saturating_mul(options.guesses_per_root).min(dimension).max(roots);
    let maximum_subspace = roots.saturating_mul(options.maximum_subspace_per_root)
        .min(dimension)
        .max(start);
    let mut basis: Vec<Array1<f64>> = Vec::with_capacity(start);
    if let Some(guess) = guess {
        ensure!(guess.nrows() == dimension, "start vectors of length {} for a response space of {dimension}", guess.nrows());
        let candidates: Vec<Array1<f64>> = guess.columns().into_iter().map(|column| column.to_owned()).collect();
        append_orthonormal(&mut basis, candidates, 1.0e-8, maximum_subspace);
    }
    for &index in order.iter() {
        if basis.len() >= start {
            break;
        }
        let mut vector = Array1::zeros(dimension);
        vector[index] = 1.0;
        append_orthonormal(&mut basis, vec![vector], 1.0e-8, start);
    }

    // Products, kept in step with `basis` so the expensive work is never
    // repeated for a vector already in the subspace.
    let mut plus: Vec<Array1<f64>> = Vec::with_capacity(start);
    let mut minus: Vec<Array1<f64>> = Vec::with_capacity(start);
    let mut applied = 0usize;

    let mut minimum_a_minus_b = f64::INFINITY;
    let mut maximum_residual = f64::INFINITY;

    for iteration in 1..=options.maximum_iterations {
        // Products for whichever vectors are new this round.
        if basis.len() > applied {
            let fresh = basis.len() - applied;
            let mut block = Array2::zeros((dimension, fresh));
            for (column, vector) in basis[applied..].iter().enumerate() {
                block.column_mut(column).assign(vector);
            }
            let products = operator.apply_block(&block)?;
            for column in 0..fresh {
                plus.push(products.plus.index_axis(Axis(1), column).to_owned());
                minus.push(products.minus.index_axis(Axis(1), column).to_owned());
            }
            applied = basis.len();
        }
        let size = basis.len();

        // Reduced matrices.
        let mut reduced_plus = Array2::zeros((size, size));
        let mut reduced_minus = Array2::zeros((size, size));
        for i in 0..size {
            for j in 0..size {
                reduced_plus[(i, j)] = basis[i].dot(&plus[j]);
                reduced_minus[(i, j)] = basis[i].dot(&minus[j]);
            }
        }

        let (root_minus, inverse_root_minus, smallest) =
            symmetric_roots(&linalg, &reduced_minus, 1.0e-10)?;
        minimum_a_minus_b = minimum_a_minus_b.min(smallest);

        // H = M-^(1/2) M+ M-^(1/2), symmetric with eigenvalues omega^2.
        let hermitian = root_minus.dot(&reduced_plus).dot(&root_minus);
        let hermitian = (&hermitian + &hermitian.t()) * 0.5;
        let (squares, reduced_vectors) = linalg
            .eigh(&hermitian)
            .context("failed to diagonalise the reduced coupled matrix")?;

        let wanted = roots.min(size);
        let mut energies = Vec::with_capacity(wanted);
        let mut right = Array2::zeros((dimension, wanted));
        let mut left = Array2::zeros((dimension, wanted));
        let mut plus_right = Array2::zeros((dimension, wanted));
        let mut minus_left = Array2::zeros((dimension, wanted));

        for root in 0..wanted {
            let square = squares[root];
            ensure!(
                square > 0.0,
                "the coupled response produced a non-positive omega^2 ({square:.3e}); the reference \
                 is unstable"
            );
            let omega = square.sqrt();
            energies.push(omega);
            let t = reduced_vectors.index_axis(Axis(1), root).to_owned();
            // |R> -> |X+Y>, |L> -> |X-Y>.
            let right_reduced = root_minus.dot(&t) / omega.sqrt();
            let left_reduced = inverse_root_minus.dot(&t) * omega.sqrt();
            for i in 0..size {
                right
                    .column_mut(root)
                    .scaled_add(right_reduced[i], &basis[i]);
                left.column_mut(root).scaled_add(left_reduced[i], &basis[i]);
                plus_right
                    .column_mut(root)
                    .scaled_add(right_reduced[i], &plus[i]);
                minus_left
                    .column_mut(root)
                    .scaled_add(left_reduced[i], &minus[i]);
            }
        }

        // Residuals, Stratmann Eqs. (27) and (28).
        let mut residuals = Vec::new();
        maximum_residual = 0.0;
        for root in 0..wanted {
            let omega = energies[root];
            let residual_left = &plus_right.column(root) - &(&left.column(root) * omega);
            let residual_right = &minus_left.column(root) - &(&right.column(root) * omega);
            for residual in [residual_left, residual_right] {
                let norm = residual.dot(&residual).sqrt();
                ensure!(norm.is_finite(), "non-finite coupled response residual");
                maximum_residual = maximum_residual.max(norm);
                if norm > options.tolerance {
                    // Davidson preconditioning with the diagonal approximation
                    // D_i = eps_a - eps_i, Stratmann Eq. (29).
                    let mut corrected = residual;
                    for i in 0..dimension {
                        let denominator = omega - gaps[i];
                        corrected[i] /= if denominator.abs() > 1.0e-8 {
                            denominator
                        } else {
                            1.0e-8_f64.copysign(denominator)
                        };
                    }
                    residuals.push(corrected);
                }
            }
        }

        let solution = || CoupledSolution {
            excitation_energies: energies.clone(),
            x_plus_y: right.clone(),
            x_minus_y: left.clone(),
            iterations: iteration,
            maximum_residual,
            minimum_a_minus_b,
        };
        if maximum_residual <= options.tolerance {
            return Ok(solution());
        }

        // Never collapse on the raw number of residuals. In a three-pair
        // problem with two guesses, both residuals can point along the last
        // basis direction. Restarting before adding it repeats the same
        // projected problem forever. Collapse only a full, truncated space.
        if basis.len() == maximum_subspace && maximum_subspace < dimension {
            ensure!(
                maximum_subspace > wanted,
                "coupled solver needs room beyond the requested roots to expand its subspace"
            );
            let mut collapsed = Vec::new();
            // Keep each right Ritz vector first, then independent left
            // vectors while reserving one slot for a new residual direction.
            let candidates = right.columns().into_iter()
                .chain(left.columns())
                .map(|column| column.to_owned())
                .collect();
            append_orthonormal(&mut collapsed, candidates, 1.0e-8, maximum_subspace - 1);
            basis = collapsed;
            plus.clear();
            minus.clear();
            applied = 0;
        }

        filter(&mut residuals)?;
        let added = append_orthonormal(&mut basis, residuals, 1.0e-8, maximum_subspace);
        if added == 0 {
            // Stagnation is not convergence. In particular, do not silently
            // replace a user's 1e-10 residual target by an absolute 1e-6 floor.
            // This matters for transition vectors and derivative consumers
            // even when excitation energies already appear stationary.
            bail!(
                "the coupled solver stalled after {iteration} iterations with residual \
                 {maximum_residual:.3e}: no new direction could be added to the subspace, and \
                 the requested tolerance {:.3e} was not reached", options.tolerance
            );
        }
    }

    bail!(
        "the coupled response did not converge in {} iterations; largest residual {maximum_residual:.3e}",
        options.maximum_iterations
    )
}
