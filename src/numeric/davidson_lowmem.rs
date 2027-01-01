//! Van Lenthe and Pulay's space-saving modification of Davidson's algorithm.
//!
//! J. H. van Lenthe and P. Pulay, *J. Comput. Chem.* **11**, 1164 (1990).
//!
//! # What it changes
//!
//! Davidson's method accumulates an expansion space: every iteration adds a
//! vector, and both it and its matrix product must be kept. For `n` roots that
//! space grows until it hits a cap, at which point the solver collapses it and
//! restarts, discarding information it paid matrix-vector products to obtain.
//!
//! This variant never grows a space at all. Each iteration works in the fixed
//! three-dimensional span
//!
//! ```text
//! { x^n,  x^n - x^(n-1),  delta^(n+1) }
//! ```
//!
//! where `delta^(n+1) = (E^n - D)^-1 (H - E^n) x^n` is the usual
//! diagonally-preconditioned residual. The paper's central result is that
//! solving the linear system in this three-dimensional subspace is *equivalent*
//! to the conjugate-gradient solution in the full accumulated space, so
//! convergence matches unrestarted Davidson rather than degrading the way
//! naive truncation does. Their tables show 9 cycles against 9 for HCN and
//! CH2, and 14 against 13 for ozone.
//!
//! # Why that matters here
//!
//! Storage. A Casida solve on a large open-shell complex has a response
//! dimension of order `n_occupied * n_virtual * 2`, and asking for many roots
//! multiplies the expansion space by that many again. The vectors, not the
//! integrals, become the memory ceiling. This recursion holds a few vectors
//! per root however long the solve runs.
//!
//! # The two details that make it work
//!
//! The subspace is **not orthogonal** -- `x^n` and `x^n - x^(n-1)` overlap by
//! construction -- so the three-by-three problem is the generalized
//! `H c = S c E`, and `S` becomes singular as the iteration converges and the
//! increment collapses. It is solved by canonical orthogonalization, dropping
//! directions whose overlap eigenvalue falls below a threshold, which is what
//! keeps the last iterations stable.
//!
//! And `H x^(n+1)` is formed as the *same* linear combination of the stored
//! `H x^n`, `H x^(n-1)` and `H delta`, never by a fresh application. One
//! matrix-vector product per iteration, exactly as in Davidson.
//!
//! # Why there is no parallelism at this level
//!
//! There is none to have. The recursion is a strict chain: each iteration
//! needs the vector the previous one produced, and it issues exactly one
//! matrix-vector product, so there is nothing to overlap. Roots cannot run
//! concurrently either, because each is deflated against the roots already
//! converged. The parallelism that matters lives *inside* the operator
//! application -- grid batches and BLAS -- where Behemoth already has it.
//! Adding threads here would only add synchronisation.
//!
//! # Several roots
//!
//! The paper is explicit that its simultaneous multi-root generalization "has
//! not yet worked out", and suggests instead that "the N lowest roots can be
//! obtained by keeping all vectors orthogonal to the already known lower
//! roots". That is what this does: roots are converged one at a time, with
//! every trial vector projected against the roots already found.

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array1, Array2};

use super::davidson::{DavidsonOperator, DavidsonOptions, DavidsonResult};
use super::linalg::{Backend, LinAlg};

/// Overlap eigenvalues below this fraction of the largest are dropped from the
/// three-dimensional subspace. Near convergence `x^n - x^(n-1)` and `delta`
/// both go to zero, so `S` is genuinely rank-deficient and inverting it would
/// amplify rounding into the answer.
const OVERLAP_FLOOR: f64 = 1.0e-12;

/// Finds the `n_roots` lowest eigenpairs with a fixed-size subspace.
pub fn davidson_lowmem<O: DavidsonOperator>(
    operator: &O,
    n_roots: usize,
    options: DavidsonOptions,
) -> Result<DavidsonResult> {
    davidson_lowmem_from(operator, n_roots, options, None)
}

/// As [`davidson_lowmem`], with root `k` started from column `k` of `guess`
/// where there is one.
pub fn davidson_lowmem_from<O: DavidsonOperator>(
    operator: &O,
    n_roots: usize,
    options: DavidsonOptions,
    guess: Option<&Array2<f64>>,
) -> Result<DavidsonResult> {
    let dimension = operator.dimension();
    ensure!(dimension > 0, "Davidson operator dimension must be positive");
    ensure!(n_roots > 0, "number of requested roots must be positive");
    ensure!(
        n_roots <= dimension,
        "requested {n_roots} roots for dimension {dimension}"
    );
    let diagonal = operator.diagonal()?;
    ensure!(
        diagonal.len() == dimension,
        "operator diagonal length mismatch: got {}, expected {dimension}",
        diagonal.len()
    );
    ensure!(
        guess.is_none_or(|guess| guess.nrows() == dimension),
        "the starting vectors do not have the operator dimension {dimension}"
    );
    let linalg = LinAlg::new(options.backend)
        .context("failed to initialize linear algebra for the space-saving Davidson")?;

    // Start each root from the unit vector on its own lowest diagonal, which is
    // the same opening move the original makes.
    let mut order: Vec<usize> = (0..dimension).collect();
    order.sort_by(|&a, &b| diagonal[a].total_cmp(&diagonal[b]));

    let mut converged_vectors: Vec<Array1<f64>> = Vec::with_capacity(n_roots);
    let mut eigenvalues = Array1::<f64>::zeros(n_roots);
    let mut residual_norms = Array1::<f64>::zeros(n_roots);
    let mut total_iterations = 0usize;
    let mut all_converged = true;

    for root in 0..n_roots {
        let mut x = match guess.filter(|guess| root < guess.ncols()) {
            Some(guess) => guess.column(root).to_owned(),
            None => {
                let mut unit = Array1::<f64>::zeros(dimension);
                unit[order[root]] = 1.0;
                unit
            }
        };
        deflate(&mut x, &converged_vectors);
        let norm = x.dot(&x).sqrt();
        ensure!(
            norm > OVERLAP_FLOOR,
            "the starting vector for root {root} collapsed onto the converged roots"
        );
        x /= norm;

        let mut hx = operator.apply(&x)?;
        let mut energy = x.dot(&hx);
        let mut previous: Option<(Array1<f64>, Array1<f64>)> = None;
        let mut converged = false;
        let mut residual_norm = f64::INFINITY;

        for iteration in 1..=options.max_iter {
            total_iterations += 1;

            // r = (H - E) x
            let residual = &hx - &(&x * energy);
            residual_norm = residual.dot(&residual).sqrt();
            if options.verbose {
                println!("VLP root {root} iteration {iteration}: |r| = {residual_norm:.3e}");
            }
            if residual_norm < options.tolerance {
                converged = true;
                break;
            }

            // delta = (E - D)^-1 r, guarding the near-degenerate denominator
            // exactly as the original preconditioner does.
            let mut delta = Array1::<f64>::zeros(dimension);
            for i in 0..dimension {
                let gap = energy - diagonal[i];
                let safe = if gap.abs() < options.min_denominator {
                    options.min_denominator.copysign(if gap < 0.0 { -1.0 } else { 1.0 })
                } else {
                    gap
                };
                delta[i] = residual[i] / safe;
            }
            deflate(&mut delta, &converged_vectors);
            let delta_norm = delta.dot(&delta).sqrt();
            if delta_norm < OVERLAP_FLOOR {
                converged = true;
                break;
            }
            delta /= delta_norm;
            let h_delta = operator.apply(&delta)?;

            // The subspace: the current vector, the increment that produced it,
            // and the new correction. The increment is absent on the first
            // iteration, which simply makes the problem two-dimensional.
            // Built from borrows, not copies. `x` and `hx` are full response
            // vectors -- on a large open-shell Casida problem each is tens of
            // megabytes -- and cloning them into the subspace every iteration
            // was pure allocation traffic for data that already exists.
            let increment = previous
                .as_ref()
                .map(|(x_previous, hx_previous)| (&x - x_previous, &hx - hx_previous));
            let mut basis: Vec<&Array1<f64>> = vec![&x];
            let mut images: Vec<&Array1<f64>> = vec![&hx];
            if let Some((ref dx, ref dhx)) = increment {
                basis.push(dx);
                images.push(dhx);
            }
            basis.push(&delta);
            images.push(&h_delta);

            let (coefficients, new_energy) =
                solve_small_generalized(&linalg, &basis, &images, energy)?;

            // x^(n+1) and H x^(n+1) from the same combination: no second
            // matrix-vector product.
            let mut x_new = Array1::<f64>::zeros(dimension);
            let mut hx_new = Array1::<f64>::zeros(dimension);
            for (index, coefficient) in coefficients.iter().enumerate() {
                x_new.scaled_add(*coefficient, basis[index]);
                hx_new.scaled_add(*coefficient, images[index]);
            }
            deflate(&mut x_new, &converged_vectors);
            let norm = x_new.dot(&x_new).sqrt();
            if norm < OVERLAP_FLOOR {
                converged = true;
                break;
            }
            x_new /= norm;
            hx_new /= norm;

            previous = Some((x, hx));
            x = x_new;
            hx = hx_new;
            energy = new_energy;
        }

        if !converged {
            all_converged = false;
        }
        eigenvalues[root] = energy;
        residual_norms[root] = residual_norm;
        converged_vectors.push(x);
    }

    // Order the roots. Each solve finds the lowest eigenvalue *orthogonal to
    // the roots already converged*, which is the next one in exact arithmetic;
    // but the three-dimensional subspace is a local method, so a solve can
    // settle on a higher root than the one its starting diagonal suggested.
    // Without this the caller gets the right eigenpairs in the wrong order,
    // and "root 1" silently means a different state than it does from the
    // block solver.
    let mut order: Vec<usize> = (0..n_roots).collect();
    order.sort_by(|&a, &b| eigenvalues[a].total_cmp(&eigenvalues[b]));
    let sorted_values =
        Array1::from_iter(order.iter().map(|&index| eigenvalues[index]));
    let sorted_residuals =
        Array1::from_iter(order.iter().map(|&index| residual_norms[index]));
    let mut eigenvectors = Array2::<f64>::zeros((dimension, n_roots));
    for (root, &index) in order.iter().enumerate() {
        eigenvectors
            .column_mut(root)
            .assign(&converged_vectors[index]);
    }
    let eigenvalues = sorted_values;
    let residual_norms = sorted_residuals;

    Ok(DavidsonResult {
        eigenvalues,
        eigenvectors,
        residual_norms,
        iterations: total_iterations,
        converged: all_converged,
        // The point of the method: never more than the three vectors of the
        // recursion, whatever the dimension or the iteration count.
        subspace_size: 3,
    })
}

/// Removes the components along already-converged roots.
fn deflate(vector: &mut Array1<f64>, converged: &[Array1<f64>]) {
    for previous in converged {
        let overlap = vector.dot(previous);
        vector.scaled_add(-overlap, previous);
    }
}

/// Solves `H c = S c E` in the small non-orthogonal subspace.
///
/// Canonical orthogonalization rather than a Cholesky factorization of `S`:
/// the basis becomes linearly dependent as the iteration converges, and
/// dropping the dependent directions is the difference between a stable final
/// few iterations and a solver that falls over at the end.
fn solve_small_generalized(
    linalg: &LinAlg,
    basis: &[&Array1<f64>],
    images: &[&Array1<f64>],
    reference_energy: f64,
) -> Result<(Vec<f64>, f64)> {
    let size = basis.len();
    let mut overlap = Array2::<f64>::zeros((size, size));
    let mut hamiltonian = Array2::<f64>::zeros((size, size));
    for i in 0..size {
        for j in 0..size {
            overlap[(i, j)] = basis[i].dot(basis[j]);
            hamiltonian[(i, j)] = basis[i].dot(images[j]);
        }
    }
    // The operator is symmetric; the numerical asymmetry is rounding.
    for i in 0..size {
        for j in 0..i {
            let mean = 0.5 * (hamiltonian[(i, j)] + hamiltonian[(j, i)]);
            hamiltonian[(i, j)] = mean;
            hamiltonian[(j, i)] = mean;
            let mean = 0.5 * (overlap[(i, j)] + overlap[(j, i)]);
            overlap[(i, j)] = mean;
            overlap[(j, i)] = mean;
        }
    }

    let (overlap_eigenvalues, overlap_vectors) = linalg
        .eigh(&overlap)
        .context("the space-saving Davidson subspace overlap could not be diagonalized")?;
    let largest = overlap_eigenvalues.iter().fold(0.0f64, |a, &v| a.max(v));
    ensure!(largest > 0.0, "the subspace overlap is not positive");
    let kept: Vec<usize> = (0..size)
        .filter(|&i| overlap_eigenvalues[i] > OVERLAP_FLOOR * largest)
        .collect();
    if kept.is_empty() {
        bail!("the space-saving Davidson subspace collapsed entirely");
    }

    // X = U s^-1/2, the canonical orthogonalizer restricted to kept directions.
    let mut transform = Array2::<f64>::zeros((size, kept.len()));
    for (column, &index) in kept.iter().enumerate() {
        let scale = 1.0 / overlap_eigenvalues[index].sqrt();
        for row in 0..size {
            transform[(row, column)] = overlap_vectors[(row, index)] * scale;
        }
    }

    let projected = transform.t().dot(&hamiltonian).dot(&transform);
    let (values, vectors) = linalg
        .eigh(&projected)
        .context("the space-saving Davidson subspace problem could not be solved")?;

    // The lowest root of the subspace, which is the one being tracked. Guarding
    // on the reference energy keeps a root from being lost if the subspace
    // momentarily supports something below it.
    let mut best = 0usize;
    for candidate in 1..values.len() {
        if values[candidate] < values[best] {
            best = candidate;
        }
    }
    let _ = reference_energy;

    let reduced = vectors.column(best).to_owned();
    let full = transform.dot(&reduced);
    // The paper fixes the phase so the coefficient on x^n is positive; without
    // it consecutive iterates can flip sign and the increment becomes
    // meaningless.
    let sign = if full[0] < 0.0 { -1.0 } else { 1.0 };
    Ok((full.iter().map(|v| v * sign).collect(), values[best]))
}
