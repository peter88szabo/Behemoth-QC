//! Iterative solvers for matrix-free symmetric response equations.
//!
//! The routines operate on flat vectors and accept an operator callback. This
//! keeps the numerical algorithm independent of Hartree-Fock and lets later
//! response methods reuse the same convergence and diagnostic machinery.

use anyhow::{bail, Result};

/// Convergence information returned by a matrix-free linear solve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KrylovReport {
    pub iterations: usize,
    pub relative_residual: f64,
    pub maximum_residual: f64,
    pub used_gmres_fallback: bool,
}

/// Solution and convergence report for one linear system.
pub(crate) struct KrylovSolution {
    pub vector: Vec<f64>,
    pub report: KrylovReport,
}

/// Numerical controls shared by the conjugate-gradient and GMRES stages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KrylovOptions {
    pub maximum_iterations: usize,
    pub relative_tolerance: f64,
    pub maximum_tolerance: f64,
    pub gmres_restart: usize,
}

/// Solves a matrix-free equation with PCG and a restarted GMRES fallback.
///
/// The diagonal contains the physical or approximate operator diagonal, not
/// its inverse. Values smaller than the supplied floor are protected only
/// while applying the preconditioner; the operator itself is never modified.
pub(crate) fn solve_with_pcg_and_gmres<F>(
    right_hand_side: &[f64],
    diagonal: &[f64],
    preconditioner_floor: f64,
    options: KrylovOptions,
    mut apply: F,
) -> Result<KrylovSolution>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    validate_inputs(right_hand_side, diagonal, preconditioner_floor, options)?;
    let pcg = solve_pcg(
        right_hand_side,
        diagonal,
        preconditioner_floor,
        options,
        &mut apply,
    )?;
    if converged(
        pcg.report.relative_residual,
        pcg.report.maximum_residual,
        options,
    ) {
        return Ok(pcg);
    }

    let mut gmres = solve_restarted_gmres(
        right_hand_side,
        diagonal,
        preconditioner_floor,
        options,
        &mut apply,
    )?;
    gmres.report.used_gmres_fallback = true;
    Ok(gmres)
}

fn validate_inputs(
    rhs: &[f64],
    diagonal: &[f64],
    floor: f64,
    options: KrylovOptions,
) -> Result<()> {
    if rhs.is_empty() || rhs.len() != diagonal.len() {
        bail!("Krylov right-hand side and diagonal dimensions do not match");
    }
    if rhs.iter().chain(diagonal).any(|value| !value.is_finite()) {
        bail!("Krylov input contains a non-finite value");
    }
    if !floor.is_finite() || floor <= 0.0 {
        bail!("Krylov preconditioner floor must be finite and positive");
    }
    if options.maximum_iterations == 0 || options.gmres_restart == 0 {
        bail!("Krylov iteration limits must be positive");
    }
    if !options.relative_tolerance.is_finite()
        || !options.maximum_tolerance.is_finite()
        || options.relative_tolerance <= 0.0
        || options.maximum_tolerance <= 0.0
    {
        bail!("Krylov residual tolerances must be finite and positive");
    }
    Ok(())
}

fn solve_pcg<F>(
    rhs: &[f64],
    diagonal: &[f64],
    floor: f64,
    options: KrylovOptions,
    apply: &mut F,
) -> Result<KrylovSolution>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let n = rhs.len();
    let mut x = vec![0.0; n];
    let mut residual = rhs.to_vec();
    let mut z = apply_preconditioner(&residual, diagonal, floor);
    let mut direction = z.clone();
    let mut rz = dot(&residual, &z);
    let rhs_norm = norm(rhs).max(1.0);
    let mut report = residual_report(&residual, rhs_norm, 0, false);
    if converged(report.relative_residual, report.maximum_residual, options) {
        return Ok(KrylovSolution { vector: x, report });
    }

    for iteration in 1..=options.maximum_iterations {
        let sigma = apply(&direction)?;
        if sigma.len() != n {
            bail!("Krylov operator returned a vector with the wrong dimension");
        }
        let curvature = dot(&direction, &sigma);
        let scale = norm(&direction) * norm(&sigma);
        if !curvature.is_finite() || curvature <= 1.0e-14 * scale.max(1.0) {
            report.iterations = iteration - 1;
            return Ok(KrylovSolution { vector: x, report });
        }

        let alpha = rz / curvature;
        axpy(alpha, &direction, &mut x);
        axpy(-alpha, &sigma, &mut residual);
        report = residual_report(&residual, rhs_norm, iteration, false);
        if converged(report.relative_residual, report.maximum_residual, options) {
            return Ok(KrylovSolution { vector: x, report });
        }

        z = apply_preconditioner(&residual, diagonal, floor);
        let next_rz = dot(&residual, &z);
        if !next_rz.is_finite() || rz == 0.0 {
            return Ok(KrylovSolution { vector: x, report });
        }
        let beta = next_rz / rz;
        for index in 0..n {
            direction[index] = z[index] + beta * direction[index];
        }
        rz = next_rz;
    }
    Ok(KrylovSolution { vector: x, report })
}

/// Matrix-free GMRES for a genuinely nonsymmetric response.
/// The caller checks the returned residual and iteration count. Bypassing
/// PCG here avoids assuming a symmetric positive orbital Hessian.
pub(crate) fn solve_nonsymmetric<F>(
    rhs: &[f64],
    diagonal: &[f64],
    floor: f64,
    options: KrylovOptions,
    mut apply: F,
) -> Result<KrylovSolution>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    validate_inputs(rhs, diagonal, floor, options)?;
    solve_restarted_gmres(rhs, diagonal, floor, options, &mut apply)
}

/// Restarted left-preconditioned GMRES, also used when PCG detects
/// nonpositive curvature or fails to reach the requested residual.
fn solve_restarted_gmres<F>(
    rhs: &[f64],
    diagonal: &[f64],
    floor: f64,
    options: KrylovOptions,
    apply: &mut F,
) -> Result<KrylovSolution>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let n = rhs.len();
    let restart = options.gmres_restart.min(n).max(1);
    let rhs_norm = norm(rhs).max(1.0);
    let mut x = vec![0.0; n];
    let mut total_iterations = 0usize;

    loop {
        let ax = apply(&x)?;
        if ax.len() != n {
            bail!("Krylov operator returned a vector with the wrong dimension");
        }
        let residual: Vec<f64> = rhs.iter().zip(ax).map(|(b, a)| b - a).collect();
        let report = residual_report(&residual, rhs_norm, total_iterations, true);
        if converged(report.relative_residual, report.maximum_residual, options)
            || total_iterations >= options.maximum_iterations
        {
            return Ok(KrylovSolution { vector: x, report });
        }

        let preconditioned = apply_preconditioner(&residual, diagonal, floor);
        let beta = norm(&preconditioned);
        if beta == 0.0 || !beta.is_finite() {
            return Ok(KrylovSolution { vector: x, report });
        }

        let cycle = restart.min(options.maximum_iterations - total_iterations);
        let mut basis = vec![vec![0.0; n]; cycle + 1];
        for index in 0..n {
            basis[0][index] = preconditioned[index] / beta;
        }
        let mut hessenberg = vec![vec![0.0; cycle]; cycle + 1];
        let mut cosines = vec![0.0; cycle];
        let mut sines = vec![0.0; cycle];
        let mut transformed_rhs = vec![0.0; cycle + 1];
        transformed_rhs[0] = beta;
        let mut columns = 0usize;

        for column in 0..cycle {
            let applied = apply(&basis[column])?;
            let mut work = apply_preconditioner(&applied, diagonal, floor);

            for row in 0..=column {
                hessenberg[row][column] = dot(&work, &basis[row]);
                axpy(-hessenberg[row][column], &basis[row], &mut work);
            }
            hessenberg[column + 1][column] = norm(&work);
            if hessenberg[column + 1][column] > 0.0 {
                for index in 0..n {
                    basis[column + 1][index] = work[index] / hessenberg[column + 1][column];
                }
            }

            for previous in 0..column {
                let upper = hessenberg[previous][column];
                let lower = hessenberg[previous + 1][column];
                hessenberg[previous][column] = cosines[previous] * upper + sines[previous] * lower;
                hessenberg[previous + 1][column] =
                    -sines[previous] * upper + cosines[previous] * lower;
            }

            let upper = hessenberg[column][column];
            let lower = hessenberg[column + 1][column];
            let radius = upper.hypot(lower);
            if radius == 0.0 {
                cosines[column] = 1.0;
                sines[column] = 0.0;
            } else {
                cosines[column] = upper / radius;
                sines[column] = lower / radius;
            }
            hessenberg[column][column] = radius;
            hessenberg[column + 1][column] = 0.0;

            let old_rhs = transformed_rhs[column];
            transformed_rhs[column] = cosines[column] * old_rhs;
            transformed_rhs[column + 1] = -sines[column] * old_rhs;
            columns = column + 1;
            total_iterations += 1;

            if transformed_rhs[column + 1].abs() / rhs_norm < options.relative_tolerance
                || total_iterations >= options.maximum_iterations
                || lower == 0.0
            {
                break;
            }
        }

        let mut coefficients = vec![0.0; columns];
        for row in (0..columns).rev() {
            let mut value = transformed_rhs[row];
            for column in row + 1..columns {
                value -= hessenberg[row][column] * coefficients[column];
            }
            let diagonal_value = hessenberg[row][row];
            if diagonal_value.abs() <= f64::EPSILON {
                bail!("GMRES encountered a singular projected response equation");
            }
            coefficients[row] = value / diagonal_value;
        }
        for column in 0..columns {
            axpy(coefficients[column], &basis[column], &mut x);
        }
    }
}

fn apply_preconditioner(residual: &[f64], diagonal: &[f64], floor: f64) -> Vec<f64> {
    residual
        .iter()
        .zip(diagonal)
        .map(|(value, diagonal_value)| {
            let protected = if diagonal_value.abs() < floor {
                floor.copysign(*diagonal_value)
            } else {
                *diagonal_value
            };
            value / protected
        })
        .collect()
}

fn converged(relative: f64, maximum: f64, options: KrylovOptions) -> bool {
    relative < options.relative_tolerance && maximum < options.maximum_tolerance
}

fn residual_report(
    residual: &[f64],
    rhs_norm: f64,
    iterations: usize,
    used_gmres_fallback: bool,
) -> KrylovReport {
    KrylovReport {
        iterations,
        relative_residual: norm(residual) / rhs_norm,
        maximum_residual: residual
            .iter()
            .fold(0.0_f64, |maximum, value| maximum.max(value.abs())),
        used_gmres_fallback,
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn norm(vector: &[f64]) -> f64 {
    dot(vector, vector).sqrt()
}

fn axpy(alpha: f64, input: &[f64], output: &mut [f64]) {
    for (target, value) in output.iter_mut().zip(input) {
        *target += alpha * value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcg_recovers_a_known_symmetric_positive_definite_solution() {
        let matrix = [[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]];
        let expected = [0.4, -0.2, 0.7];
        let rhs = (0..3)
            .map(|row| {
                (0..3)
                    .map(|column| matrix[row][column] * expected[column])
                    .sum()
            })
            .collect::<Vec<f64>>();
        let solution = solve_with_pcg_and_gmres(
            &rhs,
            &[4.0, 3.0, 2.0],
            1.0e-8,
            KrylovOptions {
                maximum_iterations: 30,
                relative_tolerance: 1.0e-13,
                maximum_tolerance: 1.0e-13,
                gmres_restart: 3,
            },
            |input| {
                Ok((0..3)
                    .map(|row| {
                        (0..3)
                            .map(|column| matrix[row][column] * input[column])
                            .sum()
                    })
                    .collect())
            },
        )
        .unwrap();
        for index in 0..3 {
            assert!((solution.vector[index] - expected[index]).abs() < 1.0e-12);
        }
        assert!(!solution.report.used_gmres_fallback);
    }

    #[test]
    fn gmres_fallback_handles_a_symmetric_indefinite_operator() {
        let matrix = [[1.0, 2.0], [2.0, -1.0]];
        let expected = [0.3, -0.8];
        let rhs = vec![
            matrix[0][0] * expected[0] + matrix[0][1] * expected[1],
            matrix[1][0] * expected[0] + matrix[1][1] * expected[1],
        ];
        let solution = solve_with_pcg_and_gmres(
            &rhs,
            &[1.0, -1.0],
            1.0e-8,
            KrylovOptions {
                maximum_iterations: 20,
                relative_tolerance: 1.0e-12,
                maximum_tolerance: 1.0e-12,
                gmres_restart: 2,
            },
            |input| {
                Ok(vec![
                    matrix[0][0] * input[0] + matrix[0][1] * input[1],
                    matrix[1][0] * input[0] + matrix[1][1] * input[1],
                ])
            },
        )
        .unwrap();
        for index in 0..2 {
            assert!((solution.vector[index] - expected[index]).abs() < 1.0e-10);
        }
        assert!(solution.report.used_gmres_fallback);
    }
}
