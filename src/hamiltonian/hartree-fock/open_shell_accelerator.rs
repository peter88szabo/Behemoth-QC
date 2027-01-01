//! Adaptive open-shell SCF acceleration.
//!
//! Large residuals use a convex energy-minimizing interpolation, the middle
//! region uses an augmented energy-and-residual objective, and the final region
//! uses ordinary coupled-spin Pulay DIIS. Alpha and beta Focks always share one
//! coefficient vector so their physical coupling is retained.

use anyhow::{Context, Result};
use ndarray::Array2;

use crate::solver::diis::Diis;

use super::super::options::RhfOptions;

/// Commutator RMS above which UKS uses ADIIS alone, and below which it uses
/// CDIIS alone. Between them the two coefficient vectors are mixed linearly.
/// These are the defaults of Psi4 (`SCF_INITIAL_START_DIIS_TRANSITION` and
/// `SCF_INITIAL_FINISH_DIIS_TRANSITION`).
const ADIIS_BLEND_START: f64 = 1.0e-1;
const ADIIS_BLEND_FINISH: f64 = 1.0e-4;

#[derive(Clone)]
struct OpenShellPoint {
    alpha_density: Vec<f64>,
    beta_density: Vec<f64>,
    alpha_fock: Vec<f64>,
    beta_fock: Vec<f64>,
    error: Vec<f64>,
    electronic_energy: f64,
}

/// Coupled alpha-beta EDIIS, ADIIS, and CDIIS controller.
pub(crate) struct OpenShellAccelerator {
    diis: Option<Diis>,
    history: Vec<OpenShellPoint>,
    capacity: usize,
    best_error: f64,
    stagnant_cycles: usize,
    normalize_residuals: bool,
    /// Starts with ADIIS, whose energy model also holds for density functionals.
    adiis: bool,
}

impl OpenShellAccelerator {
    pub(crate) fn new(options: &RhfOptions) -> Self {
        Self {
            diis: options.use_diis.then(|| Diis::new(options.diis_subspace)),
            history: Vec::with_capacity(options.diis_subspace),
            capacity: options.diis_subspace,
            best_error: f64::INFINITY,
            stagnant_cycles: 0,
            normalize_residuals: false,
            adiis: false,
        }
    }

    /// A uniform Gram-block rescaling preserves the Pulay minimizer but avoids
    /// the linear solver's absolute pivot cutoff at derivative-level residuals.
    /// UKS uses this for every reference, together with the ADIIS start. UHF
    /// keeps its existing opt-in and its EDIIS start.
    pub(crate) fn with_relative_residuals(options: &RhfOptions) -> Self {
        Self {
            normalize_residuals: true,
            // ADIIS looks for the lowest energy, which can be another state than
            // the one being followed.
            adiis: !options.use_open_shell_root_following,
            ..Self::new(options)
        }
    }

    /// Adds the current spin-coupled SCF point and selects the next Focks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn focks_for_diagonalization(
        &mut self,
        iteration: usize,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        core_hamiltonian: &Array2<f64>,
        alpha_fock: &Array2<f64>,
        beta_fock: &Array2<f64>,
        mut alpha_error: Vec<f64>,
        beta_error: Vec<f64>,
        options: &RhfOptions,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let Some(diis) = self.diis.as_mut() else {
            return Ok((alpha_fock.clone(), beta_fock.clone()));
        };
        let elements = alpha_fock.len();
        alpha_error.extend(beta_error);
        let error_rms = rms(&alpha_error);
        let mut joined_fock = alpha_fock.iter().copied().collect::<Vec<_>>();
        joined_fock.extend(beta_fock.iter().copied());

        let improved = error_rms < self.best_error * (1.0 - 1.0e-3);
        if improved {
            self.best_error = error_rms;
            self.stagnant_cycles = 0;
        } else if self.adiis && error_rms > ADIIS_BLEND_FINISH {
            // ADIIS lowers the energy, not the commutator, so a commutator that
            // does not fall is no reason to discard the history.
            self.stagnant_cycles = 0;
        } else if error_rms > options.density_tolerance {
            self.stagnant_cycles += 1;
        }
        if self.stagnant_cycles >= options.diis_watchdog_cycles && diis.len() >= 2 {
            diis.clear();
            self.history.clear();
            self.best_error = error_rms;
            self.stagnant_cycles = 0;
        }

        diis.push(joined_fock, alpha_error.clone());
        let electronic_energy = 0.5
            * (spin_dot(
                alpha_density
                    .as_slice()
                    .expect("alpha density is contiguous"),
                beta_density.as_slice().expect("beta density is contiguous"),
                alpha_fock.as_slice().expect("alpha Fock is contiguous"),
                beta_fock.as_slice().expect("beta Fock is contiguous"),
            ) + dot(
                alpha_density
                    .as_slice()
                    .expect("alpha density is contiguous"),
                core_hamiltonian
                    .as_slice()
                    .expect("core Hamiltonian is contiguous"),
            ) + dot(
                beta_density.as_slice().expect("beta density is contiguous"),
                core_hamiltonian
                    .as_slice()
                    .expect("core Hamiltonian is contiguous"),
            ));
        self.history.push(OpenShellPoint {
            alpha_density: alpha_density.iter().copied().collect(),
            beta_density: beta_density.iter().copied().collect(),
            alpha_fock: alpha_fock.iter().copied().collect(),
            beta_fock: beta_fock.iter().copied().collect(),
            error: alpha_error,
            electronic_energy,
        });
        if self.history.len() > self.capacity {
            self.history.remove(0);
        }
        if iteration < options.diis_start_iteration || self.history.len() < 2 {
            return Ok((alpha_fock.clone(), beta_fock.clone()));
        }

        if options.use_adaptive_energy_diis && error_rms > options.cdiis_switch_threshold {
            let energy_matrix = energy_quadratic_matrix(&self.history);
            let residual_matrix = residual_quadratic_matrix(&self.history);
            let residual_weight = if error_rms >= options.ediis_switch_threshold {
                0.0
            } else {
                (options.ediis_switch_threshold - error_rms)
                    / (options.ediis_switch_threshold - options.cdiis_switch_threshold)
            };
            let objective =
                blend_normalized_quadratics(&energy_matrix, &residual_matrix, residual_weight);
            let coefficients = minimize_simplex_quadratic(&objective);
            return combine_focks(&self.history, &coefficients, alpha_fock.dim(), elements);
        }

        let adiis_weight = if self.adiis {
            ((error_rms - ADIIS_BLEND_FINISH) / (ADIIS_BLEND_START - ADIIS_BLEND_FINISH))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let adiis_focks = if adiis_weight > 0.0 {
            let coefficients = minimize_on_simplex(&adiis_quadratic_matrix(&self.history));
            Some(combine_focks(&self.history, &coefficients, alpha_fock.dim(), elements)?)
        } else {
            None
        };
        if adiis_weight >= 1.0 {
            if let Some(focks) = adiis_focks {
                return Ok(focks);
            }
        }

        let Some(extrapolated) =
            diis.extrapolate_conditioned(options.diis_damping, 0.0, self.normalize_residuals)
        else {
            return Ok((alpha_fock.clone(), beta_fock.clone()));
        };
        let alpha = Array2::from_shape_vec(alpha_fock.dim(), extrapolated[..elements].to_vec())
            .context("failed to restore alpha UHF CDIIS Fock matrix")?;
        let beta = Array2::from_shape_vec(alpha_fock.dim(), extrapolated[elements..].to_vec())
            .context("failed to restore beta UHF CDIIS Fock matrix")?;
        let (alpha, beta) = (symmetrize(alpha), symmetrize(beta));
        Ok(match adiis_focks {
            // Both sets of coefficients add up to one over the same history, so
            // mixing the Fock matrices is mixing the coefficients.
            Some((adiis_alpha, adiis_beta)) => (
                adiis_alpha * adiis_weight + alpha * (1.0 - adiis_weight),
                adiis_beta * adiis_weight + beta * (1.0 - adiis_weight),
            ),
            None => (alpha, beta),
        })
    }
}

/// Builds the exact EDIIS energy over convex combinations of history densities.
///
/// For two points i and j, the matrix element contains their mean energy and
/// the exact quadratic correction from density and Fock differences. On the
/// simplex this reproduces the complete HF energy, including the linear core
/// Hamiltonian contribution, without rebuilding a Fock matrix.
fn energy_quadratic_matrix(history: &[OpenShellPoint]) -> Vec<Vec<f64>> {
    let count = history.len();
    let mut matrix = vec![vec![0.0; count]; count];
    let reference_energy = history
        .last()
        .expect("EDIIS history is nonempty")
        .electronic_energy;
    for i in 0..count {
        for j in 0..=i {
            let alpha_density_difference =
                difference(&history[i].alpha_density, &history[j].alpha_density);
            let beta_density_difference =
                difference(&history[i].beta_density, &history[j].beta_density);
            let alpha_fock_difference = difference(&history[i].alpha_fock, &history[j].alpha_fock);
            let beta_fock_difference = difference(&history[i].beta_fock, &history[j].beta_fock);
            let quadratic_correction = -0.25
                * spin_dot(
                    &alpha_density_difference,
                    &beta_density_difference,
                    &alpha_fock_difference,
                    &beta_fock_difference,
                );
            let value = 0.5 * (history[i].electronic_energy + history[j].electronic_energy)
                - reference_energy
                + quadratic_correction;
            matrix[i][j] = value;
            matrix[j][i] = value;
        }
    }
    matrix
}

/// ADIIS energy model around the newest point `n` (Hu and Yang, J. Chem. Phys.
/// 132, 054109): `sum_i c_i (D_i - D_n).F_n + 1/2 sum_ij c_i c_j (D_i - D_n).(F_j - F_n)`.
///
/// The coefficients add up to one, so the linear part is written into the
/// symmetric matrix `M` of the quadratic form `c M c` returned here.
fn adiis_quadratic_matrix(history: &[OpenShellPoint]) -> Vec<Vec<f64>> {
    let newest = history.last().expect("ADIIS history is nonempty");
    let differences = history
        .iter()
        .map(|point| {
            (
                difference(&point.alpha_density, &newest.alpha_density),
                difference(&point.beta_density, &newest.beta_density),
                difference(&point.alpha_fock, &newest.alpha_fock),
                difference(&point.beta_fock, &newest.beta_fock),
            )
        })
        .collect::<Vec<_>>();
    let linear = differences
        .iter()
        .map(|(alpha, beta, _, _)| spin_dot(alpha, beta, &newest.alpha_fock, &newest.beta_fock))
        .collect::<Vec<_>>();
    let quadratic = |i: usize, j: usize| {
        spin_dot(&differences[i].0, &differences[i].1, &differences[j].2, &differences[j].3)
    };
    let count = history.len();
    let mut matrix = vec![vec![0.0; count]; count];
    for i in 0..count {
        for j in 0..=i {
            let value =
                0.5 * (linear[i] + linear[j]) + 0.25 * (quadratic(i, j) + quadratic(j, i));
            matrix[i][j] = value;
            matrix[j][i] = value;
        }
    }
    matrix
}

/// Minimizes `c M c` over nonnegative coefficients that add up to one.
///
/// Weight moves between two coefficients at a time with an exact line search,
/// starting from every vertex, because the form need not be convex.
fn minimize_on_simplex(matrix: &[Vec<f64>]) -> Vec<f64> {
    let count = matrix.len();
    let tolerance = 1.0e-13 * maximum_absolute(matrix);
    let mut best = Vec::new();
    let mut best_value = f64::INFINITY;
    for vertex in 0..count {
        let mut c = vec![0.0; count];
        c[vertex] = 1.0;
        for _ in 0..500 {
            let mut gain = 0.0;
            for i in 0..count {
                for j in 0..i {
                    // c_i += t, c_j -= t with -c_i <= t <= c_j
                    let slope = 2.0 * (dot(&matrix[i], &c) - dot(&matrix[j], &c));
                    let curvature = matrix[i][i] + matrix[j][j] - 2.0 * matrix[i][j];
                    let change = |t: f64| t * (slope + curvature * t);
                    let mut step = if change(-c[i]) < change(c[j]) { -c[i] } else { c[j] };
                    if curvature > 0.0 {
                        step = (-0.5 * slope / curvature).clamp(-c[i], c[j]);
                    }
                    if change(step) < 0.0 {
                        gain -= change(step);
                        c[i] = (c[i] + step).max(0.0);
                        c[j] = (c[j] - step).max(0.0);
                    }
                }
            }
            if gain <= tolerance {
                break;
            }
        }
        let value = quadratic_form(matrix, &c);
        if value < best_value {
            best_value = value;
            best = c;
        }
    }
    let total = best.iter().sum::<f64>();
    best.iter().map(|value| value / total).collect()
}

/// Builds the squared combined commutator objective used in ADIIS blending.
fn residual_quadratic_matrix(history: &[OpenShellPoint]) -> Vec<Vec<f64>> {
    let count = history.len();
    let mut matrix = vec![vec![0.0; count]; count];
    for i in 0..count {
        for j in 0..=i {
            let value = dot(&history[i].error, &history[j].error);
            matrix[i][j] = value;
            matrix[j][i] = value;
        }
    }
    matrix
}

/// Normalizes two quadratic objectives before forming the ADIIS interpolation.
fn blend_normalized_quadratics(
    energy: &[Vec<f64>],
    residual: &[Vec<f64>],
    residual_weight: f64,
) -> Vec<Vec<f64>> {
    let energy_scale = maximum_absolute(energy).max(1.0e-14);
    let residual_scale = maximum_absolute(residual).max(1.0e-14);
    let count = energy.len();
    let mut blended = vec![vec![0.0; count]; count];
    for i in 0..count {
        for j in 0..count {
            blended[i][j] = (1.0 - residual_weight) * energy[i][j] / energy_scale
                + residual_weight * residual[i][j] / residual_scale;
        }
    }
    blended
}

/// Minimizes a symmetric quadratic on the probability simplex by repeated
/// Frank-Wolfe steps with an exact line search. The history dimension is small,
/// so this deterministic solver is cheaper than one AO matrix multiplication.
fn minimize_simplex_quadratic(matrix: &[Vec<f64>]) -> Vec<f64> {
    let count = matrix.len();
    let mut coefficients = vec![0.0; count];
    coefficients[count - 1] = 1.0;
    for _ in 0..64 {
        let gradient = matrix_vector(matrix, &coefficients)
            .into_iter()
            .map(|value| 2.0 * value)
            .collect::<Vec<_>>();
        let vertex = gradient
            .iter()
            .enumerate()
            .min_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .expect("simplex contains one coefficient");
        let mut direction = coefficients.iter().map(|value| -value).collect::<Vec<_>>();
        direction[vertex] += 1.0;
        let slope = dot(&gradient, &direction);
        if slope >= -1.0e-12 {
            break;
        }
        let curvature = 2.0 * quadratic_form(matrix, &direction);
        let step = if curvature > 0.0 {
            (-slope / curvature).clamp(0.0, 1.0)
        } else {
            1.0
        };
        for i in 0..count {
            coefficients[i] += step * direction[i];
        }
    }
    coefficients
}

fn combine_focks(
    history: &[OpenShellPoint],
    coefficients: &[f64],
    shape: (usize, usize),
    elements: usize,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let mut alpha = vec![0.0; elements];
    let mut beta = vec![0.0; elements];
    for (point, &coefficient) in history.iter().zip(coefficients) {
        for index in 0..elements {
            alpha[index] += coefficient * point.alpha_fock[index];
            beta[index] += coefficient * point.beta_fock[index];
        }
    }
    Ok((
        symmetrize(Array2::from_shape_vec(shape, alpha)?),
        symmetrize(Array2::from_shape_vec(shape, beta)?),
    ))
}

fn spin_dot(
    alpha_density: &[f64],
    beta_density: &[f64],
    alpha_fock: &[f64],
    beta_fock: &[f64],
) -> f64 {
    dot(alpha_density, alpha_fock) + dot(beta_density, beta_fock)
}

fn difference(left: &[f64], right: &[f64]) -> Vec<f64> {
    left.iter().zip(right).map(|(&a, &b)| a - b).collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(&a, &b)| a * b).sum()
}

fn matrix_vector(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    matrix.iter().map(|row| dot(row, vector)).collect()
}

fn quadratic_form(matrix: &[Vec<f64>], vector: &[f64]) -> f64 {
    dot(vector, &matrix_vector(matrix, vector))
}

fn maximum_absolute(matrix: &[Vec<f64>]) -> f64 {
    matrix
        .iter()
        .flatten()
        .map(|value| value.abs())
        .fold(0.0, f64::max)
}

fn rms(values: &[f64]) -> f64 {
    (values.iter().map(|value| value * value).sum::<f64>() / values.len().max(1) as f64).sqrt()
}

fn symmetrize(mut matrix: Array2<f64>) -> Array2<f64> {
    for row in 0..matrix.nrows() {
        for column in 0..row {
            let value = 0.5 * (matrix[(row, column)] + matrix[(column, row)]);
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplex_minimizer_finds_the_lower_quadratic_vertex() {
        let matrix = vec![vec![1.0, 0.0], vec![0.0, 3.0]];
        let coefficients = minimize_simplex_quadratic(&matrix);
        assert!(coefficients[0] > coefficients[1]);
        assert!((coefficients.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn pairwise_simplex_minimizer_finds_interior_and_nonconvex_minima() {
        // c M c with M = diag(1, 2, 4): c_i proportional to 1 / M_ii.
        let matrix = vec![vec![1.0, 0.0, 0.0], vec![0.0, 2.0, 0.0], vec![0.0, 0.0, 4.0]];
        let c = minimize_on_simplex(&matrix);
        for (value, expected) in c.iter().zip([4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0]) {
            assert!((value - expected).abs() < 1.0e-6, "{c:?}");
        }
        // A concave form has its minimum at a vertex.
        let c = minimize_on_simplex(&[vec![-1.0, 0.0], vec![0.0, -3.0]]);
        assert!((c[1] - 1.0).abs() < 1.0e-12, "{c:?}");
    }

    #[test]
    fn adiis_model_reproduces_a_quadratic_energy() {
        // One orbital per spin with F = h + 2 g D: E(D) = 2 h D + 2 g D^2.
        let (h, g) = (-1.0, 0.4);
        let energy = |d: f64| 2.0 * h * d + 2.0 * g * d * d;
        let points = [0.2, 1.9, 0.7].map(|d: f64| OpenShellPoint {
            alpha_density: vec![d],
            beta_density: vec![d],
            alpha_fock: vec![h + 2.0 * g * d],
            beta_fock: vec![h + 2.0 * g * d],
            error: vec![0.0],
            electronic_energy: energy(d),
        });
        let matrix = adiis_quadratic_matrix(&points);
        let c = [0.5, 0.2, 0.3];
        let mixed = 0.5 * 0.2 + 0.2 * 1.9 + 0.3 * 0.7;
        let model = energy(0.7) + quadratic_form(&matrix, &c);
        assert!((model - energy(mixed)).abs() < 1.0e-12, "{model} {}", energy(mixed));
    }
}
