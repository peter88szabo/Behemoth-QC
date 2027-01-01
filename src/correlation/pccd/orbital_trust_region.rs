//! OO-pCCD orbital optimisation by a trust region on the exact diagonal
//! Hessian, with L-BFGS curvature and natural-orbital re-sorting.
//!
//! The line-search optimiser (`driver.rs`, `orbital_solver = line_search`)
//! does not converge water/cc-pVDZ: it reaches PyBEST's stationary point
//! (-76.09909 Eh at iteration 80, PyBEST -76.09920) and then runs away below
//! it (-76.1108 Eh by iteration 200, |g| = 2e-2). Projective pCCD has no
//! variational lower bound, and a search that doubles any step while the
//! energy falls -- up to 4096 times, with no limit on the rotation -- finds
//! the region where the pair ansatz stops describing the state. This module
//! takes the parts that make the reference codes stable:
//!
//! * **PyBEST** (`geminals/oogeminals.py`, `steplength/stepsearch.py`): the
//!   Newton step on the exact diagonal Hessian ([`super::orbital_hessian_diagonal`]),
//!   a trust region of 0.75 on the parameter norm that never grows past it,
//!   radius updates from `rho = dE / m(s)` (0.25 / 0.75, x2 / x0.25), and
//!   re-sorting the orbitals by natural occupation whenever the Aufbau order
//!   breaks, so the reference determinant stays the dominant one.
//! * **OpenOrbitalOptimizer** (`scfsolver.hpp`): L-BFGS over that diagonal,
//!   with `s` the displacement actually taken (not the direction), the
//!   two-loop direction used only when it keeps at least half the descent
//!   rate per unit length of the preconditioned step, and the history cleared
//!   whenever something else (a re-sort) moves the iterate.
//! * **Behemoth CASSCF** (`driver_trust_region.rs`): the radius grows only
//!   after an accepted step on the boundary; a bounded number of rejections at
//!   one point; energy rises below `1e-10` Eh are noise, not failure.
//!
//! The model change of a step `s = alpha d` with `d = -B^-1 g` is
//! `m = (alpha - alpha^2/2) g.d` for both the diagonal and the quasi-Newton
//! direction (`d.B d = -g.d`).

use std::collections::VecDeque;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use super::driver::{Engine, Evaluation};
use super::orbital_gradient::{gradient_norm, orbital_gradient};
use super::orbital_hessian_diagonal::diagonal_orbital_hessian;
use super::pccd_timings::PccdTimings;
use super::rdm::{response_density_matrices, PccdDensityMatrices};
use super::z_amplitudes::solve_multipliers;
use crate::solver::orbital_rotation::{matrix_exponential, rotate_active_orbitals};

/// Smallest curvature the preconditioner divides by (|H_pp,qq| below it is
/// not trusted; the trust radius bounds what is left).
const CURVATURE_FLOOR: f64 = 1.0e-2;
/// rho thresholds and radius factors (PyBEST's `mineta`, `maxeta`, `downscale`, `upscale`).
const SHRINK_BELOW: f64 = 0.25;
const GROW_ABOVE: f64 = 0.75;
const SHRINK: f64 = 0.25;
const GROW: f64 = 2.0;
/// Rejections tolerated at one point before giving up.
const MAX_REJECTIONS: usize = 10;
/// Energy rises below this are numerical noise near convergence.
const ENERGY_NOISE: f64 = 1.0e-10;
/// Two-loop directions must keep this fraction of the preconditioned rate.
const MINIMUM_RELATIVE_DESCENT: f64 = 0.5;
/// Natural-orbital re-sorts allowed in one optimisation.
const MAX_RESORTS: usize = 20;
/// PyBEST's `levelshift`: the diagonal is pushed this far away from zero.
const LEVEL_SHIFT: f64 = 1.0e-8;

/// How the step is generated inside the trust region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StepMode {
    /// PyBEST: Newton step on the signed exact diagonal, double dogleg.
    /// Converges to the stationary point near the start, whatever its
    /// curvature -- the OO-pCCD solution PyBEST reports.
    Newton,
    /// Descent on `|diagonal|` with L-BFGS curvature: a minimiser, which
    /// leaves a saddle of the pCCD energy if the start is near one.
    Descent,
}

enum Proposal {
    Newton { newton: Vec<f64>, shifted: Vec<f64> },
    Descent { direction: Vec<f64> },
}

impl Proposal {
    /// The step for this radius, its model energy change and a label.
    fn step(&self, gradient: &[f64], radius: f64) -> (Vec<f64>, f64, &'static str) {
        match self {
            Proposal::Newton { newton, shifted } => {
                let step = if norm(newton) <= radius { newton.clone() } else { double_dogleg(newton, gradient, shifted, radius) };
                let curvature: f64 = step.iter().zip(shifted).map(|(s, h)| h * s * s).sum();
                let kind = if norm(newton) <= radius { "newton" } else { "dogleg" };
                (step.clone(), dot(gradient, &step) + 0.5 * curvature, kind)
            }
            Proposal::Descent { direction } => {
                let alpha = (radius / norm(direction)).min(1.0);
                let slope = dot(direction, gradient);
                (direction.iter().map(|d| alpha * d).collect(), (alpha - 0.5 * alpha * alpha) * slope, "descent")
            }
        }
    }
}

/// PyBEST's double dogleg (`steplength/trustregionopt.py`) for a diagonal
/// Hessian, with one guard: where `g.Hg <= 0` the Cauchy step would point
/// uphill, and the steepest-descent step to the boundary is taken instead.
fn double_dogleg(newton: &[f64], gradient: &[f64], hessian: &[f64], radius: f64) -> Vec<f64> {
    let curvature: f64 = gradient.iter().zip(hessian).map(|(g, h)| g * h * g).sum();
    let gradient_norm = norm(gradient);
    if curvature <= 0.0 {
        return gradient.iter().map(|g| -radius * g / gradient_norm).collect();
    }
    let factor = -dot(gradient, gradient) / curvature;
    let cauchy: Vec<f64> = gradient.iter().map(|g| factor * g).collect();
    let (cauchy_norm, newton_norm) = (norm(&cauchy), norm(newton));
    let gamma = dot(&cauchy, &cauchy) / dot(&cauchy, newton);
    if radius <= cauchy_norm {
        cauchy.iter().map(|c| c * radius / cauchy_norm).collect()
    } else if radius <= gamma * newton_norm {
        let a = gamma * gamma * newton_norm * newton_norm - cauchy_norm * cauchy_norm;
        let b = radius * radius - cauchy_norm * cauchy_norm;
        let alpha = (a - b) / (a + (a * b).sqrt());
        cauchy.iter().zip(newton).map(|(c, n)| alpha * c + (1.0 - alpha) * n).collect()
    } else {
        newton.iter().map(|n| n * radius / newton_norm).collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// The independent rotation parameters, `kappa_pq` with `p < q`.
fn pairs(n: usize) -> Vec<(usize, usize)> {
    (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q))).collect()
}

/// Everything known at the current orbitals.
struct Point {
    evaluation: Evaluation,
    coefficients: Array2<f64>,
    densities: PccdDensityMatrices,
    gradient: Vec<f64>,
    /// Exact Hessian diagonal, signed.
    diagonal: Vec<f64>,
    largest: f64,
}

fn analyse(engine: &Engine<'_>, evaluation: Evaluation, coefficients: Array2<f64>, timings: &mut PccdTimings) -> Result<Point> {
    let lambda_start = Instant::now();
    let lambda = solve_multipliers(
        &evaluation.integrals.slices(),
        &evaluation.integrals.pair_denominators(),
        &evaluation.amplitudes,
        engine.options,
    )?;
    ensure!(
        lambda.converged,
        "the pCCD Lambda equations did not converge in {} iterations; the largest residual was {:.3e}",
        lambda.iterations,
        lambda.residual_norm
    );
    timings.multipliers += lambda_start.elapsed().as_secs_f64();
    let densities = response_density_matrices(&evaluation.amplitudes, &lambda.multipliers, engine.occupied);

    let gradient_start = Instant::now();
    let screening = engine.core_screening(&coefficients)?;
    let gradient_integrals = engine
        .integrals(&screening, &coefficients)
        .gradient_integrals()
        .context("building the pCCD orbital-gradient integrals")?;
    let matrix = orbital_gradient(&evaluation.integrals, &gradient_integrals, &densities)?;
    let hessian = diagonal_orbital_hessian(&evaluation.integrals, &densities);
    timings.orbital_gradient += gradient_start.elapsed().as_secs_f64();

    let n = engine.active.len();
    let gradient: Vec<f64> = pairs(n).iter().map(|&(p, q)| matrix[(p, q)]).collect();
    let diagonal: Vec<f64> = pairs(n).iter().map(|&(p, q)| hessian[(p, q)]).collect();
    Ok(Point { largest: gradient_norm(&matrix), evaluation, coefficients, densities, gradient, diagonal })
}

/// `C exp(K(s))` over the window.
fn rotated(engine: &Engine<'_>, coefficients: &Array2<f64>, step: &[f64]) -> Array2<f64> {
    let n = engine.active.len();
    let mut generator = Array2::<f64>::zeros((n, n));
    for (&(p, q), &value) in pairs(n).iter().zip(step) {
        generator[(p, q)] = value;
        generator[(q, p)] = -value;
    }
    rotate_active_orbitals(coefficients, engine.active.clone(), &matrix_exponential(&generator))
}

/// The window orbitals in descending natural occupation, if that order is not
/// Aufbau (an occupied orbital below a virtual one); PyBEST `sort_natural_orbitals`.
fn aufbau_violation(densities: &PccdDensityMatrices, occupied: usize) -> Option<Vec<usize>> {
    let gamma = &densities.one_particle;
    let mut order: Vec<usize> = (0..gamma.len()).collect();
    order.sort_by(|&a, &b| gamma[b].total_cmp(&gamma[a]));
    order[..occupied].iter().any(|&p| p >= occupied).then_some(order)
}

struct Lbfgs {
    pairs: VecDeque<(Vec<f64>, Vec<f64>, f64)>,
    depth: usize,
}

impl Lbfgs {
    /// `-H g` with `H0 = diag(1 / curvature)`.
    fn direction(&self, gradient: &[f64], curvature: &[f64]) -> Vec<f64> {
        let mut q = gradient.to_vec();
        let mut alphas = Vec::with_capacity(self.pairs.len());
        for (s, y, rho) in self.pairs.iter().rev() {
            let alpha = rho * dot(s, &q);
            for (value, change) in q.iter_mut().zip(y) {
                *value -= alpha * change;
            }
            alphas.push(alpha);
        }
        alphas.reverse();
        for (value, c) in q.iter_mut().zip(curvature) {
            *value /= c;
        }
        for ((s, y, rho), alpha) in self.pairs.iter().zip(alphas) {
            let beta = rho * dot(y, &q);
            for (value, step) in q.iter_mut().zip(s) {
                *value += (alpha - beta) * step;
            }
        }
        q.iter().map(|v| -v).collect()
    }

    fn record(&mut self, step: Vec<f64>, change: Vec<f64>) {
        let curvature = dot(&step, &change);
        if curvature > 1.0e-14 {
            self.pairs.push_back((step, change, 1.0 / curvature));
            while self.pairs.len() > self.depth {
                self.pairs.pop_front();
            }
        }
    }
}

/// Trust-region OO-pCCD; returns the final evaluation, orbitals, macro-iterations
/// and largest gradient element, as the line-search optimiser does.
pub(super) fn optimise_orbitals_trust_region(
    engine: &Engine<'_>,
    coefficients: Array2<f64>,
    mode: StepMode,
    timings: &mut PccdTimings,
) -> Result<(Evaluation, Array2<f64>, usize, f64)> {
    let options = engine.options;
    let verbose = options.verbosity > 0;
    let max_radius = options.orbital_trust_radius;
    ensure!(max_radius > 0.0, "the pCCD orbital trust radius must be positive");

    let amplitude_start = Instant::now();
    let evaluation = engine.evaluate(&coefficients)?;
    timings.amplitudes += amplitude_start.elapsed().as_secs_f64();
    let mut point = analyse(engine, evaluation, coefficients, timings)?;

    let mut radius = max_radius;
    let mut history = Lbfgs { pairs: VecDeque::new(), depth: options.orbital_history.max(1) };
    let mut pending: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut resorts = 0usize;
    let mut iterations = 0usize;
    if verbose {
        println!(
            "  pCCD orbital optimisation: trust region (max radius {max_radius}), {}",
            match mode {
                StepMode::Newton => "Newton step on the signed exact diagonal Hessian, double dogleg (PyBEST)",
                StepMode::Descent => "descent on |diagonal Hessian| + L-BFGS",
            }
        );
        println!("   iter        E (Eh)            dE        max|g|     radius   step              time/s");
    }

    let mut iteration_start = Instant::now();
    while iterations < options.max_orbital_iterations {
        iterations += 1;
        if let Some((step, old_gradient)) = pending.take() {
            let change: Vec<f64> = point.gradient.iter().zip(&old_gradient).map(|(g, o)| g - o).collect();
            history.record(step, change);
        }
        if point.largest < options.orbital_threshold {
            break;
        }

        // Keep the reference determinant dominant (PyBEST).
        if let Some(order) = aufbau_violation(&point.densities, engine.occupied) {
            ensure!(resorts < MAX_RESORTS, "pCCD natural-orbital re-sorting did not settle after {MAX_RESORTS} re-sorts");
            resorts += 1;
            let mut sorted = point.coefficients.clone();
            for (target, &source) in order.iter().enumerate() {
                let column = point.coefficients.column(engine.active.start + source).to_owned();
                sorted.column_mut(engine.active.start + target).assign(&column);
            }
            let amplitude_start = Instant::now();
            let evaluation = engine.evaluate(&sorted)?;
            timings.amplitudes += amplitude_start.elapsed().as_secs_f64();
            if verbose {
                println!(
                    "   {iterations:4}  {:18.12}  {:+.3e}  re-sorted by natural occupation (Aufbau order broken)",
                    evaluation.total_energy,
                    evaluation.total_energy - point.evaluation.total_energy
                );
            }
            point = analyse(engine, evaluation, sorted, timings)?;
            history.pairs.clear();
            pending = None;
            continue;
        }

        let proposal = match mode {
            StepMode::Newton => {
                // PyBEST: kappa = -g/h with the signed diagonal, pushed 1e-8
                // away from zero; a stationary point of either curvature.
                let shifted: Vec<f64> =
                    point.diagonal.iter().map(|&h| if h >= 0.0 { h + LEVEL_SHIFT } else { h - LEVEL_SHIFT }).collect();
                let newton: Vec<f64> = point.gradient.iter().zip(&shifted).map(|(g, h)| -g / h).collect();
                Proposal::Newton { newton, shifted }
            }
            StepMode::Descent => {
                // |h| floored, so -P^-1 g descends; the L-BFGS direction
                // replaces it when it keeps half the rate (OpenOrbitalOptimizer).
                let curvature: Vec<f64> = point.diagonal.iter().map(|h| h.abs().max(CURVATURE_FLOOR)).collect();
                let preconditioned: Vec<f64> = point.gradient.iter().zip(&curvature).map(|(g, c)| -g / c).collect();
                let rate = |d: &[f64]| -dot(d, &point.gradient) / norm(d).max(f64::MIN_POSITIVE);
                let mut direction = preconditioned.clone();
                if !history.pairs.is_empty() {
                    let quasi_newton = history.direction(&point.gradient, &curvature);
                    if dot(&quasi_newton, &point.gradient) < 0.0
                        && rate(&quasi_newton) >= MINIMUM_RELATIVE_DESCENT * rate(&preconditioned)
                    {
                        direction = quasi_newton;
                    }
                }
                Proposal::Descent { direction }
            }
        };

        let mut accepted = None;
        for _ in 0..MAX_REJECTIONS {
            let (step, predicted, kind) = proposal.step(&point.gradient, radius);
            let trial_coefficients = rotated(engine, &point.coefficients, &step);
            let amplitude_start = Instant::now();
            let trial = engine.evaluate(&trial_coefficients);
            timings.amplitudes += amplitude_start.elapsed().as_secs_f64();
            let Ok(trial) = trial else {
                radius *= SHRINK;
                continue;
            };
            let change = trial.total_energy - point.evaluation.total_energy;
            let ratio = change / predicted;
            // PyBEST's acceptance: the energy fell and the model agreed in sign.
            if change <= ENERGY_NOISE && (ratio > 0.0 || change.abs() <= ENERGY_NOISE) {
                if ratio > GROW_ABOVE {
                    radius = (radius * GROW).min(max_radius);
                } else if ratio < SHRINK_BELOW {
                    radius *= SHRINK;
                }
                accepted = Some((trial, trial_coefficients, step, change, kind));
                break;
            }
            radius *= SHRINK;
        }
        let Some((trial, trial_coefficients, step, change, kind)) = accepted else {
            bail!(
                "pCCD orbital optimisation: no acceptable step after {MAX_REJECTIONS} trust-region reductions at \
                 |g| = {:.3e} (radius {radius:.2e})",
                point.largest
            );
        };
        if verbose {
            println!(
                "   {iterations:4}  {:18.12}  {change:+.3e}  {:.3e}  {radius:.2e}  {kind:7} |s| = {:.2e}  {:7.2}",
                trial.total_energy,
                point.largest,
                norm(&step),
                iteration_start.elapsed().as_secs_f64()
            );
            iteration_start = Instant::now();
        }
        pending = Some((step, point.gradient.clone()));
        point = analyse(engine, trial, trial_coefficients, timings)?;
    }

    ensure!(
        point.largest < options.orbital_threshold,
        "pCCD orbital optimisation did not converge in {iterations} iterations; the largest gradient element was \
         {:.3e} against a threshold of {:.3e}",
        point.largest,
        options.orbital_threshold
    );
    Ok((point.evaluation, point.coefficients, iterations, point.largest))
}
