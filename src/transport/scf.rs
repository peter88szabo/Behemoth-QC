//! Grand-canonical open-system SCF, using a density-to-Hamiltonian callback.
//!
//! The caller supplies the physical electrostatic boundary model and semilocal
//! XC builder. No closed-shell orbital filling or device-charge constraint is
//! imposed. The fixed-point residual is S^(1/2)(P_out-P_in)S^(1/2), rather than
//! the closed-system density/Fock commutator, which can vanish prematurely.

use super::algebra::{hermitian, metric_power, norm, solve_panel, trace, Matrix};
use super::density::{nonequilibrium_density, BoundState};
use super::integration::{current, IntegrationOptions};
use super::{Device, Lead, Reservoir, SolveOptions};
use anyhow::{bail, ensure, Result};

/// Mixing of per-spin AO density coefficients. Pulay uses the real Hermitian
/// residual inner product and falls back to damping when its history is singular.
#[derive(Clone, Copy, Debug)]
pub enum Mixing {
    Linear { fraction: f64 },
    Pulay { fraction: f64, history: usize },
}
/// Independent convergence conditions for density, Hamiltonian (hartree),
/// and current (microampere). Pole/energy/eta convergence is separate.
#[derive(Clone, Copy, Debug)]
pub struct ScfOptions {
    pub max_iterations: usize,
    pub density_tolerance: f64,
    pub hamiltonian_tolerance: f64,
    pub current_tolerance: f64,
    pub mixing: Mixing,
    pub pole_order: usize,
    pub reference_lead: usize,
    pub overlap_floor: f64,
    pub solver: SolveOptions,
    pub quadrature: IntegrationOptions,
    pub print_iterations: bool,
}
impl Default for ScfOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            density_tolerance: 1e-8,
            hamiltonian_tolerance: 1e-8,
            current_tolerance: 1e-7,
            mixing: Mixing::Linear { fraction: 0.2 },
            pole_order: 64,
            reference_lead: 1,
            overlap_floor: 1e-10,
            solver: SolveOptions::default(),
            quadrature: IntegrationOptions::default(),
            print_iterations: false,
        }
    }
}
/// Per-iteration diagnostics, summed over explicitly evaluated alpha/beta.
#[derive(Clone, Debug)]
pub struct ScfIteration {
    pub iteration: usize,
    pub density_residual: f64,
    pub hamiltonian_change: f64,
    pub current_microampere: f64,
    pub current_change: f64,
    pub electron_count: f64,
}
/// Converged fixed point, with Hamiltonians and output densities agreeing to
/// the requested density tolerance. Exhausting the iteration limit is an error.
#[derive(Debug)]
pub struct ScfResult {
    pub hamiltonians: [Matrix; 2],
    pub densities: [Matrix; 2],
    pub history: Vec<ScfIteration>,
}

/// Pulay extrapolation of two-spin damped trial densities. An ill-conditioned history
/// or very large coefficients returns None so the caller can damp safely.
fn extrapolate(outputs: &[[Matrix; 2]], residuals: &[[Matrix; 2]]) -> Option<[Matrix; 2]> {
    let n = outputs.len();
    if n < 2 {
        return None;
    }
    let mut b = Matrix::zeros((n + 1, n + 1));
    let mut rhs = Matrix::zeros((n + 1, 1));
    rhs[(n, 0)] = (-1.0).into();
    for i in 0..n {
        for j in 0..n {
            let value: f64 = (0..2)
                .map(|s| {
                    residuals[i][s]
                        .iter()
                        .zip(&residuals[j][s])
                        .map(|(a, c)| (a.conj() * c).re)
                        .sum::<f64>()
                })
                .sum();
            b[(i, j)] = value.into();
        }
        b[(i, n)] = (-1.0).into();
        b[(n, i)] = (-1.0).into();
    }
    // Residual directions become nearly dependent near a fixed point (and
    // exactly dependent for a one-level charging model). Scale the Gram block
    // before applying a relative Tikhonov regularizer. This solves
    // min ||sum_i c_i r_i||²/scale + lambda ||c||², subject to sum_i c_i=1.
    // Increase lambda only when the coefficients would exceed the safeguard.
    // Rejecting the entire history in that case can permanently reduce weakly
    // damped, slowly varying residuals to linear mixing: their unconstrained
    // extrapolation needs large coefficients precisely because the inputs are
    // close together. A bounded regularized step can still use that history.
    // Regularization also handles a singular augmented system;
    // the actual density/H/current residuals, not this model norm, still decide
    // convergence. The coefficient bound below remains a separate safeguard.
    let scale = (0..n).map(|i| b[(i, i)].re).fold(0.0, f64::max);
    if !scale.is_finite() || scale <= f64::MIN_POSITIVE {
        return None;
    }
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] /= scale;
        }
    }
    let coefficients = (0..=10).find_map(|step| {
        let mut regularized = b.clone();
        let lambda = 10_f64.powi(step - 10);
        for i in 0..n {
            regularized[(i, i)].re += lambda;
        }
        let candidate = solve_panel(&regularized, &rhs).ok()?;
        candidate
            .iter()
            .take(n)
            .all(|v| {
                v.re.is_finite() && v.im.is_finite() && v.re.abs() <= 10.0 && v.im.abs() <= 1e-8
            })
            .then_some(candidate)
    })?;
    let mut out = [
        Matrix::zeros(outputs[0][0].dim()),
        Matrix::zeros(outputs[0][1].dim()),
    ];
    for i in 0..n {
        for s in 0..2 {
            out[s] += &outputs[i][s].mapv(|v| v * coefficients[(i, 0)].re);
        }
    }
    Some(out)
}

/// Converge finite-bias alpha/beta densities against a physical AO Hamiltonian
/// builder. Both lead sets must contain two terminals in identical label order.
/// The callback receives COMPLEX per-spin density coefficients. Semilocal real
/// Gaussian Coulomb/XC builds use their real parts; the solver retains phases.
///
/// Converge an open equilibrium reference first, then reuse the nearby bias
/// density. `build` must apply electrode boundary potentials and Hartree/XC
/// exactly once, using the reference construction in the notes. It must not
/// diagonalize and refill orbitals to impose a closed-system electron count.
pub fn solve_open_scf<F>(
    overlap: &Matrix,
    initial: [Matrix; 2],
    leads: [&[&dyn Lead]; 2],
    reservoirs: &[Reservoir],
    panels: &[f64],
    bound_states: [&[BoundState]; 2],
    options: ScfOptions,
    mut build: F,
) -> Result<ScfResult>
where
    F: FnMut(&[Matrix; 2]) -> Result<[Matrix; 2]>,
{
    let sqrt = metric_power(overlap, 0.5, options.overlap_floor)?;
    let inverse_sqrt = metric_power(overlap, -0.5, options.overlap_floor)?;
    ensure!(
        leads.iter().all(|l| l.len() == 2) && reservoirs.len() == 2,
        "open SCF currently requires two contacts per spin"
    );
    ensure!(
        options.max_iterations > 0
            && [
                options.density_tolerance,
                options.hamiltonian_tolerance,
                options.current_tolerance
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0),
        "invalid SCF convergence controls"
    );
    let (fraction, capacity) = match options.mixing {
        Mixing::Linear { fraction } => (fraction, 0),
        Mixing::Pulay { fraction, history } => (fraction, history),
    };
    ensure!(
        fraction.is_finite() && fraction > 0.0 && fraction <= 1.0 && capacity <= 30,
        "invalid density mixing settings"
    );
    let mut input = initial;
    for p in &input {
        hermitian(p, "initial transport density")?;
        ensure!(p.dim() == overlap.dim(), "initial density shape mismatch");
    }
    let mut history = Vec::new();
    let mut old_h: Option<[Matrix; 2]> = None;
    let mut old_current = None;
    let mut output_history = Vec::new();
    let mut residual_history = Vec::new();
    for iteration in 1..=options.max_iterations {
        let h = build(&input)?;
        let mut output = input.clone();
        let mut residual = input.clone();
        let mut total_current = 0.0;
        for s in 0..2 {
            let d = Device::new(h[s].clone(), overlap.clone(), options.overlap_floor)?;
            output[s] = nonequilibrium_density(
                &d,
                leads[s],
                reservoirs,
                options.reference_lead,
                options.pole_order,
                panels,
                bound_states[s],
                options.solver,
                options.quadrature,
            )?
            .density;
            residual[s] = sqrt.dot(&(&output[s] - &input[s])).dot(&sqrt);
            total_current += current(
                &d,
                leads[s],
                reservoirs,
                0,
                1,
                1,
                panels,
                options.solver,
                options.quadrature,
            )?
            .0;
        }
        let density_residual = ((norm(&residual[0]).powi(2) + norm(&residual[1]).powi(2))
            / (2 * overlap.nrows()) as f64)
            .sqrt();
        // Compare Hamiltonians in the orthonormal metric, with the same
        // per-spin/per-orbital RMS normalization as the density residual.
        let hamiltonian_change = old_h.as_ref().map_or(f64::INFINITY, |old| {
            ((0..2)
                .map(|s| norm(&inverse_sqrt.dot(&(&h[s] - &old[s])).dot(&inverse_sqrt)).powi(2))
                .sum::<f64>()
                / (2 * overlap.nrows()) as f64)
                .sqrt()
        });
        let current_change =
            old_current.map_or(f64::INFINITY, |old: f64| (total_current - old).abs());
        let electron_count = output.iter().map(|p| trace(&p.dot(overlap)).re).sum();
        history.push(ScfIteration {
            iteration,
            density_residual,
            hamiltonian_change,
            current_microampere: total_current,
            current_change,
            electron_count,
        });
        if options.print_iterations {
            println!("  NEGF SCF {iteration:3}: dP={density_residual:.3e} dH={hamiltonian_change:.3e} Eh I={total_current:+.7e} uA dI={current_change:.3e} N={electron_count:.8}");
        }
        if density_residual < options.density_tolerance
            && hamiltonian_change < options.hamiltonian_tolerance
            && current_change < options.current_tolerance
        {
            return Ok(ScfResult {
                hamiltonians: h,
                densities: output,
                history,
            });
        }
        // Anderson/Pulay mixing acts on a CONSISTENT history of damped maps:
        // P_trial,i = (1-alpha) P_in,i + alpha P_out,i. Extrapolate these with
        // coefficients minimizing the corresponding metric-density residuals.
        // Mixing an extrapolated output with only the latest input instead
        // breaks that history pairing and can reintroduce charge sloshing in
        // a stiff open Hartree problem. Linear fallback uses the same map.
        let mut trial = [
            input[0].mapv(|v| v * (1.0 - fraction)) + output[0].mapv(|v| v * fraction),
            input[1].mapv(|v| v * (1.0 - fraction)) + output[1].mapv(|v| v * fraction),
        ];
        if capacity >= 2 {
            output_history.push(trial.clone());
            residual_history.push(residual);
            if output_history.len() > capacity {
                output_history.remove(0);
                residual_history.remove(0);
            }
            if let Some(extrapolated) = extrapolate(&output_history, &residual_history) {
                trial = extrapolated;
            }
        }
        input = trial;
        old_h = Some(h);
        old_current = Some(total_current);
    }
    let last = history.last().unwrap();
    bail!("open-system SCF did not converge after {} cycles: density {:.3e}, Hamiltonian {:.3e}, current {:.3e} microampere",options.max_iterations,last.density_residual,last.hamiltonian_change,last.current_change)
}
