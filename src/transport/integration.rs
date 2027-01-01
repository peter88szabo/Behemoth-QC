//! Adaptive integration with caller-supplied physical breakpoints.
//!
//! Seed panels at chemical potentials, band edges and narrow resonances.
//! Agreement of two rules cannot detect a peak missed by both; convergence
//! with independently refined panels and eta remains a physical requirement.

use super::algebra::{norm, Matrix};
use super::observables::{CONDUCTANCE_MICROSIEMENS, HARTREE_TO_EV};
use super::{transmission, Device, Lead, Reservoir, SolveOptions};
use anyhow::{bail, ensure, Result};

/// Integrated matrix error controls, shared across all supplied panels.
#[derive(Clone, Copy, Debug)]
pub struct IntegrationOptions {
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub max_depth: usize,
    pub max_evaluations: usize,
}
impl Default for IntegrationOptions {
    fn default() -> Self {
        Self {
            absolute_tolerance: 1e-10,
            relative_tolerance: 1e-8,
            max_depth: 20,
            max_evaluations: 200_000,
        }
    }
}
/// Integral, accumulated rule-difference estimate and actual function count.
#[derive(Debug)]
pub struct Integral {
    pub value: Matrix,
    pub estimated_error: f64,
    pub evaluations: usize,
}

/// Gauss-Legendre nodes/weights on [-1,1], computed by the Legendre recurrence.
/// Orders 8 and 16 provide independent estimates without endpoint singularities.
fn rule(order: usize) -> Vec<(f64, f64)> {
    (0..order)
        .map(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (order as f64 + 0.5)).cos();
            let mut derivative = 0.0;
            for _ in 0..50 {
                let (mut p0, mut p1) = (1.0, x);
                for n in 2..=order {
                    let p = ((2 * n - 1) as f64 * x * p1 - (n - 1) as f64 * p0) / n as f64;
                    p0 = p1;
                    p1 = p;
                }
                derivative = order as f64 * (x * p1 - p0) / (x * x - 1.0);
                let delta = p1 / derivative;
                x -= delta;
                if delta.abs() < 2e-15 {
                    break;
                }
            }
            (x, 2.0 / ((1.0 - x * x) * derivative * derivative))
        })
        .collect()
}

/// Integrate finite matrix-valued data over increasing panel boundaries.
/// A failure to meet the tolerance/budget is an error, not apparent success.
/// Absolute error is shared between panels; all elements use one energy mesh.
pub fn integrate<F>(panels: &[f64], options: IntegrationOptions, mut f: F) -> Result<Integral>
where
    F: FnMut(f64) -> Result<Matrix>,
{
    ensure!(
        panels.len() >= 2
            && panels.iter().all(|v| v.is_finite())
            && panels.windows(2).all(|p| p[1] > p[0]),
        "integration panels must be finite and strictly increasing"
    );
    ensure!(
        options.absolute_tolerance.is_finite()
            && options.absolute_tolerance > 0.0
            && options.relative_tolerance.is_finite()
            && options.relative_tolerance >= 0.0
            && options.max_evaluations >= 24,
        "invalid quadrature settings"
    );
    let low = rule(8);
    let high = rule(16);
    let mut evaluations = 0;
    let mut error = 0.0;
    let mut total: Option<Matrix> = None;
    let abs = options.absolute_tolerance / (panels.len() - 1) as f64;
    let mut stack: Vec<_> = panels
        .windows(2)
        .map(|p| (p[0], p[1], abs, 0usize))
        .collect();
    while let Some((a, b, budget, depth)) = stack.pop() {
        let mut sums = Vec::new();
        for quadrature in [&low, &high] {
            let mut sum: Option<Matrix> = None;
            for &(node, weight) in quadrature {
                ensure!(
                    evaluations < options.max_evaluations,
                    "energy quadrature evaluation budget exhausted"
                );
                let val = f((a + b) * 0.5 + (b - a) * 0.5 * node)?;
                evaluations += 1;
                ensure!(
                    !val.is_empty() && val.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
                    "invalid quadrature integrand"
                );
                if let Some(ref mut s) = sum {
                    ensure!(s.dim() == val.dim(), "integrand shape changed");
                    *s += &val.mapv(|v| v * weight * (b - a) * 0.5);
                } else {
                    sum = Some(val.mapv(|v| v * weight * (b - a) * 0.5));
                }
            }
            sums.push(sum.unwrap());
        }
        let err = norm(&(&sums[1] - &sums[0]));
        if err <= budget + options.relative_tolerance * norm(&sums[1]) {
            error += err;
            if let Some(ref mut sum) = total {
                ensure!(sum.dim() == sums[1].dim(), "integrand shape changed");
                *sum += &sums[1];
            } else {
                total = Some(sums.remove(1));
            }
        } else {
            if depth >= options.max_depth {
                bail!("energy quadrature failed on [{a:.6e},{b:.6e}], estimated error {err:.3e}");
            }
            let middle = (a + b) * 0.5;
            ensure!(
                middle > a && middle < b,
                "quadrature interval cannot be subdivided"
            );
            stack.push((a, middle, budget * 0.5, depth + 1));
            stack.push((middle, b, budget * 0.5, depth + 1));
        }
    }
    Ok(Integral {
        value: total.unwrap(),
        estimated_error: error,
        evaluations,
    })
}

/// Landauer current and quadrature error in microampere. The numerical energy
/// integral is in hartree and converted to eV exactly once. Positive current
/// means source->drain electron flow times +e. `spin_degeneracy` must be 1 for
/// explicitly resolved channels, or 2 for identical channels. Finite-bias use
/// of the same H is explicitly the frozen-Hamiltonian approximation.
pub fn current(
    device: &Device,
    leads: &[&dyn Lead],
    reservoirs: &[Reservoir],
    source: usize,
    drain: usize,
    spin_degeneracy: usize,
    panels: &[f64],
    solve_options: SolveOptions,
    integration_options: IntegrationOptions,
) -> Result<(f64, f64, usize)> {
    solve_options.validate()?;
    ensure!(
        leads.iter().all(|l| l.dimension() == device.dimension()),
        "current lead/device dimensions differ"
    );
    ensure!(
        leads.len() == 2 && reservoirs.len() == 2 && source < 2 && drain < 2 && source != drain,
        "Landauer current helper requires two distinct terminals"
    );
    ensure!(
        spin_degeneracy == 1 || spin_degeneracy == 2,
        "spin degeneracy must be one or two"
    );
    for r in reservoirs {
        r.validate()?;
    }
    let result = integrate(panels, integration_options, |e| {
        let difference = reservoirs[source].occupation(e)? - reservoirs[drain].occupation(e)?;
        // Skip a matrix solve only for an exactly zero computed Fermi weight.
        // Adaptive panel validation and error accounting still run normally.
        if difference == 0.0 {
            return Ok(Matrix::zeros((1, 1)));
        }
        let t = transmission(device, leads, e, source, drain, solve_options)?;
        Ok(Matrix::from_elem((1, 1), (t * difference).into()))
    })?;
    let factor = spin_degeneracy as f64 * HARTREE_TO_EV * CONDUCTANCE_MICROSIEMENS;
    Ok((
        factor * result.value[(0, 0)].re,
        factor * result.estimated_error,
        result.evaluations,
    ))
}
