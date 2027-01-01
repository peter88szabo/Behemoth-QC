//! Bounded, error-checked radial integration for native scalar ECP blocks.
use crate::integrals::quadrature::gauss_legendre_unit_interval;
use anyhow::{ensure, Result};
use std::sync::OnceLock;

/// Integrate all Cartesian values/derivatives on the same radial nodes. The
/// Gaussian envelope is centred at `peak` with exponent `exponent` (bohr^-2).
/// Fourteen Gaussian widths cover the tail even after supported polynomial
/// powers; initial panels are no wider than two widths, so a narrow maximum
/// cannot fall unseen between quadrature nodes. Each panel compares independent
/// 12- and 24-point Gauss-Legendre rules, bisecting on failure. Failure to meet
/// tolerance is an error, never a silently accepted integral.
pub(super) fn integrate(
    mut integrand: impl FnMut(f64) -> Vec<(f64, f64)>,
    mut log_bound: impl FnMut(f64, f64) -> f64,
    size: usize,
    exponent: f64,
    peak: f64,
    absolute: f64,
) -> Result<Vec<f64>> {
    static RULES: OnceLock<(Vec<(f64, f64)>, Vec<(f64, f64)>)> = OnceLock::new();
    let (low, high) = RULES.get_or_init(|| {
        (
            gauss_legendre_unit_interval(12),
            gauss_legendre_unit_interval(24),
        )
    });
    let width = exponent.sqrt().recip();
    let left = (peak - 14.0 * width).max(0.0);
    let right = peak + 14.0 * width;
    ensure!(
        right.is_finite() && right > left,
        "native ECP radial interval is not representable"
    );
    let panels = ((right - left) / (2.0 * width)).ceil() as usize;
    let mut pending: Vec<_> = (0..panels)
        .map(|p| {
            (
                left + (right - left) * p as f64 / panels as f64,
                left + (right - left) * (p + 1) as f64 / panels as f64,
                absolute / panels as f64,
                0usize,
            )
        })
        .collect();
    let mut result = vec![0.0; size];
    let mut evaluations = 0;
    while let Some((a, b, tolerance, depth)) = pending.pop() {
        // A rigorous envelope, rather than small sampled values, permits
        // skipping distant Gaussian tails. Across all panels, discarded
        // contributions consume at most 5% of the absolute error budget.
        if log_bound(a, b) < (0.05 * tolerance).ln() {
            continue;
        }
        let mut coarse = vec![0.0; size];
        let mut fine = vec![0.0; size];
        let mut magnitude = vec![0.0; size];
        for (rule, output, record) in [(low, &mut coarse, false), (high, &mut fine, true)] {
            for &(x, w) in rule {
                let values = integrand(a + (b - a) * x);
                ensure!(
                    values.len() == size
                        && values
                            .iter()
                            .all(|v| v.0.is_finite() && v.1.is_finite() && v.1 >= 0.0),
                    "nonfinite native ECP radial integrand"
                );
                evaluations += 1;
                for i in 0..size {
                    let v = (b - a) * w * values[i].0;
                    output[i] += v;
                    if record {
                        // Bound arithmetic noise using unsummed angular terms,
                        // not the possibly much smaller cancelled integral.
                        magnitude[i] += (b - a) * w * values[i].1;
                    }
                }
            }
        }
        let converged = (0..size).all(|i| {
            (fine[i] - coarse[i]).abs()
                <= tolerance + 3e-13 * fine[i].abs() + 128.0 * f64::EPSILON * magnitude[i]
        });
        if converged {
            for i in 0..size {
                result[i] += fine[i];
            }
        } else {
            if depth >= 14 || evaluations >= 200_000 {
                let index = (0..size)
                    .max_by(|&i, &j| {
                        (fine[i] - coarse[i])
                            .abs()
                            .total_cmp(&(fine[j] - coarse[j]).abs())
                    })
                    .unwrap_or(0);
                anyhow::bail!("native ECP radial quadrature failed to converge ({evaluations} evaluations, r={a}..{b}, component {index}, error={}, absolute budget={tolerance}, value={}, magnitude={})",
                    (fine[index]-coarse[index]).abs(), fine[index], magnitude[index]);
            }
            let mid = 0.5 * (a + b);
            pending.push((a, mid, tolerance * 0.5, depth + 1));
            pending.push((mid, b, tolerance * 0.5, depth + 1));
        }
    }
    ensure!(
        result.iter().all(|v| v.is_finite()),
        "native ECP radial integral overflow"
    );
    Ok(result)
}

/// Exact ∫₀∞ r^power exp(-exponent r²) dr, for coincident centres. `power`
/// already includes the radial Jacobian r² and the ECP convention r^(n-2).
pub(super) fn gaussian_moment(power: usize, exponent: f64) -> f64 {
    let twice_argument = power + 1;
    let gamma = if twice_argument % 2 == 0 {
        (1..twice_argument / 2).fold(1.0, |v, n| v * n as f64)
    } else {
        (0..twice_argument / 2).fold(std::f64::consts::PI.sqrt(), |v, n| v * (n as f64 + 0.5))
    };
    0.5 * gamma / exponent.powf(twice_argument as f64 * 0.5)
}
