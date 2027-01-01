//! Coefficient ratios, the large-order law and the positive-moment bounds.
//!
//! `F(l) = -E(l) / l^2` is a Stieltjes function with moments
//! `mu_n = |E^(n+2)|` supported on `[0, rho]`, so the absolute ratios
//! `|E^(m)/E^(m-1)|` increase monotonically towards `rho` from below: a ratio
//! above one certifies divergence at full coupling, and ratios below one at a
//! few orders certify nothing. For a square-root branch point the ratios
//! approach `rho (1 - 3/(2m))` (Domb-Sykes), and the scaled coefficients
//! `|E^(m)| R^m m^(3/2)` approach the amplitude of the static diagnostic. The
//! bounds on the resummed energy use `E^(2)`, `E^(3)` and `rho` only and hold
//! whether or not the series converges.

use super::result::{MomentBounds, RatioTests, StaticDiagnostic};

/// Least-squares line `y = a + b x`.
fn fit_line(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let (sx, sy) = (x.iter().sum::<f64>(), y.iter().sum::<f64>());
    let sxx: f64 = x.iter().map(|v| v * v).sum();
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| a * b).sum();
    let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    ((sy - slope * sx) / n, slope)
}

/// `scaled[m] = E^(m) / rho^m`.
pub(super) fn ratio_tests(scaled: &[f64], diagnostic: &StaticDiagnostic) -> RatioTests {
    let rho = diagnostic.rho;
    let top = scaled.len() - 1;
    // Scaled ratios |E^(m)| / (rho |E^(m-1)|), tending to one.
    let ratio = |m: usize| (scaled[m] / scaled[m - 1]).abs();
    let orders: Vec<usize> = (3..=top).collect();
    let monotone = orders.windows(2).all(|w| ratio(w[1]) >= ratio(w[0]) - 1.0e-10);
    let first_ratio_above_one = orders.iter().copied().find(|&m| ratio(m) * rho > 1.0);
    let tail: Vec<usize> = orders.iter().copied().filter(|&m| m >= (2 * top / 3).max(4)).collect();
    let x: Vec<f64> = tail.iter().map(|&m| 1.0 / m as f64).collect();
    let y: Vec<f64> = tail.iter().map(|&m| ratio(m)).collect();
    let (intercept, slope) = fit_line(&x, &y);
    let selected: Vec<usize> = [10, 20, 50, 100, 200, top].iter().copied().filter(|&m| m <= top && m >= 2).collect();
    let mut checkpoints = selected.clone();
    checkpoints.dedup();
    let amplitude_ratio = checkpoints
        .iter()
        .map(|&m| (m, scaled[m].abs() * (m as f64).powf(1.5) / diagnostic.amplitude))
        .collect();
    let amplitude_ratio_multimode = checkpoints
        .iter()
        .map(|&m| {
            let estimate: f64 = diagnostic.modes.iter().map(|(value, a)| a * (value / rho).powi(m as i32)).sum();
            (m, scaled[m].abs() * (m as f64).powf(1.5) / estimate)
        })
        .collect();
    RatioTests {
        monotone,
        first_ratio_above_one,
        rho_domb_sykes: intercept * rho,
        exponent: -slope / intercept - 1.0,
        amplitude_ratio,
        amplitude_ratio_multimode,
        last_ratio: ratio(top) * rho,
    }
}

/// `g(x) = 2 (x - ln(1 + x)) / x^2`.
fn g(x: f64) -> f64 {
    if x < 1.0e-6 {
        1.0 - 2.0 * x / 3.0
    } else {
        2.0 * (x - x.ln_1p()) / (x * x)
    }
}

pub(super) fn moment_bounds(e2: f64, e3: f64, rho: f64, e_drpa: f64) -> MomentBounds {
    let (mu0, mu1) = (e2.abs(), e3);
    let lower = -(mu0 - mu1 / (1.0 + rho));
    let upper = -mu0 * mu0 / (mu0 + mu1);
    let g_rho = g(rho);
    let tolerance = 1.0e-10 * e2.abs().max(1.0);
    let satisfied = lower - tolerance <= e_drpa
        && e_drpa <= upper + tolerance
        && e2 - tolerance <= e_drpa
        && e_drpa <= g_rho * e2 + tolerance;
    MomentBounds { e2, e3, lower, upper, g_rho, satisfied, eta: e_drpa / e2 }
}
