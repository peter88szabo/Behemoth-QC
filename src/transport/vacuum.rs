//! Independent weak-tunnelling checks with Gaussian Bardeen plane integrals.
//!
//! Atomic units throughout: centers and plane in bohr, exponents in bohr^-2,
//! transfer matrix elements in hartree. The normal points along positive z.
//! This evaluates the actual Gaussian tails, not a physical exponential-tail
//! correction; convergence with basis and dividing plane remains necessary.

use anyhow::{ensure, Result};

/// A Cartesian primitive with an explicit overall amplitude. The amplitude
/// must already include primitive normalization and contraction coefficients
/// exactly once. Spherical shells must be transformed using Behemoth's ordering.
#[derive(Clone, Copy, Debug)]
pub struct GaussianPrimitive {
    pub exponent: f64,
    pub center: [f64; 3],
    pub powers: [usize; 3],
    pub amplitude: f64,
}

/// Odd double factorial with (-1)!!=1, for Cartesian normalization/moments.
fn odd_factorial(n: usize) -> f64 {
    (1..=n).map(|i| (2 * i - 1) as f64).product()
}
/// Binomial coefficient evaluated multiplicatively for small shell powers.
fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |v, i| v * (n - i) as f64 / (i + 1) as f64)
}

impl GaussianPrimitive {
    /// Validate finite primitive parameters and a numerically useful shell
    /// range. Powers up to 12 per axis cover common Gaussian orbital shells.
    fn validate(&self) -> Result<()> {
        ensure!(
            self.exponent.is_finite()
                && self.exponent > 0.0
                && self.center.iter().all(|v| v.is_finite())
                && self.amplitude.is_finite()
                && self.powers.iter().all(|&l| l <= 12),
            "invalid Gaussian primitive"
        );
        Ok(())
    }
    /// Normalized primitive, with no additional contraction normalization.
    pub fn normalized(exponent: f64, center: [f64; 3], powers: [usize; 3]) -> Result<Self> {
        let mut p = Self {
            exponent,
            center,
            powers,
            amplitude: 1.0,
        };
        p.validate()?;
        let angular: usize = powers.iter().sum();
        p.amplitude = (2.0 * exponent / std::f64::consts::PI).powf(0.75)
            * ((4.0 * exponent).powi(angular as i32)
                / powers.iter().map(|&l| odd_factorial(l)).product::<f64>())
            .sqrt();
        ensure!(p.amplitude.is_finite(), "Gaussian normalization overflow");
        Ok(p)
    }
}

/// Product integral of two unnormalized one-dimensional Cartesian Gaussians.
/// The product theorem reduces shifted polynomials to even Gaussian moments.
fn transverse(l: usize, m: usize, a: f64, b: f64, alpha: f64, beta: f64) -> f64 {
    let p = alpha + beta;
    let x = (alpha * a + beta * b) / p;
    let pref = (-alpha * beta * (a - b).powi(2) / p).exp();
    let mut sum = 0.0;
    for i in 0..=l {
        for j in 0..=m {
            if (i + j) % 2 == 0 {
                let q = (i + j) / 2;
                let moment = odd_factorial(q) * std::f64::consts::PI.sqrt()
                    / (2.0_f64.powi(q as i32) * p.powf(q as f64 + 0.5));
                sum += binomial(l, i)
                    * binomial(m, j)
                    * (x - a).powi((l - i) as i32)
                    * (x - b).powi((m - j) as i32)
                    * moment;
            }
        }
    }
    pref * sum
}
/// Value and vertical derivative retaining the original primitive amplitude.
fn vertical(n: usize, w: f64, alpha: f64) -> (f64, f64) {
    let e = (-alpha * w * w).exp();
    let v = w.powi(n as i32) * e;
    let derivative = (if n == 0 {
        0.0
    } else {
        n as f64 * w.powi(n as i32 - 1)
    }) * e
        - 2.0 * alpha * w * v;
    (v, derivative)
}

/// B_ts=1/2 integral_xy (chi_t d_z chi_s-chi_s d_z chi_t) at z=plane.
/// Contracted Cartesian AOs are sums of primitives with all normalization in
/// their amplitudes. Reversing tip/sample reverses B; |B|² is unchanged.
/// For complex orbital coefficients subsequently form C_tip† B C_sample.
pub fn bardeen_plane(
    tip: &[GaussianPrimitive],
    sample: &[GaussianPrimitive],
    plane: f64,
) -> Result<f64> {
    ensure!(
        plane.is_finite() && !tip.is_empty() && !sample.is_empty(),
        "invalid Bardeen plane or empty contraction"
    );
    for p in tip.iter().chain(sample.iter()) {
        p.validate()?;
    }
    let mut sum = 0.0;
    for t in tip {
        for s in sample {
            let jx = transverse(
                t.powers[0],
                s.powers[0],
                t.center[0],
                s.center[0],
                t.exponent,
                s.exponent,
            );
            let jy = transverse(
                t.powers[1],
                s.powers[1],
                t.center[1],
                s.center[1],
                t.exponent,
                s.exponent,
            );
            let (qt, dt) = vertical(t.powers[2], plane - t.center[2], t.exponent);
            let (qs, ds) = vertical(s.powers[2], plane - s.center[2], s.exponent);
            sum += 0.5 * t.amplitude * s.amplitude * jx * jy * (qt * ds - dt * qs);
        }
    }
    ensure!(sum.is_finite(), "Bardeen integral overflow");
    Ok(sum)
}
