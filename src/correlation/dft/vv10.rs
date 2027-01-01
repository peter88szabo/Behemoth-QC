//! VV10 nonlocal correlation energy and its first density derivatives.
//!
//! Atomic units throughout. For total density n and sigma=|grad n|^2,
//! omega_0=sqrt(C*sigma^2/n^4+4*pi*n/3), kappa=b*(3*pi/2)*
//! (9*pi)^(-1/6)*n^(1/6), g=omega_0*R^2+kappa, and
//! Phi(r,r')=-3/[2*g*g'*(g+g')]. The functional is
//! E_nl=beta*int(n)+1/2*int(int(n*n'*Phi)), beta=(3/b^2)^(3/4)/32.
//! The potential differentiates BOTH ends of the symmetric double integral.
//! Reference: Vydrov and Van Voorhis, JCP 133, 244103 (10.1063/1.3521275).

use anyhow::{ensure, Result};
use rayon::prelude::*;

pub(crate) mod gradient;
pub(crate) mod response;

/// Retain the same points in the SCF potential and its derivatives.
/// A point exactly at the boundary uses the retained branch.
pub(crate) const MIN_DENSITY: f64 = 1e-8;

/// Published VV10 parameters supplied by LibXC, not refitted by Behemoth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vv10Parameters {
    pub b: f64,
    pub c: f64,
}

impl Vv10Parameters {
    /// Uniform-gas counterterm in hartree per electron.
    pub(crate) fn beta(self) -> f64 {
        (3.0 / self.b.powi(2)).powf(0.75) / 32.0
    }

    /// Density-independent factor in κ = k n^(1/6), in atomic units.
    pub(crate) fn k_factor(self) -> f64 {
        self.b * 1.5 * std::f64::consts::PI * (9.0 * std::f64::consts::PI).powf(-1.0 / 6.0)
    }

    /// VV10 requires positive damping b and nonnegative gap coefficient C.
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.b.is_finite() && self.b > 0.0 && self.c.is_finite() && self.c >= 0.0,
            "invalid VV10 parameters: b must be positive and C nonnegative"
        );
        Ok(())
    }
}

/// A quadrature point carrying the total (alpha+beta) density descriptors.
#[derive(Clone, Copy, Debug)]
pub struct Vv10Point {
    pub position: [f64; 3],
    pub weight: f64,
    pub density: f64,
    pub sigma: f64,
}

/// Energy per electron and derivatives of the integrated functional at a point.
/// `vrho` and `vsigma` exclude the quadrature weight, as in LibXC/PySCF.
#[derive(Clone, Copy, Debug, Default)]
pub struct Vv10Potential {
    pub exc: f64,
    pub vrho: f64,
    pub vsigma: f64,
}

/// Evaluate the symmetric, discrete VV10 functional without an N_grid^2
/// allocation. Each worker owns one outer point; the inner sum is ordered,
/// so changing worker counts does not change summation order. The 1e-8
/// density cutoff matches the independent PySCF reference; derivatives are
/// those of the retained quadrature, away from cutoff crossings. Sigma=0
/// has an analytic finite derivative and never requires dividing by sigma.
pub fn evaluate(points: &[Vv10Point], parameters: Vv10Parameters) -> Result<Vec<Vv10Potential>> {
    parameters.validate()?;
    ensure!(
        points.iter().all(|p| p.density.is_finite()
            && p.sigma.is_finite()
            && p.sigma >= 0.0
            && p.weight.is_finite()
            && p.position.iter().all(|v| v.is_finite())),
        "nonfinite VV10 grid descriptor"
    );
    let pi43 = 4.0 * std::f64::consts::PI / 3.0;
    let k_factor = parameters.k_factor();
    let beta = parameters.beta();
    let descriptors: Vec<_> = points
        .iter()
        .enumerate()
        .filter(|(_, p)| p.density >= MIN_DENSITY && p.weight != 0.0)
        .map(|(i, p)| {
            let gap = parameters.c * (p.sigma / p.density.powi(2)).powi(2);
            let omega = (gap + pi43 * p.density).sqrt();
            let kappa = k_factor * p.density.powf(1.0 / 6.0);
            (i, omega, kappa, gap)
        })
        .collect();
    let values: Vec<_> = descriptors
        .par_iter()
        .map(|&(i, omega, kappa, gap)| {
            let p = points[i];
            let (mut f, mut u, mut w) = (0.0, 0.0, 0.0);
            for &(j, omega_j, kappa_j, _) in &descriptors {
                let q = points[j];
                let r2 = (p.position[0] - q.position[0]).powi(2)
                    + (p.position[1] - q.position[1]).powi(2)
                    + (p.position[2] - q.position[2]).powi(2);
                let g = omega * r2 + kappa;
                let gp = omega_j * r2 + kappa_j;
                let term = q.density * q.weight / (g * gp * (g + gp));
                f += term;
                let derivative = term * (1.0 / g + 1.0 / (g + gp));
                u += derivative;
                w += derivative * r2;
            }
            let f = -1.5 * f;
            // These are n*domega/dn and n*domega/dsigma respectively.
            let domega_n = (0.5 * pi43 * p.density - 2.0 * gap) / omega;
            let domega_sigma = parameters.c * p.sigma / (p.density.powi(3) * omega);
            (
                i,
                Vv10Potential {
                    exc: beta + 0.5 * f,
                    vrho: beta + f + 1.5 * (u * kappa / 6.0 + w * domega_n),
                    vsigma: 1.5 * w * domega_sigma,
                },
            )
        })
        .collect();
    let mut result = vec![Vv10Potential::default(); points.len()];
    for (i, value) in values {
        result[i] = value;
    }
    Ok(result)
}
