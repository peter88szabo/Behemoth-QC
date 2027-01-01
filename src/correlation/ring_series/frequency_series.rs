//! Every ring order from one eigenvalue sweep on the imaginary axis.
//!
//! With `q_a(w)` the eigenvalues of `Q(i w)`,
//!
//! ```text
//! E^(m) = (-1)^(m+1) / (2 pi m) int_0^inf dw sum_a q_a(w)^m
//! E_dRPA = 1/(2 pi) int dw sum_a [ln(1 + q_a) - q_a]
//! U_c    = dE/dl at l = 1 = -1/(2 pi) int dw sum_a q_a^2 / (1 + q_a)   (Galitskii-Migdal)
//! ```
//!
//! One diagonalisation per frequency gives all orders, so the whole series
//! costs one RPA energy. The coefficients are accumulated as
//! `E^(m) / rho^m` from the powers of `q / rho`, which stay below one and
//! cannot overflow at order 200. High orders weight `w -> 0` with a width of
//! about `(m c)^(-1/2)`, which is why the sweep is repeated on a doubled grid
//! (`GridCheck`).

use anyhow::Result;
use ndarray_linalg::{EigValsh, UPLO};
use rayon::prelude::*;

use super::driver::RingSystem;
use super::static_diagnostic::weighted_gram;
use crate::correlation::gw::{ImaginaryQuadrature, ImaginaryQuadratureOptions};
use crate::numeric::blas_threads::SingleThreadedBlas;

/// The eigenvalues of `Q(i w)` on one quadrature grid.
pub(super) struct Sweep {
    pub weights: Vec<f64>,
    /// `q_a(w_k)`, clipped at zero.
    pub eigenvalues: Vec<Vec<f64>>,
}

pub(super) struct SeriesSums {
    /// `E^(m) / rho^m`, indexed by `m`.
    pub scaled: Vec<f64>,
    pub e_drpa: f64,
    pub u_c: f64,
}

pub(super) fn sweep(system: &RingSystem, points: usize, scale: f64) -> Result<Sweep> {
    let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions { points, scale })?;
    let _single = SingleThreadedBlas::acquire();
    let eigenvalues: Result<Vec<Vec<f64>>> = quadrature
        .frequencies
        .par_iter()
        .map(|&w| {
            let weights: Vec<f64> = system.gaps.iter().map(|d| d / (d * d + w * w)).collect();
            let q = weighted_gram(system, &weights);
            Ok(q.eigvalsh(UPLO::Upper)?.iter().map(|x| x.max(0.0)).collect())
        })
        .collect();
    Ok(Sweep { weights: quadrature.weights, eigenvalues: eigenvalues? })
}

pub(super) fn series(sweep: &Sweep, rho: f64, max_order: usize) -> SeriesSums {
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut accumulated = vec![0.0; max_order + 1];
    let (mut e_drpa, mut u_c) = (0.0, 0.0);
    for (weight, values) in sweep.weights.iter().zip(&sweep.eigenvalues) {
        let mut powers: Vec<f64> = values.iter().map(|q| q / rho).collect();
        let base = powers.clone();
        for m in 2..=max_order {
            powers.iter_mut().zip(&base).for_each(|(p, b)| *p *= b);
            accumulated[m] += weight * powers.iter().sum::<f64>();
        }
        e_drpa += weight * values.iter().map(|q| q.ln_1p() - q).sum::<f64>();
        u_c += weight * values.iter().map(|q| q * q / (1.0 + q)).sum::<f64>();
    }
    let mut scaled = vec![0.0; max_order + 1];
    for m in 2..=max_order {
        let sign = if m % 2 == 0 { -1.0 } else { 1.0 };
        scaled[m] = sign * accumulated[m] / (two_pi * m as f64);
    }
    SeriesSums { scaled, e_drpa: e_drpa / two_pi, u_c: -u_c / two_pi }
}

/// `E(l) = 1/(2 pi) int sum [ln(1 + l q) - l q]`; NaN beyond the branch point.
pub(super) fn energy_of_coupling(sweep: &Sweep, lambda: f64) -> f64 {
    let mut total = 0.0;
    for (weight, values) in sweep.weights.iter().zip(&sweep.eigenvalues) {
        for q in values {
            let x = lambda * q;
            if x <= -1.0 {
                return f64::NAN;
            }
            total += weight * (x.ln_1p() - x);
        }
    }
    total / (2.0 * std::f64::consts::PI)
}

/// The coupling integrand `dE/dl = -1/(2 pi) int sum l q^2 / (1 + l q)`.
pub(super) fn coupling_integrand(sweep: &Sweep, lambda: f64) -> f64 {
    let mut total = 0.0;
    for (weight, values) in sweep.weights.iter().zip(&sweep.eigenvalues) {
        total += weight * values.iter().map(|q| lambda * q * q / (1.0 + lambda * q)).sum::<f64>();
    }
    -total / (2.0 * std::f64::consts::PI)
}
