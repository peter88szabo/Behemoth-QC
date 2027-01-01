//! Dense finite-alpha phAC and the finite-difference AC0 slope (development
//! and test path; guide Algorithm A, steps 6-8).
//!
//! ```text
//! E_phAC  = int_0^1 W(alpha) d alpha                 Gauss-Legendre in alpha
//! E_AC0   = 1/2 W'(0),   W'(0) ~ (-3 W(0) + 4 W(h) - W(2h)) / 2h
//! ```
//!
//! `W(alpha) = Tr{(G^alpha - G^0) g}'` with `G^alpha` from a dense ERPA solve of
//! `K^(0) + alpha K^(1)` (`response_dense`). Every node is an independent
//! `n_pairs^3` diagonalisation, so this scales like the plasmon RPA and is meant
//! for small systems: the production AC0 and ACn energies can be checked against this dense result.
//!
//! A node whose ERPA problem is unstable makes the whole integral an error,
//! labelled with the coupling strength: a finite-alpha phAC energy across an
//! instability is not a phAC energy (guide section 4.4).

use anyhow::{Context, Result};
use ndarray::Array2;

use super::integrand::integrand;
use super::kernel_dense::DenseKernels;
use super::pair_space::PairSpace;
use super::response_dense::covariance;
use crate::integrals::quadrature::gauss_legendre_unit_interval;

/// One coupling-constant node.
#[derive(Debug, Clone, Copy)]
pub struct IntegrandPoint {
    pub alpha: f64,
    pub weight: f64,
    /// `W(alpha)`.
    pub integrand: f64,
    /// Lowest eigenvalue of `K_-(alpha)`.
    pub lowest_k_minus: Option<f64>,
}

/// The dense alpha integral.
#[derive(Debug, Clone)]
pub struct DenseAcIntegral {
    /// `int_0^1 W(alpha) d alpha`.
    pub correlation: f64,
    pub points: Vec<IntegrandPoint>,
}

/// `K_+-(alpha) = K_+-^(0) + alpha K_+-^(1)`.
fn kernels_at(kernels: &DenseKernels, alpha: f64) -> (Array2<f64>, Array2<f64>) {
    (
        &kernels.zeroth.plus + &(&kernels.first.plus * alpha),
        &kernels.zeroth.minus + &(&kernels.first.minus * alpha),
    )
}

/// `W(alpha)` given the alpha = 0 covariance `G^0`.
pub fn integrand_at(
    kernels: &DenseKernels,
    pairs: &PairSpace,
    pair_coulomb: &Array2<f64>,
    covariance_zero: &Array2<f64>,
    alpha: f64,
) -> Result<(f64, Option<f64>)> {
    let (k_plus, k_minus) = kernels_at(kernels, alpha);
    let solved = covariance(&k_plus, &k_minus).with_context(|| format!("ERPA at alpha = {alpha}"))?;
    Ok((integrand(pairs, pair_coulomb, &solved.matrix, covariance_zero), solved.lowest_k_minus))
}

/// The alpha = 0 covariance `G^0`.
pub fn zero_coupling_covariance(kernels: &DenseKernels) -> Result<Array2<f64>> {
    Ok(covariance(&kernels.zeroth.plus, &kernels.zeroth.minus)
        .context("ERPA at alpha = 0 (the zeroth-order problem must be stable for a CASSCF reference)")?
        .matrix)
}

/// Full phAC: Gauss-Legendre integration of `W(alpha)` over `[0, 1]`.
pub fn dense_phac(kernels: &DenseKernels, pairs: &PairSpace, pair_coulomb: &Array2<f64>, nodes: usize) -> Result<DenseAcIntegral> {
    let covariance_zero = zero_coupling_covariance(kernels)?;
    let mut points = Vec::with_capacity(nodes);
    let mut correlation = 0.0;
    for (alpha, weight) in gauss_legendre_unit_interval(nodes) {
        let (value, lowest) = integrand_at(kernels, pairs, pair_coulomb, &covariance_zero, alpha)?;
        correlation += weight * value;
        points.push(IntegrandPoint { alpha, weight, integrand: value, lowest_k_minus: lowest });
    }
    Ok(DenseAcIntegral { correlation, points })
}

/// AC0 by the one-sided second-order difference `W'(0) ~ (-3W(0) + 4W(h) - W(2h))/2h`
/// (error `O(h^2)`); `W(0) = 0` exactly in the subtracted form.
pub fn dense_ac0_finite_difference(kernels: &DenseKernels, pairs: &PairSpace, pair_coulomb: &Array2<f64>, step: f64) -> Result<f64> {
    let covariance_zero = zero_coupling_covariance(kernels)?;
    let (w1, _) = integrand_at(kernels, pairs, pair_coulomb, &covariance_zero, step)?;
    let (w2, _) = integrand_at(kernels, pairs, pair_coulomb, &covariance_zero, 2.0 * step)?;
    let slope = (4.0 * w1 - w2) / (2.0 * step);
    Ok(0.5 * slope)
}
