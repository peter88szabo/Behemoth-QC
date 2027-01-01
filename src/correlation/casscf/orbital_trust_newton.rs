//! Trust-region Newton, solved in a Davidson subspace of Hessian products.
//!
//! The scheme of MRCC's default MCSCF optimiser (`qscf = AugHessG`,
//! `hessgrad.f`: `mk_stepvector` -> `build_red_hessian` -> `aug_hess_method`),
//! which despite its name is a level-shifted Newton step (More and Sorensen),
//! not an eigenvector-following one:
//!
//! ```text
//! (H - mu) x = -g,     mu <= min(0, lambda_min(H)),     ||x|| <= radius
//! ```
//!
//! with `mu = 0` whenever the Newton step is inside the radius and `H` is
//! positive definite, and otherwise the `mu` that puts the step on the
//! boundary. A negative eigenvalue of `H` -- a saddle, which is what the
//! line-search L-BFGS spends twenty-five macro-iterations crawling across on
//! propenal/cc-pVDZ -- makes `mu` negative enough that the step follows the
//! negative-curvature direction out to the radius instead of creeping.
//!
//! # The subspace
//!
//! `H` is never formed. The first basis vector is `g/|g|`; each further one is
//! the Davidson correction `r / (D - mu)` of the current residual
//! `r = H x - mu x + g`. The small problem is solved exactly by diagonalising
//! `B^T H B`. Iteration stops when `|r| <= eta |g|` with the inexact-Newton
//! forcing term `eta = min(0.1, sqrt|g|)` (Eisenstat-Walker), which keeps early
//! steps cheap and still gives superlinear convergence at the end.
//!
//! A rejected step keeps the subspace: a smaller radius changes `mu`, not the
//! products.

use anyhow::Result;
use ndarray::Array1;

use super::orbital_subspace::{precondition, small_eigh, HessianSubspace};
use super::rotation_space::{dot, norm};
use super::second_order_step::{
    AcceptancePolicy, HessianProduct, Proposal, SecondOrderStep, StepRequest,
};

/// Largest subspace built at one point.
const MAX_SUBSPACE: usize = 40;

pub struct TrustRegionNewton {
    subspace: HessianSubspace,
}

impl TrustRegionNewton {
    pub fn new() -> Self {
        Self {
            subspace: HessianSubspace::new(),
        }
    }
}

impl Default for TrustRegionNewton {
    fn default() -> Self {
        Self::new()
    }
}

/// The level-shifted step in the eigenbasis of the reduced Hessian.
///
/// Returns the subspace coefficients and the shift.
fn constrained_step(
    eigenvalues: &Array1<f64>,
    eigenvectors: &ndarray::Array2<f64>,
    projected_gradient: &Array1<f64>,
    radius: f64,
) -> (Array1<f64>, f64) {
    let m = eigenvalues.len();
    // beta_i = v_i . (-b)
    let beta: Vec<f64> = (0..m)
        .map(|i| -eigenvectors.column(i).dot(projected_gradient))
        .collect();
    let length_at = |mu: f64| -> f64 {
        beta.iter()
            .zip(eigenvalues.iter())
            .map(|(b, l)| (b / (l - mu)).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let coefficients_at = |mu: f64| -> Array1<f64> {
        let mut c = Array1::<f64>::zeros(m);
        for i in 0..m {
            let weight = beta[i] / (eigenvalues[i] - mu);
            c.scaled_add(weight, &eigenvectors.column(i));
        }
        c
    };

    let lowest = eigenvalues[0];
    if lowest > 0.0 && length_at(0.0) <= radius {
        return (coefficients_at(0.0), 0.0);
    }
    // The boundary solution: mu below min(lambda_min, 0) with ||x(mu)|| = r.
    // ||x|| increases monotonically as mu rises towards lambda_min.
    let upper = lowest.min(0.0);
    let gradient_norm = projected_gradient.dot(projected_gradient).sqrt();
    let mut low = upper - gradient_norm / radius - 1.0e-12;
    let mut high = upper - 1.0e-12 * (1.0 + upper.abs());
    if length_at(high) < radius {
        // Hard case: the gradient has (almost) no component along the lowest
        // eigenvector, so no shift reaches the boundary. Take the shift at the
        // pole and fill the remaining length along that eigenvector.
        let mut c = Array1::<f64>::zeros(m);
        for i in 0..m {
            if eigenvalues[i] - lowest > 1.0e-10 {
                c.scaled_add(beta[i] / (eigenvalues[i] - lowest), &eigenvectors.column(i));
            }
        }
        let remaining = (radius * radius - c.dot(&c)).max(0.0).sqrt();
        c.scaled_add(remaining, &eigenvectors.column(0));
        return (c, lowest);
    }
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if length_at(middle) > radius {
            high = middle;
        } else {
            low = middle;
        }
        if (high - low) <= 1.0e-14 * (1.0 + low.abs()) {
            break;
        }
    }
    (coefficients_at(low), low)
}

impl SecondOrderStep for TrustRegionNewton {
    fn propose(
        &mut self,
        request: &StepRequest,
        hessian: &mut HessianProduct,
    ) -> Result<Proposal> {
        let gradient = request.gradient;
        let gradient_norm = norm(gradient);
        let tolerance = gradient_norm * gradient_norm.sqrt().min(0.1);
        if self.subspace.is_empty() {
            let start: Vec<f64> = gradient.iter().map(|g| g / gradient_norm).collect();
            self.subspace.add(start, hessian)?;
        }
        loop {
            let reduced = self.subspace.reduced_hessian();
            let (eigenvalues, eigenvectors) = small_eigh(&reduced)?;
            let projected = self.subspace.project(gradient);
            let (coefficients, shift) =
                constrained_step(&eigenvalues, &eigenvectors, &projected, request.radius);
            let (step, product) = self.subspace.expand(&coefficients);
            let residual: Vec<f64> = product
                .iter()
                .zip(&step)
                .zip(gradient)
                .map(|((hx, x), g)| hx - shift * x + g)
                .collect();
            let done = norm(&residual) <= tolerance || self.subspace.len() >= MAX_SUBSPACE;
            if done
                || !self
                    .subspace
                    .add(precondition(&residual, request.diagonal, shift), hessian)?
            {
                return Ok(Proposal {
                    gradient_along_step: dot(gradient, &step),
                    curvature_along_step: dot(&step, &product),
                    on_boundary: shift < 0.0,
                    step,
                    policy: AcceptancePolicy::TrustRegion,
                });
            }
        }
    }

    fn new_point(&mut self) {
        self.subspace.clear();
    }

    fn name(&self) -> &'static str {
        "trust-region Newton"
    }
}
