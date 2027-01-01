//! Truncated conjugate gradient inside a trust region (Steihaug-Toint).
//!
//! PyBEST's OO-pCCD step search (`steplength/trustregionopt.py`), with two
//! changes that matter: PyBEST applies CG to the *diagonal* Hessian, which
//! brings no curvature the preconditioner did not already have, while here CG
//! runs on the exact Hessian products; and the iteration is preconditioned by
//! the analytic diagonal (Nocedal and Wright, Algorithm 7.2 with a
//! preconditioner), so the trust region is measured in the norm
//! `||s||_M = sqrt(sum_k M_k s_k^2)`, `M_k = max(|D_k|, 0.05)`.
//!
//! CG minimises the quadratic model along conjugate directions and stops at
//! whichever comes first: the model is solved (`|r| <= eta |g|`), the step
//! leaves the region, or a direction of negative curvature appears -- in
//! which case it walks along that direction to the boundary, which is how
//! this method gets off a saddle.
//!
//! The sequence of CG directions does not depend on the radius until the
//! boundary is reached, so the Hessian products are cached by iteration
//! index and a rejected step re-runs CG with a smaller radius for free.

use anyhow::Result;

use super::rotation_space::{dot, norm};
use super::second_order_step::{
    AcceptancePolicy, HessianProduct, Proposal, SecondOrderStep, StepRequest,
};

const MAX_ITERATIONS: usize = 40;
const PRECONDITIONER_FLOOR: f64 = 0.05;

pub struct SteihaugCg {
    /// `H p_j` for the CG directions at the current point.
    cached_products: Vec<Vec<f64>>,
}

impl SteihaugCg {
    pub fn new() -> Self {
        Self {
            cached_products: Vec::new(),
        }
    }
}

impl Default for SteihaugCg {
    fn default() -> Self {
        Self::new()
    }
}

fn metric_dot(left: &[f64], right: &[f64], metric: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .zip(metric)
        .map(|((a, b), m)| a * b * m)
        .sum()
}

/// Largest `tau >= 0` with `||s + tau p||_M = radius`.
fn to_boundary(step: &[f64], direction: &[f64], metric: &[f64], radius: f64) -> f64 {
    let a = metric_dot(direction, direction, metric);
    let b = metric_dot(step, direction, metric);
    let c = metric_dot(step, step, metric) - radius * radius;
    (-b + (b * b - a * c).max(0.0).sqrt()) / a
}

impl SecondOrderStep for SteihaugCg {
    fn propose(
        &mut self,
        request: &StepRequest,
        hessian: &mut HessianProduct,
    ) -> Result<Proposal> {
        let gradient = request.gradient;
        let n = gradient.len();
        let metric: Vec<f64> = request
            .diagonal
            .iter()
            .map(|d| d.abs().max(PRECONDITIONER_FLOOR))
            .collect();
        let tolerance = norm(gradient) * norm(gradient).sqrt().min(0.1);

        let mut step = vec![0.0; n];
        let mut step_product = vec![0.0; n];
        let mut residual = gradient.to_vec();
        let mut preconditioned: Vec<f64> = residual.iter().zip(&metric).map(|(r, m)| r / m).collect();
        let mut direction: Vec<f64> = preconditioned.iter().map(|z| -z).collect();
        let mut rz = dot(&residual, &preconditioned);
        let mut on_boundary = false;

        for iteration in 0..MAX_ITERATIONS {
            if iteration == self.cached_products.len() {
                let product = hessian(&direction)?;
                self.cached_products.push(product);
            }
            let product = &self.cached_products[iteration];
            let curvature = dot(&direction, product);
            let alpha = rz / curvature;
            let leaves = curvature <= 0.0 || {
                let trial: Vec<f64> = step.iter().zip(&direction).map(|(s, p)| s + alpha * p).collect();
                metric_dot(&trial, &trial, &metric).sqrt() >= request.radius
            };
            if leaves {
                let tau = to_boundary(&step, &direction, &metric, request.radius);
                for k in 0..n {
                    step[k] += tau * direction[k];
                    step_product[k] += tau * product[k];
                }
                on_boundary = true;
                break;
            }
            for k in 0..n {
                step[k] += alpha * direction[k];
                step_product[k] += alpha * product[k];
                residual[k] += alpha * product[k];
            }
            if norm(&residual) <= tolerance {
                break;
            }
            preconditioned = residual.iter().zip(&metric).map(|(r, m)| r / m).collect();
            let rz_next = dot(&residual, &preconditioned);
            let beta = rz_next / rz;
            rz = rz_next;
            for k in 0..n {
                direction[k] = -preconditioned[k] + beta * direction[k];
            }
        }
        Ok(Proposal {
            gradient_along_step: dot(gradient, &step),
            curvature_along_step: dot(&step, &step_product),
            on_boundary,
            step,
            policy: AcceptancePolicy::TrustRegion,
        })
    }

    fn new_point(&mut self) {
        self.cached_products.clear();
    }

    fn name(&self) -> &'static str {
        "Steihaug CG"
    }
}
