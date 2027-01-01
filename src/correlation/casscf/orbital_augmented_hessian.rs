//! Augmented-Hessian step, the PySCF CIAH / Psi4 AH scheme.
//!
//! The step is the lowest eigenvector of the augmented Hessian
//!
//! ```text
//! [ 0   g^T ] [ 1 ]       [ 1 ]
//! [ g   H   ] [ x ]  = w  [ x ]      =>   (H - w) x = -g,   w <= 0
//! ```
//!
//! so it is a Newton step level-shifted by the (non-positive) eigenvalue `w`
//! rather than by a shift chosen to hit a radius. Near convergence `w -> 0`
//! and it becomes Newton; far from it, or at a saddle, `w` is negative and
//! the step bends towards the lowest-curvature direction. The eigenproblem is
//! solved by Davidson in the same subspace as
//! [`super::orbital_trust_newton`] (`soscf/ciah.py::davidson_cc`, preconditioner
//! `1/(D - w)`); the root taken is the lowest one whose first component is at
//! least 0.1, as in PySCF's `_regular_step`, since a vanishing first
//! component means the step is being scaled up without bound.
//!
//! The radius is enforced by scaling the step afterwards, as PySCF's
//! `max_stepsize` and Psi4's `MCSCF_MAX_ROT` do -- which is the one real
//! difference from the trust-region Newton step, where the radius sets the
//! shift.

use anyhow::Result;
use ndarray::{s, Array1, Array2};

use super::orbital_subspace::{precondition, small_eigh, HessianSubspace};
use super::rotation_space::{dot, norm};
use super::second_order_step::{
    AcceptancePolicy, HessianProduct, Proposal, SecondOrderStep, StepRequest,
};

const MAX_SUBSPACE: usize = 40;
/// Smallest acceptable first component of the augmented eigenvector.
const MINIMUM_LEADING_COMPONENT: f64 = 0.1;

pub struct AugmentedHessian {
    subspace: HessianSubspace,
}

impl AugmentedHessian {
    pub fn new() -> Self {
        Self {
            subspace: HessianSubspace::new(),
        }
    }
}

impl Default for AugmentedHessian {
    fn default() -> Self {
        Self::new()
    }
}

impl SecondOrderStep for AugmentedHessian {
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
            let m = self.subspace.len();
            let reduced = self.subspace.reduced_hessian();
            let projected = self.subspace.project(gradient);
            let mut augmented = Array2::<f64>::zeros((m + 1, m + 1));
            augmented.slice_mut(s![1.., 1..]).assign(&reduced);
            for i in 0..m {
                augmented[(0, i + 1)] = projected[i];
                augmented[(i + 1, 0)] = projected[i];
            }
            let (values, vectors) = small_eigh(&augmented)?;
            let root = (0..=m)
                .find(|&k| vectors[(0, k)].abs() >= MINIMUM_LEADING_COMPONENT)
                .unwrap_or(0);
            let shift = values[root];
            let leading = vectors[(0, root)];
            let coefficients: Array1<f64> = vectors.slice(s![1.., root]).mapv(|v| v / leading);
            let (step, product) = self.subspace.expand(&coefficients);
            let residual: Vec<f64> = product
                .iter()
                .zip(&step)
                .zip(gradient)
                .map(|((hx, x), g)| hx - shift * x + g)
                .collect();
            let done = norm(&residual) <= tolerance || m >= MAX_SUBSPACE;
            if done
                || !self
                    .subspace
                    .add(precondition(&residual, request.diagonal, shift), hessian)?
            {
                let length = norm(&step);
                let alpha = if length > request.radius {
                    request.radius / length
                } else {
                    1.0
                };
                return Ok(Proposal {
                    gradient_along_step: alpha * dot(gradient, &step),
                    curvature_along_step: alpha * alpha * dot(&step, &product),
                    on_boundary: alpha < 1.0,
                    step: step.iter().map(|v| alpha * v).collect(),
                    policy: AcceptancePolicy::TrustRegion,
                });
            }
        }
    }

    fn new_point(&mut self) {
        self.subspace.clear();
    }

    fn name(&self) -> &'static str {
        "augmented Hessian"
    }
}
