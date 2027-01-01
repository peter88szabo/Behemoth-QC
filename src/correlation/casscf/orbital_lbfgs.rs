//! Limited-memory BFGS over the analytic Hessian diagonal.
//!
//! The default, and the only one of the three that is appropriate once the
//! parameter count is large.
//!
//! # Why not the dense update
//!
//! [`super::orbital_bfgs`] accumulates a full `n x n` inverse Hessian from
//! rank-two updates, so it needs of order `n` iterations before that matrix
//! means anything -- and `n` is the number of independent rotations, which is
//! 180 for propenal in STO-3G but 1188 in cc-pVDZ. Measured on the latter, the
//! dense update spent **eighty of its ninety-nine macro-iterations** moving
//! `max|g|` from 1e-2 to 1e-3, with the trust radius binding on twenty-one of
//! them: the model was not describing the surface, so the line search kept
//! having to rescue it.
//!
//! L-BFGS never forms the matrix. It re-anchors on the *current* analytic
//! diagonal every cycle and uses a short history only for the correction, so
//! the curvature it trusts is always evaluated at the orbitals it is standing
//! on rather than accumulated from ones it has left.
//!
//! This is the same scheme as pCCD's orbital optimiser
//! (`correlation/pccd/driver.rs`) and as MRCC's MCSCF (`hessgrad.f`, which
//! keeps `(s_k, y_k)` pairs with an analytic diagonal as `H0`).

use super::orbital_step::{dot, OrbitalStep};

/// L-BFGS with a bounded history of `(step, gradient change, 1 / y.s)`.
pub struct LimitedMemoryBfgs {
    history: Vec<(Vec<f64>, Vec<f64>, f64)>,
    capacity: usize,
}

impl LimitedMemoryBfgs {
    pub fn new(capacity: usize) -> Self {
        Self {
            history: Vec::new(),
            capacity: capacity.max(1),
        }
    }
}

impl OrbitalStep for LimitedMemoryBfgs {
    fn direction(&mut self, gradient: &[f64], curvature: &[f64]) -> Vec<f64> {
        // The two-loop recursion: strip the history, apply the diagonal as the
        // initial inverse Hessian, put the history back.
        let mut q_vector = gradient.to_vec();
        let mut alphas = vec![0.0f64; self.history.len()];
        for (index, (step, change, rho)) in self.history.iter().enumerate().rev() {
            let alpha = rho * dot(step, &q_vector);
            alphas[index] = alpha;
            for (target, value) in q_vector.iter_mut().zip(change) {
                *target -= alpha * value;
            }
        }
        for (value, curve) in q_vector.iter_mut().zip(curvature) {
            *value /= curve;
        }
        for (index, (step, change, rho)) in self.history.iter().enumerate() {
            let beta = rho * dot(change, &q_vector);
            let correction = alphas[index] - beta;
            for (target, value) in q_vector.iter_mut().zip(step) {
                *target += correction * value;
            }
        }
        q_vector.iter().map(|value| -value).collect()
    }

    fn record(&mut self, step: &[f64], gradient_change: &[f64]) {
        // Pairs failing the curvature condition `y.s > 0` are dropped rather
        // than stored: keeping them destroys the positive definiteness the
        // recursion assumes, and the CASSCF surface is not convex.
        let curvature_product = dot(step, gradient_change);
        if curvature_product > 1.0e-12 {
            self.history.push((
                step.to_vec(),
                gradient_change.to_vec(),
                1.0 / curvature_product,
            ));
            if self.history.len() > self.capacity {
                self.history.remove(0);
            }
        }
    }

    fn name(&self) -> &'static str {
        "L-BFGS"
    }
}
