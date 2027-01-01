//! Dense BFGS, seeded from the analytic Hessian diagonal.
//!
//! Kept because it is the better choice when the parameter count is small: it
//! accumulates a genuine approximation to the full inverse Hessian, including
//! the off-diagonal curvature that couples rotations, which a diagonal-anchored
//! method never sees. On propenal in STO-3G, 180 rotations, it converges in 22
//! macro-iterations.
//!
//! It stops being appropriate when `n` grows. The update is rank two, so the
//! matrix needs of order `n` iterations to become meaningful, and it costs
//! `n^2` to store and `n^2` per update. At 1188 rotations -- propenal in
//! cc-pVDZ -- it took 99 macro-iterations where [`super::orbital_lbfgs`]
//! anchored on fresh curvature instead.
//!
//! The crossover is a property of the system, not a bug in either method, which
//! is why both are offered.

use ndarray::Array2;

use super::orbital_step::{dot, OrbitalStep};

/// BFGS carrying the dense inverse Hessian.
pub struct DenseBfgs {
    inverse_hessian: Array2<f64>,
    seeded: bool,
}

impl DenseBfgs {
    pub fn new(dimension: usize) -> Self {
        Self {
            inverse_hessian: Array2::<f64>::eye(dimension),
            seeded: false,
        }
    }
}

impl OrbitalStep for DenseBfgs {
    fn direction(&mut self, gradient: &[f64], curvature: &[f64]) -> Vec<f64> {
        let dimension = gradient.len();
        // Seed once. Re-seeding every cycle would discard the accumulated
        // off-diagonal curvature, which is the only reason to prefer this
        // solver at all.
        if !self.seeded {
            for (index, curve) in curvature.iter().enumerate() {
                self.inverse_hessian[(index, index)] = 1.0 / curve;
            }
            self.seeded = true;
        }
        let mut direction = vec![0.0; dimension];
        for row in 0..dimension {
            let mut value = 0.0;
            for column in 0..dimension {
                value -= self.inverse_hessian[(row, column)] * gradient[column];
            }
            direction[row] = value;
        }
        direction
    }

    fn record(&mut self, step: &[f64], gradient_change: &[f64]) {
        let dimension = step.len();
        let curvature_product = dot(step, gradient_change);
        if curvature_product <= 1.0e-12 {
            return;
        }
        let mut hy = vec![0.0; dimension];
        for row in 0..dimension {
            let mut value = 0.0;
            for column in 0..dimension {
                value += self.inverse_hessian[(row, column)] * gradient_change[column];
            }
            hy[row] = value;
        }
        let yhy = dot(gradient_change, &hy);
        let factor = (curvature_product + yhy) / (curvature_product * curvature_product);
        for row in 0..dimension {
            for column in 0..dimension {
                self.inverse_hessian[(row, column)] += factor * step[row] * step[column]
                    - (hy[row] * step[column] + step[row] * hy[column]) / curvature_product;
            }
        }
    }

    fn name(&self) -> &'static str {
        "BFGS"
    }
}
