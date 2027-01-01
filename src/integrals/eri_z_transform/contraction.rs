//! Apply the Boys moment functional before the last polynomial product.

use super::polynomial::{Poly, CAPACITY};

/// Worker-private shifted Boys contractions for reusable Z-axis moments.
/// weights[z][k] = sum_j Z_z[j] F_(k+j). Only k+degree(Z_z)<=L is needed.
#[derive(Default)]
pub(super) struct BoysContractions {
    weights: Vec<[f64; CAPACITY]>,
}

impl BoysContractions {
    pub fn prepare(&mut self, z_moments: &[Poly], total: usize, boys: &[f64]) {
        assert!(total < CAPACITY && boys.len() > total);
        self.weights.resize(z_moments.len(), [0.0; CAPACITY]);
        for (z, weights) in z_moments.iter().zip(&mut self.weights) {
            assert!(z.degree <= total);
            for (shift, weight) in weights[..=total - z.degree].iter_mut().enumerate() {
                *weight = z.coefficients[..=z.degree]
                    .iter()
                    .zip(&boys[shift..])
                    .map(|(a, b)| a * b)
                    .sum();
            }
        }
    }

    pub fn contract(&self, x: &Poly, y: &Poly, z_index: usize) -> f64 {
        // Evaluate sum_i X_i sum_j Y_j W_(i+j), without materializing X*Y.
        // The Hankel weights are symmetric in X,Y; use the shorter outer sum.
        let (outer, inner) = if x.degree <= y.degree { (x, y) } else { (y, x) };
        let weights = &self.weights[z_index][..=outer.degree + inner.degree];
        let inner_coefficients = &inner.coefficients[..=inner.degree];
        let mut result = 0.0;
        for (i, &coefficient) in outer.coefficients[..=outer.degree].iter().enumerate() {
            let row = &weights[i..i + inner_coefficients.len()];
            let value: f64 = inner_coefficients.iter().zip(row).map(|(a, b)| a * b).sum();
            result += coefficient * value;
        }
        result
    }
}
