//! A growing orthonormal subspace of the orbital-rotation space, with the
//! Hessian applied to each basis vector.
//!
//! Shared by the subspace strategies (trust-region Newton, augmented Hessian):
//! both project the Hessian onto the span of a few vectors, solve a small
//! dense problem there, and extend the span with a preconditioned residual.
//! What differs between them is only which small problem is solved, so the
//! bookkeeping lives here once.
//!
//! The subspace is kept across rejected steps at one point -- shrinking the
//! trust radius changes the small problem, not the Hessian products, so a
//! rejection costs no new `H x`.

use anyhow::Result;
use ndarray::{Array1, Array2};

use super::rotation_space::{dot, norm};
use super::second_order_step::HessianProduct;
use crate::numeric::linalg::{Backend, LinAlg};

/// Below this norm after orthogonalisation a new vector adds nothing.
const LINEAR_DEPENDENCE: f64 = 1.0e-8;

#[derive(Default)]
pub struct HessianSubspace {
    basis: Vec<Vec<f64>>,
    products: Vec<Vec<f64>>,
    /// Number of `H x` evaluated since construction.
    pub product_count: usize,
}

impl HessianSubspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.basis.len()
    }

    pub fn is_empty(&self) -> bool {
        self.basis.is_empty()
    }

    pub fn clear(&mut self) {
        self.basis.clear();
        self.products.clear();
    }

    /// Orthogonalise `vector` against the basis (twice, for stability),
    /// normalise, apply the Hessian and append. Returns `false` if the vector
    /// was linearly dependent and nothing was added.
    pub fn add(&mut self, mut vector: Vec<f64>, hessian: &mut HessianProduct) -> Result<bool> {
        for _ in 0..2 {
            for existing in &self.basis {
                let overlap = dot(existing, &vector);
                for (target, value) in vector.iter_mut().zip(existing) {
                    *target -= overlap * value;
                }
            }
        }
        let length = norm(&vector);
        if !(length > LINEAR_DEPENDENCE) {
            return Ok(false);
        }
        for value in &mut vector {
            *value /= length;
        }
        let product = hessian(&vector)?;
        self.product_count += 1;
        self.basis.push(vector);
        self.products.push(product);
        Ok(true)
    }

    /// `B^T H B`, symmetrised: the finite-difference products are symmetric
    /// only to their truncation error.
    pub fn reduced_hessian(&self) -> Array2<f64> {
        let m = self.len();
        let mut reduced = Array2::<f64>::zeros((m, m));
        for i in 0..m {
            for j in 0..=i {
                let value =
                    0.5 * (dot(&self.basis[i], &self.products[j]) + dot(&self.basis[j], &self.products[i]));
                reduced[(i, j)] = value;
                reduced[(j, i)] = value;
            }
        }
        reduced
    }

    /// `B^T v`.
    pub fn project(&self, vector: &[f64]) -> Array1<f64> {
        Array1::from_iter(self.basis.iter().map(|b| dot(b, vector)))
    }

    /// `(B c, H B c)`.
    pub fn expand(&self, coefficients: &Array1<f64>) -> (Vec<f64>, Vec<f64>) {
        let dimension = self.basis.first().map_or(0, Vec::len);
        let mut vector = vec![0.0; dimension];
        let mut product = vec![0.0; dimension];
        for (k, &c) in coefficients.iter().enumerate() {
            for (target, value) in vector.iter_mut().zip(&self.basis[k]) {
                *target += c * value;
            }
            for (target, value) in product.iter_mut().zip(&self.products[k]) {
                *target += c * value;
            }
        }
        (vector, product)
    }
}

/// Symmetric eigendecomposition of a small dense matrix, ascending.
pub fn small_eigh(matrix: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>)> {
    LinAlg::new(Backend::Auto)?.eigh(matrix)
}

/// Davidson correction `r_k / (D_k - shift)`, with the denominator kept away
/// from zero. The diagonal is the approximate analytic one, so this is a
/// preconditioner and nothing more; a guard of 0.05 Eh keeps a near-zero or
/// wrong-signed entry from turning one component into the whole vector.
pub fn precondition(residual: &[f64], diagonal: &[f64], shift: f64) -> Vec<f64> {
    residual
        .iter()
        .zip(diagonal)
        .map(|(r, d)| {
            let denominator = d - shift;
            let guarded = if denominator.abs() < 0.05 {
                0.05_f64.copysign(if denominator == 0.0 { 1.0 } else { denominator })
            } else {
                denominator
            };
            r / guarded
        })
        .collect()
}
