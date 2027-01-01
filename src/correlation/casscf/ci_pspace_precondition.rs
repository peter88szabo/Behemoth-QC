//! The P-space preconditioner for the CSF CI (Davidson-Liu with an explicit
//! block).
//!
//! Davidson's correction is `t = (M - theta)^-1 r` with `M` an easily inverted
//! approximation to `H`. The diagonal `M = D` misses every coupling. Here `M`
//! is `H` itself on the P space (the ~400 CSFs of the lowest configurations,
//! [`super::ci_guess`]) and the diagonal elsewhere:
//!
//! ```text
//! M = [ H_PP   0  ]       (M - theta)^-1 r = [ V (Lambda - theta)^-1 V^T r_P ]
//!     [  0    D_Q ]                          [ r_Q / (D_Q - theta)          ]
//! ```
//!
//! with `H_PP = V Lambda V^T` diagonalised once per solve, so a correction costs
//! `O(p^2)` beyond the diagonal one. This is the preconditioner of Olsen,
//! Jorgensen and Simons (CPL 169, 463 (1990)) that PySCF builds from its
//! P space (`fci.direct_spin1.make_pspace_precond`, 400 functions).
//!
//! Why it is needed: P-space **start** vectors are exact eigenvectors inside
//! P, so their residuals have no P component, and with the diagonal
//! preconditioner the P part of a root relaxes only through subspace mixing
//! (N2 CAS(12,12), four singlet roots: 26 Davidson iterations from the P
//! space, 17 from unit vectors). With the P block inverted exactly, the
//! correction carries the P-space response of the residual.
//!
//! Small denominators are floored at `min_denominator`, as the diagonal
//! preconditioner does (PySCF caps the inverse at 1e8).

use ndarray::{Array1, Array2};

use super::ci_guess::PSpaceHamiltonian;

/// `(M - theta)^-1` for the P-space-plus-diagonal `M`.
#[derive(Debug, Clone)]
pub struct PSpacePreconditioner {
    /// CI-basis index of each P function.
    indices: Vec<usize>,
    values: Array1<f64>,
    vectors: Array2<f64>,
    min_denominator: f64,
}

fn floored(value: f64, floor: f64) -> f64 {
    if value.abs() >= floor {
        value
    } else if value.is_sign_negative() {
        -floor
    } else {
        floor
    }
}

impl PSpacePreconditioner {
    /// From a P-space Hamiltonian and its eigensystem.
    pub fn new(pspace: &PSpaceHamiltonian, values: Array1<f64>, vectors: Array2<f64>, min_denominator: f64) -> Self {
        Self { indices: pspace.indices.clone(), values, vectors, min_denominator: min_denominator.abs().max(1.0e-14) }
    }

    /// Number of P functions.
    pub fn dimension(&self) -> usize {
        self.indices.len()
    }

    /// `(M - theta)^-1 x`; `diagonal` is the operator's full diagonal (used
    /// outside P).
    pub fn apply(&self, x: &Array1<f64>, diagonal: &Array1<f64>, theta: f64) -> Array1<f64> {
        let mut out = Array1::from_shape_fn(x.len(), |i| x[i] / floored(diagonal[i] - theta, self.min_denominator));
        let x_p = Array1::from_shape_fn(self.indices.len(), |k| x[self.indices[k]]);
        let mut y = self.vectors.t().dot(&x_p);
        for (k, value) in y.iter_mut().enumerate() {
            *value /= floored(self.values[k] - theta, self.min_denominator);
        }
        let t_p = self.vectors.dot(&y);
        for (k, &i) in self.indices.iter().enumerate() {
            out[i] = t_p[k];
        }
        out
    }
}
