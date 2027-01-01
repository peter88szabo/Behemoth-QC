//! AO to MO transformation of Coulomb-metric three-index factors.
//! Each auxiliary slice is transformed with the chosen left and right
//! orbital coefficients. Their product recovers the fitted two-electron integral.
use anyhow::{ensure, Result};
use ndarray::parallel::prelude::*;
use ndarray::{Array2, Array4, Axis};

use crate::integrals::cholesky_eri::{ao_pair_index, CholeskyFactors};
use crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed;

/// `L^Q_pq` for `p` in `left`, `q` in `right` (MO indices of the orbital basis).
#[derive(Debug, Clone)]
pub struct MoFactors {
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    /// `values[Q, l * right.len() + r]`.
    pub values: Array2<f64>,
}

impl MoFactors {
    /// Transforms AO factors to the orbitals `orbitals[:, left]` x `orbitals[:, right]`.
    pub fn transform(
        factors: &CholeskyFactors,
        orbitals: &Array2<f64>,
        left: &[usize],
        right: &[usize],
    ) -> Result<Self> {
        let n_ao = factors.number_of_aos;
        ensure!(
            orbitals.nrows() == n_ao,
            "the factors cover {n_ao} AOs, the orbitals {}",
            orbitals.nrows()
        );
        let rank = factors.rank();
        let c_left = orbitals.select(Axis(1), left);
        let c_right = orbitals.select(Axis(1), right);
        let (n_left, n_right) = (left.len(), right.len());

        // Factor-major copy: one contiguous AO-pair row per factor.
        let by_factor = factors.vectors.t().as_standard_layout().into_owned();

        let mut values = Array2::<f64>::zeros((rank, n_left * n_right));
        values
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(q, mut row)| {
                let packed = by_factor.row(q);
                let mut ao = Array2::<f64>::zeros((n_ao, n_ao));
                for mu in 0..n_ao {
                    for nu in 0..=mu {
                        let value = packed[ao_pair_index(mu, nu)];
                        ao[(mu, nu)] = value;
                        ao[(nu, mu)] = value;
                    }
                }
                let half = ao.dot(&c_right); // n_ao x n_right
                let full = c_left.t().dot(&half); // n_left x n_right
                for l in 0..n_left {
                    for r in 0..n_right {
                        row[l * n_right + r] = full[(l, r)];
                    }
                }
            });
        Ok(Self { left: left.to_vec(), right: right.to_vec(), values })
    }

    /// Number of factors `Q`.
    pub fn rank(&self) -> usize {
        self.values.nrows()
    }

    /// `L^Q_{left[l], right[r]}` by list positions.
    #[inline]
    pub fn get(&self, q: usize, l: usize, r: usize) -> f64 {
        self.values[(q, l * self.right.len() + r)]
    }

    /// The dense four-index MO integrals `(pq|rs)` over `left x right x left x right`
    /// (`O(n^4)` memory: development path and tests only), from one threaded
    /// GEMM `L^T L`.
    pub fn dense_four_index(&self) -> Array4<f64> {
        let (n_left, n_right) = (self.left.len(), self.right.len());
        let pairs = n_left * n_right;
        let rank = self.rank();
        let factors = self.values.as_standard_layout();
        let mut product = vec![0.0; pairs * pairs];
        row_major_matrix_product_left_transposed(
            rank,
            pairs,
            pairs,
            factors.as_slice().expect("standard layout"),
            factors.as_slice().expect("standard layout"),
            &mut product,
        );
        Array4::from_shape_vec((n_left, n_right, n_left, n_right), product)
            .expect("pair x pair product reshapes to four indices")
    }
}
