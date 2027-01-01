//! CASSCF integrals from three-index factors `(mn|ls) = sum_Q B[mn,Q] B[ls,Q]`.
//!
//! ```text
//! J[D]   = B (B^T d),                 d[mn] = D_mn (x2 off the diagonal)
//! K[D]   = sum_Q B_Q D B_Q = sum_Q (B_Q X+)(B_Q X+)^T - (B_Q X-)(B_Q X-)^T
//!          with D = X+ X+^T - X- X-^T from its eigenvalues
//! ```
//!
//! `B_Q` is factor `Q` unpacked to an AO matrix. `J` is two products in
//! AO-pair space; `K` costs `rank x n_ao^2 x rank(D)`, and `D` has low rank in
//! CASSCF (inactive or active orbitals only). Nothing four-index is formed.
//! The Cholesky factors' error bound (every integral within the threshold)
//! carries over; the RI factors, once wired, have the same layout.

use anyhow::{ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;

use super::integral_source::CasscfIntegralSource;
use crate::integrals::cholesky_eri::factors::{ao_pair_index, CholeskyFactors};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::tensor_contractions::{
    row_major_matrix_product, row_major_matrix_product_left_transposed, row_major_matrix_product_right_transposed,
};

/// Density eigenvalues below this fraction of the largest are dropped from `K`.
const DENSITY_RANK_CUTOFF: f64 = 1.0e-13;

fn packed_density(density: &Array2<f64>, out: &mut [f64]) {
    let n = density.nrows();
    for mu in 0..n {
        for nu in 0..=mu {
            let factor = if mu == nu { 1.0 } else { 2.0 };
            out[ao_pair_index(mu, nu)] = factor * 0.5 * (density[(mu, nu)] + density[(nu, mu)]);
        }
    }
}

fn unpack(packed: &[f64], n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(mu, nu)| packed[ao_pair_index(mu, nu)])
}

impl CholeskyFactors {
    fn vectors_slice(&self) -> std::borrow::Cow<'_, [f64]> {
        match self.vectors.as_slice() {
            Some(slice) => std::borrow::Cow::Borrowed(slice),
            None => std::borrow::Cow::Owned(self.vectors.as_standard_layout().iter().copied().collect()),
        }
    }

    fn coulomb_many(&self, densities: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        let n = self.number_of_aos;
        let pairs = self.number_of_pairs();
        let rank = self.rank();
        let count = densities.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        let b = self.vectors_slice();
        // d: pairs x count
        let mut d = vec![0.0; pairs * count];
        let mut column = vec![0.0; pairs];
        for (k, density) in densities.iter().enumerate() {
            ensure!(density.dim() == (n, n), "density is {:?}, factors have {n} AOs", density.dim());
            packed_density(density, &mut column);
            for p in 0..pairs {
                d[p * count + k] = column[p];
            }
        }
        let mut v = vec![0.0; rank * count];
        row_major_matrix_product_left_transposed(pairs, rank, count, &b, &d, &mut v);
        let mut j = vec![0.0; pairs * count];
        row_major_matrix_product(pairs, rank, count, &b, &v, &mut j);
        Ok((0..count)
            .map(|k| {
                let packed: Vec<f64> = (0..pairs).map(|p| j[p * count + k]).collect();
                unpack(&packed, n)
            })
            .collect())
    }

    fn exchange(&self, density: &Array2<f64>) -> Result<Array2<f64>> {
        let n = self.number_of_aos;
        let symmetric = (density + &density.t()) * 0.5;
        let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(&symmetric)?;
        let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if largest == 0.0 {
            return Ok(Array2::zeros((n, n)));
        }
        // X = V sqrt|lambda|, positive and negative parts separately.
        let mut parts: Vec<(f64, Vec<f64>, usize)> = Vec::new();
        for sign in [1.0, -1.0] {
            let kept: Vec<usize> = (0..values.len())
                .filter(|&k| sign * values[k] > DENSITY_RANK_CUTOFF * largest)
                .collect();
            if kept.is_empty() {
                continue;
            }
            let width = kept.len();
            let mut x = vec![0.0; n * width];
            for (column, &k) in kept.iter().enumerate() {
                let scale = (sign * values[k]).sqrt();
                for mu in 0..n {
                    x[mu * width + column] = scale * vectors[(mu, k)];
                }
            }
            parts.push((sign, x, width));
        }
        // W[mu, (x, Q)] = sum_nu X[nu, x] B[(mu nu), Q]: for each mu gather its
        // n factor rows, then one product; K = sum_sign sign W W^T, one product.
        let rank = self.rank();
        let b = self.vectors_slice();
        let mut k = vec![0.0; n * n];
        for (sign, x, width) in &parts {
            let width = *width;
            // X^T, k x n, row-major
            let mut xt = vec![0.0; width * n];
            for nu in 0..n {
                for c in 0..width {
                    xt[c * n + nu] = x[nu * width + c];
                }
            }
            let mut w = vec![0.0; n * width * rank];
            // Rayon tasks each call BLAS: one BLAS thread per task here.
            let blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
            w.par_chunks_mut(width * rank).enumerate().for_each(|(mu, w_mu)| {
                let mut rows = vec![0.0; n * rank];
                for nu in 0..n {
                    let pair = ao_pair_index(mu, nu);
                    rows[nu * rank..(nu + 1) * rank].copy_from_slice(&b[pair * rank..(pair + 1) * rank]);
                }
                row_major_matrix_product(width, n, rank, &xt, &rows, w_mu);
            });
            drop(blas);
            let mut product = vec![0.0; n * n];
            row_major_matrix_product_right_transposed(n, width * rank, n, &w, &w, &mut product);
            for (target, value) in k.iter_mut().zip(&product) {
                *target += sign * value;
            }
        }
        Ok(Array2::from_shape_vec((n, n), k)?)
    }
}

impl CasscfIntegralSource for CholeskyFactors {
    fn number_of_aos(&self) -> usize {
        self.number_of_aos
    }
    fn fock(&self, core_hamiltonian: &Array2<f64>, density: &Array2<f64>) -> Result<Array2<f64>> {
        let n = self.number_of_aos;
        ensure!(core_hamiltonian.dim() == (n, n), "core Hamiltonian does not match the factors");
        let coulomb = self.coulomb_many(std::slice::from_ref(density))?.remove(0);
        let exchange = self.exchange(density)?;
        Ok(core_hamiltonian + &coulomb - &(exchange * 0.5))
    }
    fn coulomb_batch(&self, densities: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        self.coulomb_many(densities)
    }
    fn describe(&self) -> String {
        match &self.auxiliary_basis {
            Some(name) => format!("RI factors ({name}, {} functions)", self.rank()),
            None => format!("Cholesky vectors (threshold {:.0e}, rank {})", self.threshold, self.rank()),
        }
    }
}
