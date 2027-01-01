//! The first-order kernels in the basis of the alpha = 0 modes.
//!
//! The zeroth-order ERPA problem is block diagonal; its modes `U = X+Y`,
//! `V = X-Y` (`U^T V = 1`, so also `V U^T = 1`) turn `K^(0)` and `P0 = w^2 + K_-^(0) K_+^(0)`
//! diagonal:
//!
//! ```text
//! K_-^(0) = U Omega U^T,   K_+^(0) = V Omega V^T,   P0^-1 = U (Omega^2 + w^2)^-1 V^T.
//! ```
//!
//! Both AC0 and ACn therefore only ever need the first-order kernels in that
//! basis,
//!
//! ```text
//! M_- = V^T K_-^(1) V,      M_+ = U^T K_+^(1) U,
//! ```
//!
//! plus quantities with one pair index transformed by `U^T` (the energy matrix
//! `g` on both sides, the factor matrices `D` on one). `U`, `V` are block
//! diagonal, so every transform here is a sequence of small block products,
//! `O(n_pairs^2 x block size)`.

use ndarray::{s, Array2};

use super::response_dense::symmetrised;
use super::zero_coupling::{BlockModes, ZeroCoupling};

/// Which block-diagonal mode matrix.
#[derive(Clone, Copy, Debug)]
pub enum ModeBasis {
    /// `U = X + Y`
    U,
    /// `V = X - Y`
    V,
}

/// `M_- = V^T K_-^(1) V` and `M_+ = U^T K_+^(1) U` (both symmetric).
#[derive(Debug, Clone)]
pub struct ModeKernels {
    pub minus: Array2<f64>,
    pub plus: Array2<f64>,
}

impl ModeKernels {
    /// Transforms the (symmetrised) first-order kernels.
    pub fn new(zero: &ZeroCoupling, first_plus: &Array2<f64>, first_minus: &Array2<f64>) -> Self {
        Self {
            minus: congruence(zero, &symmetrised(first_minus), ModeBasis::V),
            plus: congruence(zero, &symmetrised(first_plus), ModeBasis::U),
        }
    }
}

/// `T^T M T`, `T` = the block-diagonal `U` or `V` (row-major result, so it
/// can go straight into CBLAS).
pub fn congruence(zero: &ZeroCoupling, matrix: &Array2<f64>, basis: ModeBasis) -> Array2<f64> {
    let rows = transform_rows(zero, matrix, basis);
    transform_rows(zero, &rows.t().to_owned(), basis).t().as_standard_layout().into_owned()
}

/// `T^T X` for a pair x anything matrix `X`, block by block.
pub fn transform_rows(zero: &ZeroCoupling, matrix: &Array2<f64>, basis: ModeBasis) -> Array2<f64> {
    let mut work = matrix.as_standard_layout().into_owned();
    for block in &zero.blocks {
        if let BlockModes::Dense { start, u, v, .. } = block {
            let q = match basis {
                ModeBasis::U => u,
                ModeBasis::V => v,
            };
            let size = q.ncols();
            let rows = work.slice(s![*start..start + size, ..]).to_owned();
            work.slice_mut(s![*start..start + size, ..]).assign(&q.t().dot(&rows));
        }
    }
    work
}
