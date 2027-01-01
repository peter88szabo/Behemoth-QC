//! pCCD integrals from three-index factors (pivoted Cholesky or whitened RI).
//!
//! ```text
//! (pq|rs) ~= sum_Q L^Q_pq L^Q_rs,      L^Q_pq = C_p^T L^Q C_q   (active window)
//! ```
//!
//! The factors are the [`CholeskyFactors`] CASSCF, NEVPT2 and AC already run
//! on, so a CASSCF whose active space pCCD chooses (`method = HF CASSCF[auto]`)
//! needs no second integral build. Unlike the block backends this one never
//! emulates a four-index block: with the window factors in hand every object
//! pCCD wants is a Gram product of factor columns.
//!
//! ```text
//! gppqq(p,q)      = (pq|pq) = sum_Q L[Q,pq]^2
//! gpqpq(p,q)      = (pp|qq) = sum_Q L[Q,pp] L[Q,qq]          one GEMM
//! pair_hop(u,t,p) = (ut|pp) = sum_Q L[Q,ut] L[Q,pp]          one GEMM
//! pair_open(u,t,p)= (up|tp) = sum_Q L[Q,up] L[Q,tp]          one GEMM per p
//! ```
//!
//! The window transform costs `rank n_AO^2 n_window` and is redone at each
//! orbital set; the products are `rank n^3` at most.

use std::ops::Range;

use anyhow::{ensure, Result};
use ndarray::{Array2, Array3, Axis};

use crate::correlation::ac::MoFactors;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed;

use super::integral_assembly::PccdGradientIntegrals;
use super::integral_set::PccdIntegralSet;
use super::integrals::PccdIntegrals;

/// Builds the pCCD integrals from three-index factors.
pub struct FactorPccdIntegrals<'a> {
    factors: &'a CholeskyFactors,
    coefficients: &'a Array2<f64>,
    one_electron: Array2<f64>,
    active: Range<usize>,
    occupied: usize,
}

impl<'a> FactorPccdIntegrals<'a> {
    pub fn new(
        factors: &'a CholeskyFactors,
        coefficients: &'a Array2<f64>,
        one_electron: Array2<f64>,
        active: Range<usize>,
        occupied: usize,
    ) -> Self {
        Self { factors, coefficients, one_electron, active, occupied }
    }

    /// `L[Q, p n + q]` over the active window, row-major.
    fn window_factors(&self) -> Result<Array2<f64>> {
        let window: Vec<usize> = self.active.clone().collect();
        let transformed = MoFactors::transform(self.factors, self.coefficients, &window, &window)?;
        Ok(transformed.values.as_standard_layout().into_owned())
    }
}

/// `L[Q, pp]` for every window orbital, `rank x n`.
fn diagonal_factors(values: &Array2<f64>, n: usize) -> Array2<f64> {
    Array2::from_shape_fn((values.nrows(), n), |(q, p)| values[(q, p * n + p)])
}

/// `A^T B` for row-major `A` (`k x m`) and `B` (`k x n`), threaded.
fn gram(left: &Array2<f64>, right: &Array2<f64>) -> Result<Array2<f64>> {
    let (k, m) = left.dim();
    let n = right.ncols();
    ensure!(right.nrows() == k, "factor products need the same rank on both sides");
    let mut out = vec![0.0; m * n];
    row_major_matrix_product_left_transposed(
        k,
        m,
        n,
        left.as_slice().expect("row-major"),
        right.as_slice().expect("row-major"),
        &mut out,
    );
    Ok(Array2::from_shape_vec((m, n), out)?)
}

impl<'a> PccdIntegrals for FactorPccdIntegrals<'a> {
    fn integral_set(&self) -> Result<PccdIntegralSet> {
        let n = self.active.len();
        let values = self.window_factors()?;
        let diagonal = diagonal_factors(&values, n);
        let gpqpq = gram(&diagonal, &diagonal)?;
        let mut gppqq = Array2::<f64>::zeros((n, n));
        for column in values.axis_iter(Axis(0)) {
            for p in 0..n {
                for q in 0..n {
                    let value = column[p * n + q];
                    gppqq[(p, q)] += value * value;
                }
            }
        }
        let set = PccdIntegralSet {
            one_electron: self.one_electron.clone(),
            gppqq,
            gpqpq,
            occupied: self.occupied,
        };
        set.validate()?;
        Ok(set)
    }

    fn gradient_integrals(&self) -> Result<PccdGradientIntegrals> {
        let n = self.active.len();
        let values = self.window_factors()?;
        let rank = values.nrows();
        let diagonal = diagonal_factors(&values, n);
        // (ut|pp): (n^2 x rank) (rank x n).
        let hop = gram(&values, &diagonal)?;
        let pair_hop = Array3::from_shape_vec((n, n, n), hop.into_raw_vec())?;
        // (up|tp): for each p, the columns L[Q, u p] over u.
        let mut pair_open = Array3::<f64>::zeros((n, n, n));
        for p in 0..n {
            let slab = Array2::from_shape_fn((rank, n), |(q, u)| values[(q, u * n + p)]);
            let product = gram(&slab, &slab)?;
            pair_open.index_axis_mut(Axis(2), p).assign(&product);
        }
        Ok(PccdGradientIntegrals { pair_hop, pair_open })
    }
}
