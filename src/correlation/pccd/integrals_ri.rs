//! Density-fitted backend for the pCCD integrals.
//!
//! ```text
//! (pq|rs) ~= sum_Q B(pq,Q) B(rs,Q),   B(pq,Q) = sum_P (pq|P) [V^-1/2]_PQ
//! ```
//!
//! # Why this is the production path, not an optimisation
//!
//! Every integral the pair ansatz can reach is diagonal in both pair indices,
//! so under fitting `gppqq` and `gpqpq` are Gram matrices of small objects.
//! There is no `N^4` quantity anywhere in a pCCD calculation, and the exact
//! backend's chunking exists only to emulate that.
//!
//! It also removes a restriction rather than adding an approximation: an RI-JK
//! reference retains no four-centre integrals at all, so the exact backend
//! cannot run on one. This backend can.
//!
//! # Which auxiliary basis
//!
//! A **correlation-fitting** basis (`-rifit`), not a JK-fitting one, following
//! the convention `RiMp2Options` already enforces.

use std::ops::Range;

use anyhow::{Context, Result};
use ndarray::Array2;

use crate::integrals::ri_jk::InCoreRiJk;
use crate::integrals::ri_to_mo::transform_ri_eri_block_with_memory;

use super::integral_assembly::{
    assemble_gradient_integrals, assemble_pair_matrices, PccdGradientIntegrals, DEFAULT_CHUNK,
};
use super::integral_set::PccdIntegralSet;
use super::integrals::PccdIntegrals;

/// Builds the pCCD integrals from a density-fitting domain.
pub struct FittedPccdIntegrals<'a> {
    provider: &'a InCoreRiJk,
    coefficients: &'a Array2<f64>,
    one_electron: Array2<f64>,
    active: Range<usize>,
    occupied: usize,
    max_memory_mb: usize,
    chunk: usize,
}

impl<'a> FittedPccdIntegrals<'a> {
    pub fn new(
        provider: &'a InCoreRiJk,
        coefficients: &'a Array2<f64>,
        one_electron: Array2<f64>,
        active: Range<usize>,
        occupied: usize,
        max_memory_mb: usize,
    ) -> Self {
        Self {
            provider,
            coefficients,
            one_electron,
            active,
            occupied,
            max_memory_mb,
            chunk: DEFAULT_CHUNK,
        }
    }

    /// Name of the auxiliary basis the fitting domain was built with.
    ///
    /// Reported with the result: a fitted correlation energy is meaningless
    /// without it.
    pub fn auxiliary_basis_name(&self) -> &str {
        self.provider.auxiliary_basis_name()
    }

    fn block(
        &self,
        first: Range<usize>,
        second: Range<usize>,
        third: Range<usize>,
        fourth: Range<usize>,
    ) -> Result<ndarray::Array4<f64>> {
        transform_ri_eri_block_with_memory(
            self.provider,
            self.coefficients,
            first,
            second,
            third,
            fourth,
            self.max_memory_mb,
        )
        .context("transforming a fitted pCCD integral block")
    }
}

impl<'a> PccdIntegrals for FittedPccdIntegrals<'a> {
    fn integral_set(&self) -> Result<PccdIntegralSet> {
        assemble_pair_matrices(
            self.active.clone(),
            self.occupied,
            self.one_electron.clone(),
            self.chunk,
            |a, b, c, d| self.block(a, b, c, d),
        )
    }

    fn gradient_integrals(&self) -> Result<PccdGradientIntegrals> {
        assemble_gradient_integrals(self.active.clone(), self.chunk, |a, b, c, d| {
            self.block(a, b, c, d)
        })
    }
}
