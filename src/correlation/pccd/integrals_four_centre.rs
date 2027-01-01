//! Exact four-centre backend for the pCCD integrals.
//!
//! The validation backend and the permanent oracle for the fitted one, exactly
//! as the four-centre GW integrals remained the oracle for fitted GW. QuAcK's
//! pCCD has no density fitting anywhere, so only an exact-integral Behemoth can
//! be compared to it digit for digit.

use std::ops::Range;

use anyhow::{Context, Result};
use ndarray::Array2;

use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
use crate::molecule_integrals::PackedAoEri;

use super::integral_assembly::{
    assemble_gradient_integrals, assemble_pair_matrices, PccdGradientIntegrals, DEFAULT_CHUNK,
};
use super::integral_set::PccdIntegralSet;
use super::integrals::PccdIntegrals;

/// Builds the pCCD integrals from retained packed AO electron-repulsion integrals.
pub struct FourCentrePccdIntegrals<'a> {
    ao_eris: &'a PackedAoEri,
    coefficients: &'a Array2<f64>,
    one_electron: Array2<f64>,
    active: Range<usize>,
    occupied: usize,
    max_memory_mb: usize,
    chunk: usize,
}

impl<'a> FourCentrePccdIntegrals<'a> {
    /// `active` is the absolute molecular-orbital range of the correlated
    /// window; `occupied` counts its occupied orbitals. `one_electron` is the
    /// core Hamiltonian already in that window's molecular-orbital basis.
    pub fn new(
        ao_eris: &'a PackedAoEri,
        coefficients: &'a Array2<f64>,
        one_electron: Array2<f64>,
        active: Range<usize>,
        occupied: usize,
        max_memory_mb: usize,
    ) -> Self {
        Self {
            ao_eris,
            coefficients,
            one_electron,
            active,
            occupied,
            max_memory_mb,
            chunk: DEFAULT_CHUNK,
        }
    }

    fn block(
        &self,
        first: Range<usize>,
        second: Range<usize>,
        third: Range<usize>,
        fourth: Range<usize>,
    ) -> Result<ndarray::Array4<f64>> {
        transform_ao_eri_block_with_memory(
            self.ao_eris,
            self.coefficients,
            first,
            second,
            third,
            fourth,
            self.max_memory_mb,
        )
        .context("transforming an exact four-centre pCCD integral block")
    }
}

impl<'a> PccdIntegrals for FourCentrePccdIntegrals<'a> {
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
