//! The unrelaxed difference density `T` and the AO-basis transforms.
//!
//! `T` is the part of the excited-state density difference that follows
//! directly from the transition vectors, before orbital relaxation. Furche
//! Eq. (20):
//!
//! ```text
//! T_ij = -1/2 sum_a [ (X+Y)_ia (X+Y)_ja + (X-Y)_ia (X-Y)_ja ]
//! T_ab = +1/2 sum_i [ (X+Y)_ia (X+Y)_ib + (X-Y)_ia (X-Y)_ib ]
//! T_ia = T_ai = 0
//! ```
//!
//! The occupied-occupied block is negative and the virtual-virtual block
//! positive, which is the expected shape: an excitation moves density out of
//! occupied orbitals and into virtual ones. The occupied-virtual block
//! vanishes by construction -- that is precisely the part orbital relaxation
//! supplies, and it is what the Z-vector equation solves for.
//!
//! Furche notes that the relaxation contribution is "often of the same order
//! of magnitude as the unrelaxed part `T` and cannot be neglected, in
//! contrast to what has occasionally been assumed". There is a test for that.

use anyhow::{ensure, Result};
use ndarray::Array2;

/// The occupied-occupied and virtual-virtual blocks of `T`.
pub(crate) struct DifferenceDensities {
    /// `T_ij`, `n_occupied` square.
    pub occupied: Array2<f64>,
    /// `T_ab`, `n_virtual` square.
    pub virtuals: Array2<f64>,
}

/// Builds `T` from the transition vectors of one root.
///
/// `x_plus_y` and `x_minus_y` are `(n_occupied, n_virtual)`. For TDA they are
/// the same matrix, `X`.
pub(crate) fn unrelaxed_difference_density(
    x_plus_y: &Array2<f64>,
    x_minus_y: &Array2<f64>,
) -> Result<DifferenceDensities> {
    ensure!(
        x_plus_y.dim() == x_minus_y.dim(),
        "the (X+Y) and (X-Y) blocks must have the same shape"
    );
    // A fully polarized excitation can have a spin block with no
    // occupied or no virtual orbitals. Both sums are then exactly zero.
    // Preserve the MO dimensions for the subsequent AO transformation.
    let (nocc, nvirt) = x_plus_y.dim();
    if nocc == 0 || nvirt == 0 {
        return Ok(DifferenceDensities {
            occupied: Array2::zeros((nocc, nocc)),
            virtuals: Array2::zeros((nvirt, nvirt)),
        });
    }

    // T_ij = -1/2 sum_a [(X+Y)_ia (X+Y)_ja + (X-Y)_ia (X-Y)_ja]
    let mut occupied = x_plus_y.dot(&x_plus_y.t());
    occupied += &x_minus_y.dot(&x_minus_y.t());
    occupied *= -0.5;

    // T_ab = +1/2 sum_i [(X+Y)_ia (X+Y)_ib + (X-Y)_ia (X-Y)_ib]
    let mut virtuals = x_plus_y.t().dot(x_plus_y);
    virtuals += &x_minus_y.t().dot(x_minus_y);
    virtuals *= 0.5;

    Ok(DifferenceDensities { occupied, virtuals })
}

impl DifferenceDensities {
    /// The net change in electron count implied by `T`.
    ///
    /// Must vanish: an excitation moves electrons, it does not create them.
    /// The occupied and virtual traces are individually non-zero and must
    /// cancel, which makes this a sharp check on the factors of one half and
    /// the signs above.
    pub(crate) fn trace(&self) -> f64 {
        self.occupied.diag().sum() + self.virtuals.diag().sum()
    }

    /// `T` in the AO basis, `C T C^T` over both blocks.
    pub(crate) fn to_ao_basis(
        &self,
        occupied_orbitals: &Array2<f64>,
        virtual_orbitals: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        ensure!(
            occupied_orbitals.ncols() == self.occupied.nrows()
                && virtual_orbitals.ncols() == self.virtuals.nrows(),
            "orbital blocks do not match the difference density"
        );
        let occupied_part = occupied_orbitals
            .dot(&self.occupied)
            .dot(&occupied_orbitals.t());
        let virtual_part = virtual_orbitals.dot(&self.virtuals).dot(&virtual_orbitals.t());
        Ok(occupied_part + virtual_part)
    }
}
