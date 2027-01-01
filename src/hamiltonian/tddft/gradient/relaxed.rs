//! The relaxed difference density `P = T + Z`.
//!
//! This is the one-particle density difference between the excited and ground
//! states, and it is what every first-order excited-state property is built
//! from. Furche Eq. (28): for any one-electron operator `mu`,
//!
//! ```text
//! <mu>_excited - <mu>_ground = trace(P mu)
//! ```
//!
//! The nuclear gradient is the same statement for the derivative integrals;
//! the dipole difference is the same statement for the dipole operator. That
//! makes the dipole difference a complete test of `P` -- and therefore of the
//! Lagrangian and the Z-vector solve behind it -- that needs no derivative
//! integrals at all, which is how this code is validated before any gradient
//! contraction exists.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::lagrangian::GradientKernels;
use super::difference_density::{unrelaxed_difference_density, DifferenceDensities};
use super::spin_blocks::SpinBlocks;
use super::lagrangian::right_hand_side_spin;
use super::zvector::{solve_z_vector_spin, ZVectorOptions};

/// The relaxed difference density of one excited state.
pub(crate) struct RelaxedDensity {
    /// `P` in the AO basis.
    pub ao: Array2<f64>,
    /// The occupied-occupied block of the unrelaxed part.
    pub unrelaxed_occupied: Array2<f64>,
    /// The virtual-virtual block of the unrelaxed part.
    pub unrelaxed_virtual: Array2<f64>,
    /// The orbital-relaxation multipliers, `(n_occupied, n_virtual)`.
    pub z_vector: Array2<f64>,
}

impl RelaxedDensity {
    /// How much of `P` comes from orbital relaxation, as a fraction of the
    /// unrelaxed part.
    ///
    /// Furche warns that this "is often of the same order of magnitude as the
    /// unrelaxed part `T`". Reporting it makes that checkable rather than
    /// assumed, and a test asserts it is not negligible so that a future
    /// change cannot quietly drop the Z vector.
    pub fn relaxation_weight(&self) -> f64 {
        let unrelaxed = self.unrelaxed_occupied.iter().map(|v| v * v).sum::<f64>()
            + self.unrelaxed_virtual.iter().map(|v| v * v).sum::<f64>();
        let relaxed = self.z_vector.iter().map(|v| v * v).sum::<f64>();
        if unrelaxed <= 0.0 {
            return 0.0;
        }
        (relaxed / unrelaxed).sqrt()
    }
}

/// Builds `P = T + Z` for one root.
///
/// `x_plus_y` and `x_minus_y` are `(n_occupied, n_virtual)`; for TDA both are
/// the excitation vector `X`.
pub(crate) fn relaxed_difference_density<'a>(
    operator: impl Into<GradientKernels<'a>>,
    x_plus_y: &Array2<f64>,
    x_minus_y: &Array2<f64>,
    options: &ZVectorOptions,
) -> Result<RelaxedDensity> {
    let mut spin = relaxed_difference_density_spin(
        operator,
        &SpinBlocks::single(x_plus_y.clone()),
        &SpinBlocks::single(x_minus_y.clone()),
        options,
    )?;
    ensure!(
        spin.ao.len() == 1,
        "a restricted reference produced {} spin channels",
        spin.ao.len()
    );
    Ok(RelaxedDensity {
        ao: spin.ao.remove(0),
        unrelaxed_occupied: spin.unrelaxed[0].occupied.clone(),
        unrelaxed_virtual: spin.unrelaxed[0].virtuals.clone(),
        z_vector: spin.z_vector.0.remove(0),
    })
}

/// `P = T + Z` for every spin channel.
pub(crate) struct SpinRelaxedDensity {
    /// `P` in the AO basis, one matrix per spin channel.
    pub ao: Vec<Array2<f64>>,
    /// The unrelaxed blocks, per spin channel.
    pub unrelaxed: Vec<DifferenceDensities>,
    /// The orbital-relaxation multipliers, per spin channel.
    pub z_vector: SpinBlocks,
}

impl SpinRelaxedDensity {
    /// How much of `P` comes from orbital relaxation, over every channel.
    pub fn relaxation_weight(&self) -> f64 {
        let unrelaxed: f64 = self
            .unrelaxed
            .iter()
            .map(|t| {
                t.occupied.iter().map(|v| v * v).sum::<f64>()
                    + t.virtuals.iter().map(|v| v * v).sum::<f64>()
            })
            .sum();
        if unrelaxed <= 0.0 {
            return 0.0;
        }
        (self.z_vector.squared_norm() / unrelaxed).sqrt()
    }
}

/// Builds `P = T + Z` for one root, over every spin channel.
pub(crate) fn relaxed_difference_density_spin<'a>(
    kernels: impl Into<GradientKernels<'a>>,
    x_plus_y: &SpinBlocks,
    x_minus_y: &SpinBlocks,
    options: &ZVectorOptions,
) -> Result<SpinRelaxedDensity> {
    let kernels = kernels.into();
    let operator = kernels.response;
    x_plus_y.validate(operator, "(X+Y)")?;
    x_minus_y.validate(operator, "(X-Y)")?;
    let channels = operator.spin_channels();

    let unrelaxed: Vec<DifferenceDensities> = (0..channels)
        .map(|spin| unrelaxed_difference_density(&x_plus_y.0[spin], &x_minus_y.0[spin]))
        .collect::<Result<Vec<_>>>()?;
    let rhs = right_hand_side_spin(kernels, x_plus_y, x_minus_y, &unrelaxed)?;
    // Z enforces stationarity of the SCF orbitals. Differentiate F_ia = 0
    // with the reference integrals even for a fitted excitation on an exact
    // determinant. The minus sign follows (A+B)_SCF Z = -L.
    let z_vector = solve_z_vector_spin(kernels.reference, &rhs.negated(), options)?;

    // P in the AO basis: the unrelaxed blocks plus the relaxation block,
    // which is occupied-virtual and must be symmetrised into both corners.
    let mut ao = Vec::with_capacity(channels);
    for spin in 0..channels {
        let occupied = operator.occupied_orbitals_for(spin);
        let virtuals = operator.virtual_orbitals_for(spin);
        let mut block = unrelaxed[spin].to_ao_basis(occupied, virtuals)?;
        let relaxation = occupied.dot(&z_vector.0[spin]).dot(&virtuals.t());
        block = block + &relaxation + &relaxation.t();
        ao.push(block);
    }

    Ok(SpinRelaxedDensity {
        ao,
        unrelaxed,
        z_vector,
    })
}
