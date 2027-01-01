//! Settings of a ring-series analysis.

use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug)]
pub struct RingSeriesOptions {
    /// Highest ring order `m` of `E^(m)`.
    pub max_order: usize,
    /// Gauss-Legendre points of the imaginary-frequency sweep.
    pub frequency_points: usize,
    /// Scale `w0` of the map `w = w0 t / (1 - t)`, in Hartree. High orders
    /// weight `w -> 0`, so it sits below the RPA-energy default of 1 Eh.
    pub frequency_scale: f64,
    /// Repeat the sweep with twice the points and report the change.
    pub check_grid: bool,
    /// Highest order of the conformally mapped partial sums.
    pub map_order: usize,
    /// Largest number of transitions for the dense checks (plasmon energy,
    /// soft mode).
    pub dense_max: usize,
    /// Largest number of transitions for the ring-CCD recursion.
    pub recursion_max: usize,
    /// Highest order of the ring-CCD recursion.
    pub recursion_order: usize,
    /// Highest order `m` of the explicit transition-cycle sums with the
    /// Hurwitz gap kernel; 0 skips them. They cost `N_ph^m` kernel
    /// evaluations, so they are for small molecules and low orders.
    pub cycle_order: usize,
    /// Relative tolerance for counting eigenvalues of `Q(0)` as degenerate.
    pub degeneracy_tolerance: f64,
    /// Eigenvalue clusters of `Q(0)` in the multi-mode large-order estimate.
    pub modes: usize,
}

impl Default for RingSeriesOptions {
    fn default() -> Self {
        Self {
            max_order: 60,
            frequency_points: 200,
            frequency_scale: 0.5,
            check_grid: true,
            map_order: 40,
            dense_max: 2500,
            recursion_max: 1500,
            recursion_order: 40,
            cycle_order: 0,
            degeneracy_tolerance: 1.0e-6,
            modes: 40,
        }
    }
}

impl RingSeriesOptions {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.max_order >= 4, "the ring series needs at least order 4 (@rpa orders)");
        ensure!(self.recursion_max == 0 || self.recursion_order >= 2, "the ring-CCD recursion starts at order 2");
        ensure!(self.frequency_points >= 8, "the frequency sweep needs at least 8 points");
        ensure!(self.frequency_scale > 0.0, "the frequency scale must be positive");
        ensure!(self.map_order >= 2, "the mapped sums need at least order 2");
        ensure!(self.cycle_order == 0 || self.cycle_order >= 2, "the cycle sums start at order 2 (@rpa cycle_order)");
        Ok(())
    }
}
