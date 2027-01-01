//! Density-fitted integrals for GW.
//!
//! The production backend. GW's memory is dominated by the excitation
//! densities `rho(p,q,m)`, which need the `(pq|jb)` block over *every* orbital
//! pair -- and assembling that exactly means an `O(N^4)` AO tensor before the
//! transform even starts. Fitting replaces it with three-index factors and
//! makes the same block affordable on molecules where the exact path cannot be
//! run at all.
//!
//! ```text
//! (pq|rs) ~= sum_Q B(pq,Q) B(rs,Q),   B(pq,Q) = sum_P (pq|P) [V^-1/2]_PQ
//! ```
//!
//! # Why this file is so short
//!
//! [`transform_ri_eri_block_with_memory`] was written with the same signature
//! and the same index convention as the exact transform, deliberately, so that
//! a caller chooses its integral source and changes nothing else. The
//! spin-blocked coefficient matrix that lets one transform address `aaaa`,
//! `aabb` and `bbbb` works here unchanged for the same reason.
//!
//! That is the whole point of having written [`super::integrals::GwIntegrals`]
//! before its consumers: the screening, the excitation densities and the
//! self-energy do not know this file exists.
//!
//! # Which auxiliary basis
//!
//! A **correlation-fitting** basis, not a JK-fitting one. The blocks here are
//! the same ones MP2 and RPA need -- occupied-virtual products -- rather than
//! the Coulomb and exchange matrices a Fock build fits, and the two families
//! of auxiliary basis are optimised for different things. Using a JK basis
//! works and is not catastrophic, but it is fitting the wrong quantity.
//!
//! # What the fitting error does to a quasiparticle energy
//!
//! It enters twice: once through the screening, which shifts every `Om`, and
//! once through `rho`. The two are not independent and do not cancel, so the
//! error in `e^QP` has to be measured rather than estimated. That is exactly
//! what the tests against the exact backend do.

use anyhow::{bail, ensure, Result};
use ndarray::{s, Array2, Array4};

use super::integrals::GwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::orbital_windows::GwOrbitalWindows;
use super::reference::GwReference;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::integrals::ri_to_mo::{transform_ri_eri_block_with_memory, whitened_pair_factors};
use crate::numeric::memory::default_max_memory_mb;

/// GW integral blocks from a density-fitting domain.
pub struct FittedGwIntegrals<'a> {
    provider: &'a InCoreRiJk,
    /// `[C_alpha | C_beta]`, with spin folded into the column index, exactly
    /// as in the exact backend.
    spin_blocked_coefficients: Array2<f64>,
    windows: [GwOrbitalWindows; 2],
    orbitals_per_spin: usize,
    max_memory_mb: usize,
}

impl<'a> FittedGwIntegrals<'a> {
    pub fn new(
        provider: &'a InCoreRiJk,
        reference: &GwReference,
        window: [OrbitalWindow; 2],
    ) -> Result<Self> {
        Self::with_memory_budget(provider, reference, window, default_max_memory_mb())
    }

    pub fn with_memory_budget(
        provider: &'a InCoreRiJk,
        reference: &GwReference,
        window: [OrbitalWindow; 2],
        max_memory_mb: usize,
    ) -> Result<Self> {
        let [alpha, beta] = window;
        Self::with_split_windows(
            provider,
            reference,
            [
                GwOrbitalWindows::shared(alpha),
                GwOrbitalWindows::shared(beta),
            ],
            max_memory_mb,
        )
    }

    /// Independent `G` and `W` windows per spin.
    pub fn with_split_windows(
        provider: &'a InCoreRiJk,
        reference: &GwReference,
        windows: [GwOrbitalWindows; 2],
        max_memory_mb: usize,
    ) -> Result<Self> {
        let window = [windows[0].green().clone(), windows[1].green().clone()];
        for spin in 0..2 {
            if window[spin].total_orbitals() != reference.orbitals() {
                bail!(
                    "the GW orbital window covers {} orbitals but the reference has {}",
                    window[spin].total_orbitals(),
                    reference.orbitals()
                );
            }
        }
        let aos = reference.atomic_orbitals();
        ensure!(
            provider.number_of_aos() == aos,
            "the fitting domain covers {} atomic orbitals but the reference has {aos}",
            provider.number_of_aos()
        );

        let orbitals_per_spin = reference.orbitals();
        let mut spin_blocked_coefficients = Array2::<f64>::zeros((aos, 2 * orbitals_per_spin));
        for spin in 0..2 {
            let offset = spin * orbitals_per_spin;
            spin_blocked_coefficients
                .slice_mut(s![.., offset..offset + orbitals_per_spin])
                .assign(&reference.coefficients[spin]);
        }

        Ok(Self {
            provider,
            spin_blocked_coefficients,
            windows,
            orbitals_per_spin,
            max_memory_mb,
        })
    }

    fn check_spin(&self, spin: usize) -> Result<()> {
        if spin > 1 {
            bail!("a GW integral block has two spin channels, asked for {spin}");
        }
        Ok(())
    }

    fn spin_block(&self, spin: usize, range: std::ops::Range<usize>) -> std::ops::Range<usize> {
        let offset = spin * self.orbitals_per_spin;
        (range.start + offset)..(range.end + offset)
    }
}

impl GwIntegrals for FittedGwIntegrals<'_> {
    /// Project the RPA amplitudes into the retained Coulomb metric first:
    /// D_Qm = sum_ia B_ia,Q (X+Y)_m,ia, rho_pq,m = sum_Q B_pq,Q D_Qm.
    /// This is the same RI interaction as the four-index reconstruction.
    /// D is shared across p. Only a short band of Green pairs is whitened
    /// at a time, independently of the size of the screening space.
    fn projected_density(
        &self,
        windows: &GwOrbitalWindows,
        x_plus_y: &Array2<f64>,
        spin: usize,
    ) -> Result<Option<ndarray::Array3<f64>>> {
        self.check_spin(spin)?;
        ensure!(windows == &self.windows[spin], "inconsistent fitted GW orbital windows");
        let w = windows.screening();
        let green = windows.green().active_orbitals();
        let g = green.len();
        let m = x_plus_y.nrows();
        ensure!(x_plus_y.ncols() == w.particle_hole_dimension(), "GW transition count mismatch");
        let k = self.provider.number_of_auxiliaries();
        let rank = self.provider.metric_rank();
        // Respect the same budget as the four-index transformation.
        // The general blocked path can be cheaper for a very narrow W.
        let limit = crate::numeric::memory::MemoryBudget::from_megabytes(self.max_memory_mb)?;
        let available = (limit.max_bytes() / 8) as u128;
        let factors = (k + rank) as u128 * x_plus_y.ncols() as u128;
        let spectral = rank as u128 * m as u128;
        let density = g as u128 * g as u128 * m as u128;
        let per_p = g as u128 * (k + rank) as u128;
        if factors + spectral > available || spectral + density + per_p > available
            || rank > x_plus_y.ncols().saturating_mul(2)
        {
            return Ok(None);
        }
        let panel = |left, right| whitened_pair_factors(
            self.provider,
            &self.spin_blocked_coefficients,
            &self.spin_block(spin, left),
            &self.spin_block(spin, right),
            self.max_memory_mb,
        );
        let ov = panel(w.active_occupied(), w.active_virtual())?;
        let modes = ov.t().dot(&x_plus_y.t());
        drop(ov);
        let mut rho = ndarray::Array3::zeros((g, g, m));
        // Bound raw plus whitened scratch to about 4 MiB, down to one
        // full q row. Output is written directly into its final layout.
        let rows = ((available - spectral - density).min(512 * 1024) / per_p.max(1)).max(1) as usize;
        for start in (0..g).step_by(rows) {
            let end = (start + rows).min(g);
            let pq = panel(green.start + start..green.start + end, green.clone())?;
            let mut out = rho.slice_mut(s![start..end, .., ..])
                .into_shape(((end - start) * g, m))?;
            ndarray::linalg::general_mat_mul(1., &pq, &modes, 0., &mut out);
        }
        Ok(Some(rho))
    }

    fn occupied_virtual_pairs(&self, bra_spin: usize, ket_spin: usize) -> Result<Array4<f64>> {
        self.check_spin(bra_spin)?;
        self.check_spin(ket_spin)?;
        transform_ri_eri_block_with_memory(
            self.provider,
            &self.spin_blocked_coefficients,
            self.spin_block(bra_spin, self.windows[bra_spin].screening().active_occupied()),
            self.spin_block(bra_spin, self.windows[bra_spin].screening().active_virtual()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_occupied()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_virtual()),
            self.max_memory_mb,
        )
    }

    fn orbital_pair_occupied_virtual(
        &self,
        bra_spin: usize,
        ket_spin: usize,
    ) -> Result<Array4<f64>> {
        self.check_spin(bra_spin)?;
        let rows = self.windows[bra_spin].green().active_orbital_count();
        self.orbital_pair_occupied_virtual_rows(bra_spin, ket_spin, 0..rows)
    }

    fn orbital_pair_occupied_virtual_rows(
        &self,
        bra_spin: usize,
        ket_spin: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<Array4<f64>> {
        self.check_spin(bra_spin)?;
        self.check_spin(ket_spin)?;
        let active = self.windows[bra_spin].green().active_orbitals();
        let count = active.end - active.start;
        ensure!(
            rows.start < rows.end && rows.end <= count,
            "the row block {}..{} does not lie inside the {count} active orbitals",
            rows.start,
            rows.end
        );
        let first = (active.start + rows.start)..(active.start + rows.end);
        transform_ri_eri_block_with_memory(
            self.provider,
            &self.spin_blocked_coefficients,
            self.spin_block(bra_spin, first),
            self.spin_block(bra_spin, self.windows[bra_spin].green().active_orbitals()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_occupied()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_virtual()),
            self.max_memory_mb,
        )
    }

    fn occupied_occupied_virtual_virtual(
        &self,
        bra_spin: usize,
        ket_spin: usize,
    ) -> Result<Array4<f64>> {
        self.check_spin(bra_spin)?;
        self.check_spin(ket_spin)?;
        transform_ri_eri_block_with_memory(
            self.provider,
            &self.spin_blocked_coefficients,
            self.spin_block(bra_spin, self.windows[bra_spin].screening().active_occupied()),
            self.spin_block(bra_spin, self.windows[bra_spin].screening().active_occupied()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_virtual()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_virtual()),
            self.max_memory_mb,
        )
    }

    /// The RI half-transform is `n_p * n_q * n_aux`, far smaller than the
    /// four-centre one, which is why density fitting already uses less memory
    /// here and gains less from blocking.
    fn intermediate_bytes_per_orbital_row(&self, bra_spin: usize) -> usize {
        let orbitals = self.windows[bra_spin.min(1)].green().active_orbital_count();
        orbitals
            .saturating_mul(self.provider.number_of_auxiliaries())
            .saturating_mul(std::mem::size_of::<f64>())
    }

    fn backend_name(&self) -> &'static str {
        "density-fitted"
    }
}
