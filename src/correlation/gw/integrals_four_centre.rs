//! Exact four-centre integrals for GW.
//!
//! The validation backend. QuAcK's GW takes a full
//! `ERI(nOrb,nOrb,nOrb,nOrb)` and has no RI anywhere in its `GW/` directory,
//! so only an exact Behemoth can be compared against it digit-for-digit. Once
//! the RI backend exists this file does not retire: it stays as the oracle
//! that quantifies the fitting error in the quasiparticle energies.

use anyhow::{bail, ensure, Result};
use ndarray::{s, Array2, Array4};

use super::integrals::GwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::orbital_windows::GwOrbitalWindows;
use super::reference::GwReference;
use crate::integrals::ao_to_mo::transform_ao_eri_block;
use crate::molecule_integrals::PackedAoEri;

/// GW integral blocks from exact packed AO electron-repulsion integrals.
///
/// # How mixed-spin blocks are obtained without a second transform
///
/// An unrestricted calculation needs `(i^a a^a | j^b b^b)`, where the two
/// index pairs are expanded in *different* orbitals.
/// [`transform_ao_eri_block`] takes one coefficient matrix, so the obvious
/// reading is that a second, two-matrix transform has to be written.
///
/// It does not. Concatenating the two spin blocks side by side into a single
/// `(n_aos, 2 n_orbitals)` matrix makes spin just another part of the orbital
/// index: alpha orbital `p` is column `p`, beta orbital `p` is column
/// `n_orbitals + p`, and every block -- `aaaa`, `aabb`, `bbbb` -- is then
/// selected by the ranges alone. The transform never learns that spin exists.
///
/// This is not a saving of typing. The existing transform is the piece of
/// this path that is hardest to get right and best tested; a parallel
/// two-matrix copy of it would be a second thing to keep correct, and the
/// spin-block bookkeeping would be spread across both.
///
/// The cost is a duplicated coefficient matrix. Nothing else: only the
/// selected columns are ever contracted, so the unused half of the combined
/// matrix does no arithmetic.
pub struct FourCentreGwIntegrals<'a> {
    ao_eris: &'a PackedAoEri,
    /// `[C_alpha | C_beta]`, with spin folded into the column index.
    spin_blocked_coefficients: Array2<f64>,
    windows: [GwOrbitalWindows; 2],
    /// Orbitals per spin: the offset between the two halves above.
    orbitals_per_spin: usize,
}

impl<'a> FourCentreGwIntegrals<'a> {
    /// One window per spin, shared between `G` and `W`: the original form.
    pub fn new(
        ao_eris: &'a PackedAoEri,
        reference: &'a GwReference,
        window: [OrbitalWindow; 2],
    ) -> Result<Self> {
        let [alpha, beta] = window;
        Self::with_split_windows(
            ao_eris,
            reference,
            [
                GwOrbitalWindows::shared(alpha),
                GwOrbitalWindows::shared(beta),
            ],
        )
    }

    /// Independent `G` and `W` windows per spin.
    pub fn with_split_windows(
        ao_eris: &'a PackedAoEri,
        reference: &'a GwReference,
        windows: [GwOrbitalWindows; 2],
    ) -> Result<Self> {
        let window = [
            windows[0].green().clone(),
            windows[1].green().clone(),
        ];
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
        let orbitals_per_spin = reference.orbitals();
        ensure!(
            ao_eris.number_of_aos() == aos,
            "the packed AO integrals cover {} atomic orbitals but the reference has {aos}",
            ao_eris.number_of_aos()
        );

        let mut spin_blocked_coefficients = Array2::<f64>::zeros((aos, 2 * orbitals_per_spin));
        for spin in 0..2 {
            let offset = spin * orbitals_per_spin;
            spin_blocked_coefficients
                .slice_mut(s![.., offset..offset + orbitals_per_spin])
                .assign(&reference.coefficients[spin]);
        }

        Ok(Self {
            ao_eris,
            spin_blocked_coefficients,
            windows,
            orbitals_per_spin,
        })
    }

    fn check_spin(&self, spin: usize) -> Result<()> {
        if spin > 1 {
            bail!("a GW integral block has two spin channels, asked for {spin}");
        }
        Ok(())
    }

    /// An orbital range of one spin, as a range into the combined matrix.
    fn spin_block(&self, spin: usize, range: std::ops::Range<usize>) -> std::ops::Range<usize> {
        let offset = spin * self.orbitals_per_spin;
        (range.start + offset)..(range.end + offset)
    }
}

impl GwIntegrals for FourCentreGwIntegrals<'_> {
    fn occupied_virtual_pairs(&self, bra_spin: usize, ket_spin: usize) -> Result<Array4<f64>> {
        self.check_spin(bra_spin)?;
        self.check_spin(ket_spin)?;
        transform_ao_eri_block(
            self.ao_eris,
            &self.spin_blocked_coefficients,
            self.spin_block(bra_spin, self.windows[bra_spin].screening().active_occupied()),
            self.spin_block(bra_spin, self.windows[bra_spin].screening().active_virtual()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_occupied()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_virtual()),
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
        transform_ao_eri_block(
            self.ao_eris,
            &self.spin_blocked_coefficients,
            self.spin_block(bra_spin, first),
            self.spin_block(bra_spin, self.windows[bra_spin].green().active_orbitals()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_occupied()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_virtual()),
        )
    }

    fn occupied_occupied_virtual_virtual(
        &self,
        bra_spin: usize,
        ket_spin: usize,
    ) -> Result<Array4<f64>> {
        self.check_spin(bra_spin)?;
        self.check_spin(ket_spin)?;
        transform_ao_eri_block(
            self.ao_eris,
            &self.spin_blocked_coefficients,
            self.spin_block(bra_spin, self.windows[bra_spin].screening().active_occupied()),
            self.spin_block(bra_spin, self.windows[bra_spin].screening().active_occupied()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_virtual()),
            self.spin_block(ket_spin, self.windows[ket_spin].screening().active_virtual()),
        )
    }

    /// The half-transform is `n_p * n_q * n_ao_pairs`; this is one `p` of it.
    fn intermediate_bytes_per_orbital_row(&self, bra_spin: usize) -> usize {
        let orbitals = self.windows[bra_spin.min(1)].green().active_orbital_count();
        let aos = self.ao_eris.number_of_aos();
        let ao_pairs = aos.saturating_mul(aos.saturating_add(1)) / 2;
        orbitals
            .saturating_mul(ao_pairs)
            .saturating_mul(std::mem::size_of::<f64>())
    }

    fn backend_name(&self) -> &'static str {
        "four-centre"
    }
}
