//! Turning an energy cutoff into a frozen-orbital count.
//!
//! # Why an energy cutoff at all
//!
//! `gw_frozen_virtual` counts orbitals, which is what QuAcK's `nR` and MolGW's
//! `nvirtualg`/`nvirtualw` do. That is precise and completely unportable: the
//! same physical truncation is 40 orbitals in cc-pVDZ and 130 in cc-pVTZ, so a
//! count copied between calculations silently means something different in
//! each. An energy cutoff is the same approximation expressed in a unit that
//! travels -- "screen with everything below 2 hartree" holds its meaning across
//! basis sets, molecules and geometries along a scan.
//!
//! # The convention
//!
//! The cutoff is an absolute orbital energy in hartree, and a virtual orbital
//! is frozen when its energy lies strictly above it. Occupied orbitals are
//! never touched: freezing those is the frozen *core*, a different
//! approximation with a different keyword.
//!
//! Counting from the top is what makes this compatible with
//! [`super::orbital_window::OrbitalWindow`], whose `nR` removes a contiguous
//! run of the highest virtuals. Orbital energies rise monotonically with
//! index, so "every virtual above the cutoff" and "the top `nR` virtuals" are
//! the same set, and this function only has to find where the boundary falls.

use anyhow::{bail, ensure, Result};

/// How many of the highest virtuals lie above `cutoff`.
///
/// Returns zero when every virtual is below it, which is the harmless case of
/// a cutoff too generous to bind.
///
/// # Errors
///
/// Fails when the cutoff would freeze *every* virtual, because a window with
/// no virtual space has no particle-hole excitations at all and the screening
/// would be empty rather than merely approximate. A user who writes a cutoff
/// that aggressive has made a unit error, and saying so beats returning a
/// window that fails one layer down with a less obvious message.
pub fn frozen_virtuals_above(
    orbital_energies: &[f64],
    occupied: usize,
    cutoff: f64,
) -> Result<usize> {
    ensure!(
        cutoff.is_finite(),
        "the virtual-orbital cutoff must be a finite energy in hartree, got {cutoff}"
    );
    ensure!(
        occupied > 0,
        "an orbital-energy cutoff needs at least one occupied orbital to sit above"
    );
    ensure!(
        orbital_energies.len() > occupied,
        "the reference has {} orbitals and {occupied} of them occupied, leaving no virtuals to \
         truncate",
        orbital_energies.len()
    );

    let virtuals = &orbital_energies[occupied..];
    let frozen = virtuals.iter().filter(|&&energy| energy > cutoff).count();

    if frozen == virtuals.len() {
        bail!(
            "a cutoff of {cutoff} hartree freezes all {} virtual orbitals, leaving the screening \
             with no excitations; the lowest virtual sits at {} hartree",
            virtuals.len(),
            virtuals[0]
        );
    }
    Ok(frozen)
}

/// Electronvolts to hartree, for cutoffs written the way people say them.
pub fn electronvolts_to_hartree(electronvolts: f64) -> f64 {
    electronvolts / 27.211_386_245_988
}
