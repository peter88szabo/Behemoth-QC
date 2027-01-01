//! Periodic boundary conditions for the classical environment.
//!
//! A cubic cell repeated infinitely, so the solvent has no surface at all --
//! the alternative to a droplet, which has one and needs a wall to keep it
//! together. Declarations only.

pub mod cell;
pub mod cell_list;
pub mod ewald;
pub mod fft;
pub mod pme;

pub use cell::PeriodicCell;
pub use cell_list::CellList;

/// How a force-field kernel should treat distance under periodic boundaries.
///
/// Passing `None` means an isolated cluster, which is the droplet case and
/// leaves every kernel exactly as it was. Passing `Some` changes two things
/// and only two:
///
/// * intermolecular distances are taken with the minimum image and truncated
///   at `lennard_jones_cutoff`;
/// * intermolecular **Coulomb is not computed at all**, because
///   [`ewald_energy_and_gradient`] computes it for the whole cell including
///   every periodic image. A kernel that also summed it directly would count
///   the nearest image twice.
///
/// Intramolecular terms are untouched in both cases: molecules are kept whole
/// by wrapping them as units, so no bonded term ever spans a face.
#[derive(Clone, Copy, Debug)]
pub struct Periodicity<'a> {
    pub cell: &'a PeriodicCell,
    /// Lennard-Jones cutoff, bohr; at most half the box.
    pub lennard_jones_cutoff: f64,
}

impl<'a> Periodicity<'a> {
    pub fn new(cell: &'a PeriodicCell) -> Self {
        Self { cell, lennard_jones_cutoff: cell.maximum_cutoff() }
    }

    /// Minimum-image separation of two sites.
    #[inline]
    pub fn separation(&self, x: &[f64], i: usize, j: usize) -> [f64; 3] {
        self.cell.separation(x, i, j)
    }
}

/// Separation between two sites, honouring periodicity when present.
#[inline]
pub fn separation(periodicity: Option<Periodicity<'_>>, x: &[f64], i: usize, j: usize) -> [f64; 3] {
    match periodicity {
        Some(p) => p.separation(x, i, j),
        None => [
            x[3 * i] - x[3 * j],
            x[3 * i + 1] - x[3 * j + 1],
            x[3 * i + 2] - x[3 * j + 2],
        ],
    }
}
pub use ewald::{ewald_energy_and_gradient, ewald_energy_and_gradient_with, Charge, EwaldParameters, ReciprocalMethod};
pub use pme::{pme_reciprocal, PmeParameters};

#[cfg(test)]
mod ewald_tests;
