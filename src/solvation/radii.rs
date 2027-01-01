//! Atomic radii that define the solute cavity.
//!
//! Bondi's van der Waals radii (A. Bondi, *J. Phys. Chem.* **68**, 441 (1964)),
//! in Angstrom, scaled by a factor that the continuum literature settled on
//! empirically: the original COSMO paper notes that van der Waals surfaces
//! "with slightly increased radii (up to 20%)" reproduce free energies of
//! solvation, and 1.2 is the value most C-PCM implementations default to.
//!
//! Hydrogen is the one element whose Bondi value (1.20 A) is commonly
//! replaced; 1.1 A is used here, which is the choice made in the Gaussian
//! C-PCM implementation of Cossi et al.

use anyhow::{bail, Result};

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// Bondi radii in Angstrom, hydrogen at 1.1.
#[rustfmt::skip]
const BONDI: &[(&str, f64)] = &[
    ("H", 1.10), ("He", 1.40),
    ("Li", 1.82), ("Be", 1.53), ("B", 1.92), ("C", 1.70), ("N", 1.55), ("O", 1.52), ("F", 1.47), ("Ne", 1.54),
    ("Na", 2.27), ("Mg", 1.73), ("Al", 1.84), ("Si", 2.10), ("P", 1.80), ("S", 1.80), ("Cl", 1.75), ("Ar", 1.88),
    ("K", 2.75), ("Ca", 2.31), ("Ga", 1.87), ("Ge", 2.11), ("As", 1.85), ("Se", 1.90), ("Br", 1.85), ("Kr", 2.02),
];

/// Unscaled Bondi radius of an element, bohr.
pub fn bondi_radius(element: &str) -> Result<f64> {
    match BONDI.iter().find(|(symbol, _)| symbol.eq_ignore_ascii_case(element)) {
        Some(&(_, angstrom)) => Ok(angstrom * ANGSTROM_TO_BOHR),
        None => bail!("no Bondi radius for element `{element}`; supply an explicit cavity radius"),
    }
}
