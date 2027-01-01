//! The dominant configuration of each response root.
//!
//! # Why
//!
//! A spectrum is read through its roots' dominant orbital pairs:
//! - the symmetry of a root is the product of its pair's irreducible
//!   representations;
//! - its character (valence or Rydberg) is that of the virtual orbital.
//!
//! The Bethe-Salpeter and static-kernel spectra print the pair relative to
//! the frontier ("H-1 -> L+2"); this gives the TD-DFT/TDHF spectra the same
//! report.

use ndarray::Array2;

use super::types::{ExactConfiguration, ExactOrbitalSpin};

/// The configuration with the largest squared amplitude of one root.
#[derive(Clone, Debug, PartialEq)]
pub struct DominantConfiguration {
    /// `None` for restricted (spin-adapted) configurations.
    pub spin: Option<ExactOrbitalSpin>,
    /// Zero-based occupied and virtual orbital indices.
    pub occupied: usize,
    pub virtual_orbital: usize,
    /// Orbitals below the HOMO and above the LUMO of the same spin.
    pub below_homo: usize,
    pub above_lumo: usize,
    /// Squared amplitude over the squared norm of the root's vector.
    pub weight: f64,
}

impl DominantConfiguration {
    /// `H-h -> L+p`, prefixed by the spin for unrestricted roots.
    pub fn label(&self) -> String {
        let pair = format!("H-{} -> L+{}", self.below_homo, self.above_lumo);
        match self.spin {
            None => pair,
            Some(ExactOrbitalSpin::Alpha) => format!("alpha {pair}"),
            Some(ExactOrbitalSpin::Beta) => format!("beta {pair}"),
        }
    }
}

/// The dominant configuration of every root (`vectors`: configurations x
/// roots, as `ExactResponseResult::transition_vectors`).
///
/// The frontier of each spin is read from the configuration space itself:
/// the HOMO is its highest occupied orbital, the LUMO its lowest virtual one.
/// The weight is the squared amplitude over the squared norm of the column:
/// for TDA/CIS the share of the configuration in X; for coupled TDHF/TDDFT,
/// whose columns are normalised X+Y, the share in X+Y.
pub fn dominant_configurations(configurations: &[ExactConfiguration], vectors: &Array2<f64>) -> Vec<DominantConfiguration> {
    let frontier = |spin: Option<ExactOrbitalSpin>| {
        let same_spin = || configurations.iter().filter(move |c| c.spin == spin);
        let homo = same_spin().map(|c| c.occupied).max().unwrap_or(0);
        let lumo = same_spin().map(|c| c.virtual_orbital).min().unwrap_or(0);
        (homo, lumo)
    };
    vectors
        .columns()
        .into_iter()
        .map(|column| {
            let norm: f64 = column.iter().map(|v| v * v).sum();
            let (index, largest) = column.iter().map(|v| v * v).enumerate().fold((0, 0.0), |best, (k, square)| if square > best.1 { (k, square) } else { best });
            let configuration = &configurations[index];
            let (homo, lumo) = frontier(configuration.spin);
            DominantConfiguration {
                spin: configuration.spin,
                occupied: configuration.occupied,
                virtual_orbital: configuration.virtual_orbital,
                below_homo: homo - configuration.occupied,
                above_lumo: configuration.virtual_orbital - lumo,
                weight: if norm > 0.0 { largest / norm } else { 0.0 },
            }
        })
        .collect()
}
