use anyhow::{bail, Result};

use crate::numeric::memory::default_max_memory_mb;

/// Controls a canonical restricted closed-shell MP2 calculation.
#[derive(Debug, Clone)]
pub struct Mp2Options {
    /// Maximum memory available to MP2 transformations and intermediates in MiB.
    pub max_memory_mb: usize,

    /// Number of lowest-energy doubly occupied orbitals excluded from correlation.
    ///
    /// The default is zero and therefore requests an all-electron MP2 energy.
    pub frozen_occupied_orbitals: usize,

    /// Smallest allowed absolute orbital-energy denominator in Hartree.
    ///
    /// A denominator below this value indicates a degenerate or nearly
    /// degenerate reference for which ordinary canonical MP2 is not reliable.
    pub denominator_tolerance: f64,

    /// Controls MP2 summary output. Zero is silent and one prints energies and timings.
    pub verbosity: u8,
}

impl Default for Mp2Options {
    fn default() -> Self {
        Self {
            max_memory_mb: default_max_memory_mb(),
            frozen_occupied_orbitals: 0,
            denominator_tolerance: 1.0e-12,
            verbosity: 1,
        }
    }
}

impl Mp2Options {
    /// Validates numerical settings before integral transformation begins.
    pub(super) fn validate(&self) -> Result<()> {
        if self.max_memory_mb == 0 {
            bail!("MP2 max_memory_mb must be greater than zero");
        }
        if !self.denominator_tolerance.is_finite() || self.denominator_tolerance <= 0.0 {
            bail!("MP2 denominator_tolerance must be finite and greater than zero");
        }
        Ok(())
    }
}
