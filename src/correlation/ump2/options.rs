use anyhow::{bail, Result};

use crate::numeric::memory::default_max_memory_mb;

/// Controls a canonical unrestricted (UHF-reference) MP2 calculation.
#[derive(Debug, Clone)]
pub struct UmpOptions {
    /// Planning target in MiB for packed AO integrals, the UHF numerical
    /// arrays and one transformed spin block including its worker scratch.
    /// The largest individual output must still fit in memory.
    pub max_memory_mb: usize,

    /// Number of lowest-energy alpha occupied orbitals excluded from correlation.
    pub frozen_alpha_occupied_orbitals: usize,

    /// Number of lowest-energy beta occupied orbitals excluded from correlation.
    pub frozen_beta_occupied_orbitals: usize,

    /// Smallest allowed absolute orbital-energy denominator in Hartree.
    pub denominator_tolerance: f64,

    /// Controls UMP2 summary output. Zero is silent and one prints energies and timings.
    pub verbosity: u8,
}

impl Default for UmpOptions {
    fn default() -> Self {
        Self {
            max_memory_mb: default_max_memory_mb(),
            frozen_alpha_occupied_orbitals: 0,
            frozen_beta_occupied_orbitals: 0,
            denominator_tolerance: 1.0e-12,
            verbosity: 1,
        }
    }
}

impl UmpOptions {
    /// Validates numerical settings before integral transformation begins.
    pub(super) fn validate(&self) -> Result<()> {
        if self.max_memory_mb == 0 {
            bail!("UMP2 max_memory_mb must be greater than zero");
        }
        if !self.denominator_tolerance.is_finite() || self.denominator_tolerance <= 0.0 {
            bail!("UMP2 denominator_tolerance must be finite and greater than zero");
        }
        Ok(())
    }
}
