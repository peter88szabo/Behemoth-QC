//! Settings of an unrestricted CCSD calculation.

use anyhow::{bail, Result};

use crate::numeric::memory::default_max_memory_mb;

/// Settings for a UHF- or ROHF-based CCSD calculation.
#[derive(Clone, Debug)]
pub struct UccsdOptions {
    /// Memory budget in MB for the integrals, amplitudes and the ladder.
    pub max_memory_mb: usize,
    /// Lowest occupied orbitals of each spin left out of the correlation.
    pub frozen_occupied_orbitals: usize,
    /// Convergence on the change of the correlation energy, Eh.
    pub energy_threshold: f64,
    /// Dimensionless maximum norm in the DIIS representation of the Jacobi correction Ω/D.
    /// Both the step leading to a candidate and the residual at that
    /// candidate must satisfy the threshold.
    pub amplitude_threshold: f64,
    pub max_iterations: usize,
    /// DIIS vectors kept.
    pub diis_depth: usize,
    /// Add the perturbative triples, UCCSD(T). The CCSD then runs in
    /// semicanonical orbitals, which leaves its energy unchanged.
    pub triples: bool,
    pub verbosity: usize,
}

impl Default for UccsdOptions {
    fn default() -> Self {
        Self {
            max_memory_mb: default_max_memory_mb(),
            frozen_occupied_orbitals: 0,
            energy_threshold: 1.0e-8,
            amplitude_threshold: 1.0e-6,
            max_iterations: 100,
            diis_depth: 8,
            triples: false,
            verbosity: 1,
        }
    }
}

impl UccsdOptions {
    pub fn validate(&self) -> Result<()> {
        if !self.energy_threshold.is_finite() || self.energy_threshold <= 0.0
            || !self.amplitude_threshold.is_finite() || self.amplitude_threshold <= 0.0
        {
            bail!("UCCSD convergence thresholds must be finite and positive");
        }
        if self.max_iterations == 0 {
            bail!("UCCSD needs at least one iteration");
        }
        Ok(())
    }
}
