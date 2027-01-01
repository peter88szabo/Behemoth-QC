//! Closed-shell CCSD settings.

use anyhow::{bail, Result};

use crate::numeric::memory::default_max_memory_mb;

/// How the particle-particle ladder holds its integrals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CcsdLadder {
    /// Stored when the pair matrices fit `max_memory_mb`, rebuilt from the
    /// Cholesky/RI factors every iteration otherwise.
    #[default]
    Auto,
    /// Always store the `V+-` pair matrices (fastest, ~v^4/4 doubles).
    Stored,
    /// Always rebuild from the factors (Cholesky/RI only; ~rank v^4 extra
    /// flops per iteration, ~rank v^2 memory).
    Direct,
}

/// Which loop runs the perturbative triples correction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CcsdTriples {
    /// The occupied-triple loop when its operands fit `max_memory_mb`, the
    /// virtual-triple loop otherwise.
    #[default]
    Auto,
    /// Occupied triples `i >= j >= k` with fused particle/hole GEMMs, as
    /// MRCC's `talg=occ` (fastest; `~2 o v^2 (v+o)` doubles plus two `v^3`
    /// blocks per worker).
    Occupied,
    /// Virtual triples `a >= b >= c` with a cache-sized `o^3` block (least
    /// memory).
    Virtual,
}

/// Settings for a closed-shell CCSD calculation.
#[derive(Clone, Debug)]
pub struct CcsdOptions {
    /// Memory for the stored MO integrals, the amplitudes and the DIIS
    /// history, in MB. The in-core algorithm refuses a system that does not
    /// fit rather than swapping.
    pub max_memory_mb: usize,
    /// Lowest occupied orbitals left uncorrelated. The drivers fill this from
    /// the chemical-core policy, which is the default of every correlation
    /// method in Behemoth.
    pub frozen_occupied_orbitals: usize,
    /// Highest virtual orbitals left uncorrelated.
    pub frozen_virtual_orbitals: usize,
    /// Convergence on the change of the correlation energy, Eh.
    pub energy_threshold: f64,
    /// Dimensionless 2-norm of the Jacobi correction Ω/D.
    /// Both the step leading to a candidate and the residual at that
    /// candidate must satisfy the threshold.
    pub amplitude_threshold: f64,
    pub max_iterations: usize,
    /// DIIS history length; 0 disables extrapolation.
    pub diis_depth: usize,
    /// Add the perturbative triples correction, CCSD(T).
    pub perturbative_triples: bool,
    /// Stored or factor-direct ladder.
    pub ladder: CcsdLadder,
    /// Occupied- or virtual-triple (T) loop.
    pub triples: CcsdTriples,
    pub verbosity: usize,
}

impl Default for CcsdOptions {
    fn default() -> Self {
        Self {
            max_memory_mb: default_max_memory_mb(),
            frozen_occupied_orbitals: 0,
            frozen_virtual_orbitals: 0,
            energy_threshold: 1.0e-8,
            amplitude_threshold: 1.0e-6,
            max_iterations: 100,
            diis_depth: 8,
            perturbative_triples: false,
            ladder: CcsdLadder::Auto,
            triples: CcsdTriples::Auto,
            verbosity: 1,
        }
    }
}

impl CcsdOptions {
    pub fn validate(&self) -> Result<()> {
        if !self.energy_threshold.is_finite() || self.energy_threshold <= 0.0
            || !self.amplitude_threshold.is_finite() || self.amplitude_threshold <= 0.0
        {
            bail!("CCSD convergence thresholds must be finite and positive");
        }
        if self.max_iterations == 0 {
            bail!("CCSD needs at least one iteration");
        }
        Ok(())
    }
}
