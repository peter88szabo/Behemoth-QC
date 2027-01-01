use super::result::RhfResult;
use crate::integrals::ri_jk_gradient::RiJkGradientTimings;

/// Complete closed-shell Hartree-Fock energy, wavefunction, and nuclear gradient.
#[derive(Debug, Clone)]
pub struct RhfGradientResult {
    /// Explicit QM embedding contribution (included in `gradient`) and separate MM gradients.
    pub embedding: Option<crate::embedding::EmbeddingGradient>,
    /// Converged restricted Hartree-Fock calculation used by the gradient.
    pub rhf: RhfResult,
    /// Total Cartesian nuclear gradient in Hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Density-contracted kinetic and electron-nuclear attraction derivatives.
    pub one_electron_gradient: Vec<[f64; 3]>,
    /// Two-electron derivatives of the reference model (exact or RI-JK).
    pub two_electron_gradient: Vec<[f64; 3]>,
    /// Fitted-gradient diagnostics; quartet counters are inapplicable for RI-JK.
    pub rijk_gradient_timings: Option<RiJkGradientTimings>,
    /// Orbital-response contribution from overlap derivatives.
    pub pulay_gradient: Vec<[f64; 3]>,
    /// Classical nuclear-repulsion derivative.
    pub nuclear_repulsion_gradient: Vec<[f64; 3]>,
    /// Number of canonical shell quartets considered by the ERI gradient.
    pub eri_gradient_shell_quartets_considered: usize,
    /// Number of shell quartets rejected by Schwarz or density screening.
    pub eri_gradient_shell_quartets_screened: usize,
    /// Number of shell quartets evaluated by the fused derivative engine.
    pub eri_gradient_shell_quartets_evaluated: usize,
    /// Time used by one-electron derivative integrals and their contraction.
    pub one_electron_gradient_seconds: f64,
    /// Time used by kinetic-energy derivatives and their density contraction.
    pub kinetic_gradient_seconds: f64,
    /// Time used by electron-nuclear derivatives and their density contraction.
    pub nuclear_attraction_gradient_seconds: f64,
    /// Time used to combine the separately contracted one-electron terms.
    pub one_electron_gradient_merge_seconds: f64,
    /// Time used by fused ERI derivatives and their direct density contraction.
    pub two_electron_gradient_seconds: f64,
    /// Time used by overlap derivatives and the Pulay contraction.
    pub pulay_gradient_seconds: f64,
    /// Time used by the nuclear-repulsion derivative.
    pub nuclear_repulsion_gradient_seconds: f64,
    /// Time for all gradient work after the converged wavefunction is available.
    pub gradient_seconds: f64,
    /// Time for the RHF calculation followed by its analytical gradient.
    pub wall_time_seconds: f64,
}

impl RhfGradientResult {
    /// Largest absolute Cartesian component of the total gradient.
    pub fn maximum_component(&self) -> f64 {
        self.gradient
            .iter()
            .flat_map(|atom| atom.iter())
            .fold(0.0_f64, |maximum, &value| maximum.max(value.abs()))
    }
}
