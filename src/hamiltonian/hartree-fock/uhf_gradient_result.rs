//! Result container for an unrestricted Hartree--Fock analytical gradient.

use super::UhfResult;

/// Complete UHF energy, wavefunction, analytical gradient, and timing data.
#[derive(Debug, Clone)]
pub struct UhfGradientResult {
    /// Explicit QM embedding contribution (included in `gradient`) and separate MM gradients.
    pub embedding: Option<crate::embedding::EmbeddingGradient>,
    /// Converged unrestricted wavefunction used by the gradient calculation.
    pub uhf: UhfResult,
    /// Total Cartesian nuclear gradient in Hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Spin-summed one-electron derivative contribution.
    pub one_electron_gradient: Vec<[f64; 3]>,
    /// Coulomb and spin-resolved exchange ERI derivative contribution.
    pub two_electron_gradient: Vec<[f64; 3]>,
    /// Negative overlap-derivative contraction with the UHF weighted density.
    pub pulay_gradient: Vec<[f64; 3]>,
    /// Classical nuclear-repulsion derivative.
    pub nuclear_repulsion_gradient: Vec<[f64; 3]>,
    /// Canonical shell quartets considered by the ERI derivative engine.
    pub eri_gradient_shell_quartets_considered: usize,
    /// Shell quartets rejected by rigorous integral screening.
    pub eri_gradient_shell_quartets_screened: usize,
    /// Shell quartets evaluated by the fused value-and-derivative engine.
    pub eri_gradient_shell_quartets_evaluated: usize,
    /// Time used to prepare shell-pair data and rigorous ERI bounds.
    pub eri_gradient_preparation_seconds: f64,
    /// Complete one-electron derivative and contraction time.
    pub one_electron_gradient_seconds: f64,
    /// Kinetic derivative and contraction time.
    pub kinetic_gradient_seconds: f64,
    /// Electron--nuclear attraction derivative and contraction time.
    pub nuclear_attraction_gradient_seconds: f64,
    /// Time used to merge the one-electron contributions.
    pub one_electron_gradient_merge_seconds: f64,
    /// ERI derivative and spin-resolved contraction time.
    pub two_electron_gradient_seconds: f64,
    /// Overlap derivative and weighted-density contraction time.
    pub pulay_gradient_seconds: f64,
    /// Nuclear-repulsion derivative time.
    pub nuclear_repulsion_gradient_seconds: f64,
    /// Total analytical-gradient time after the UHF wavefunction is available.
    pub gradient_seconds: f64,
    /// Total time for UHF followed by its analytical gradient.
    pub wall_time_seconds: f64,
}

impl UhfGradientResult {
    /// Largest absolute component of the total Cartesian gradient.
    pub fn maximum_component(&self) -> f64 {
        self.gradient
            .iter()
            .flat_map(|atom| atom.iter())
            .fold(0.0_f64, |maximum, &value| maximum.max(value.abs()))
    }
}
