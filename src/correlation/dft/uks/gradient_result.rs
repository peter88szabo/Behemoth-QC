//! Converged UKS wavefunction plus its analytical nuclear gradient.

use super::result::UksResult;

#[derive(Clone, Debug)]
pub struct UksGradientResult {
    /// Explicit QM embedding contribution (included in `gradient`) and separate MM gradients.
    pub embedding: Option<crate::embedding::EmbeddingGradient>,
    pub uks: UksResult,
    pub gradient: Vec<[f64; 3]>,
    pub one_electron_gradient: Vec<[f64; 3]>,
    pub two_electron_gradient: Vec<[f64; 3]>,
    pub xc_gradient: Vec<[f64; 3]>,
    pub pulay_gradient: Vec<[f64; 3]>,
    pub nuclear_repulsion_gradient: Vec<[f64; 3]>,
    pub molecular_correction_gradient: Vec<[f64; 3]>,
    pub eri_gradient_shell_quartets_considered: usize,
    pub eri_gradient_shell_quartets_screened: usize,
    pub eri_gradient_shell_quartets_evaluated: usize,
    pub one_electron_gradient_seconds: f64,
    pub two_electron_gradient_seconds: f64,
    pub rijk_gradient_timings: Option<crate::integrals::ri_jk_gradient::RiJkGradientTimings>,
    pub xc_gradient_seconds: f64,
    /// Separately timed moving-grid response, included in xc_gradient_seconds.
    /// Zero when response is fused into the XC contraction.
    pub grid_response_seconds: f64,
    pub grid_response_fused: bool,
    pub pulay_gradient_seconds: f64,
    pub nuclear_repulsion_gradient_seconds: f64,
    pub molecular_correction_gradient_seconds: f64,
    pub gradient_seconds: f64,
    pub wall_time_seconds: f64,
}

impl UksGradientResult {
    pub fn maximum_component(&self) -> f64 {
        self.gradient
            .iter()
            .flat_map(|atom| atom.iter())
            .fold(0.0_f64, |maximum, &value| maximum.max(value.abs()))
    }
}
