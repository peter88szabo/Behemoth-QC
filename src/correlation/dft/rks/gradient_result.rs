//! Converged restricted Kohn-Sham wavefunction plus its analytical gradient.

use super::result::RksResult;

/// Complete closed-shell Kohn-Sham energy, wavefunction, and nuclear gradient.
#[derive(Debug, Clone)]
pub struct RksGradientResult {
    /// Explicit QM embedding contribution (included in `gradient`) and separate MM gradients.
    pub embedding: Option<crate::embedding::EmbeddingGradient>,
    /// Converged restricted Kohn-Sham calculation used by the gradient.
    pub rks: RksResult,
    /// Total Cartesian nuclear gradient in Hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Density-contracted kinetic and electron-nuclear attraction derivatives.
    pub one_electron_gradient: Vec<[f64; 3]>,
    /// Density-contracted Coulomb and optional scaled exact-exchange derivatives.
    pub two_electron_gradient: Vec<[f64; 3]>,
    /// Exchange-correlation gradient from the grid quadrature.
    ///
    /// Includes point-motion and Becke-weight derivatives when
    /// `RksOptions::grid_response` is enabled or an embedding environment is present.
    pub xc_gradient: Vec<[f64; 3]>,
    /// Orbital-response contribution from overlap derivatives.
    pub pulay_gradient: Vec<[f64; 3]>,
    /// Classical nuclear-repulsion derivative.
    pub nuclear_repulsion_gradient: Vec<[f64; 3]>,
    /// D3 plus gCP Cartesian gradient, evaluated once after SCF and reused here.
    pub molecular_correction_gradient: Vec<[f64; 3]>,
    /// Number of canonical shell quartets considered by the Coulomb gradient.
    pub eri_gradient_shell_quartets_considered: usize,
    /// Number of shell quartets rejected by Schwarz or density screening.
    pub eri_gradient_shell_quartets_screened: usize,
    /// Number of shell quartets evaluated by the fused derivative engine.
    pub eri_gradient_shell_quartets_evaluated: usize,
    /// Fitted Coulomb derivative details, including auxiliary-basis response.
    pub rijk_gradient_timings: Option<crate::integrals::ri_jk_gradient::RiJkGradientTimings>,
    /// Time used by one-electron derivative integrals and their contraction.
    pub one_electron_gradient_seconds: f64,
    /// Time used by the Coulomb/exact-exchange ERI derivative contraction.
    pub two_electron_gradient_seconds: f64,
    /// Time used by the exchange-correlation grid gradient.
    pub xc_gradient_seconds: f64,
    /// Time used by overlap derivatives and the Pulay contraction.
    pub pulay_gradient_seconds: f64,
    /// Time used by the nuclear-repulsion derivative.
    pub nuclear_repulsion_gradient_seconds: f64,
    /// Already paid during post-SCF correction evaluation; no second D3/gCP
    /// pass is performed for the gradient job.
    pub molecular_correction_gradient_seconds: f64,
    /// Time for all gradient work after the converged wavefunction is available.
    pub gradient_seconds: f64,
    /// Time for the RKS calculation followed by its analytical gradient.
    pub wall_time_seconds: f64,
}

impl RksGradientResult {
    /// Largest absolute Cartesian component of the total gradient.
    pub fn maximum_component(&self) -> f64 {
        self.gradient
            .iter()
            .flat_map(|atom| atom.iter())
            .fold(0.0_f64, |maximum, &value| maximum.max(value.abs()))
    }
}
