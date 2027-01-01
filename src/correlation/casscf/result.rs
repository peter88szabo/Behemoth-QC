//! The record a CASSCF calculation produces.

use ndarray::Array2;

use super::options::CasscfTimings;
use super::rdm::ActiveSpaceRdms;

/// A converged (or abandoned) CASSCF calculation.
#[derive(Debug, Clone)]
pub struct CasscfResult {
    /// Total energy: the averaged CI energy over the requested states.
    pub energy: f64,
    /// Energy of each CI root at the final orbitals.
    pub state_energies: Vec<f64>,
    /// `<S^2>` of each CI root at the final orbitals.
    pub state_spin_squared: Vec<f64>,
    /// Optimised orbitals.
    pub molecular_orbitals: Array2<f64>,
    /// Density matrices at the final orbitals.
    pub rdms: ActiveSpaceRdms,
    pub inactive_orbitals: Vec<usize>,
    pub active_orbitals: Vec<usize>,
    pub iterations: usize,
    pub converged: bool,
    /// Largest orbital-gradient element at the final orbitals.
    pub max_gradient: f64,
    pub timings: CasscfTimings,
    /// CI vectors at the final orbitals, one column per root (single block).
    pub ci_vectors: Array2<f64>,
    pub determinants: Vec<crate::correlation::xtb_correlation_methods::casci::Determinant>,
    /// Per-multiplicity CI solutions when several spins were averaged.
    pub ci_blocks: Vec<super::spin_blocks::BlockSolution>,
    /// Diagonal of `F^I + F^A` per MO after canonicalisation (empty without it).
    pub orbital_energies: Vec<f64>,
    /// Occupation per MO: 2 inactive, natural occupations active, 0 virtual
    /// (empty without canonicalisation).
    pub orbital_occupations: Vec<f64>,
    /// Orbital stability check, when requested. A converged orbital gradient
    /// and an inconclusive curvature search can coexist.
    pub stability: Option<super::stability::StabilityReport>,
}
