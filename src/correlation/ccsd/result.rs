//! The outcome of a closed-shell CCSD calculation.

use ndarray::{Array2, Array4};

use super::timings::CcsdTimings;

/// Converged (or last) closed-shell CCSD amplitudes and energies.
#[derive(Clone, Debug)]
pub struct CcsdResult {
    /// The reference determinant energy, nuclear repulsion included.
    pub reference_energy: f64,
    /// Frozen-core MP2 correlation energy of the starting amplitudes.
    pub mp2_correlation_energy: f64,
    /// CCSD correlation energy (without triples).
    pub correlation_energy: f64,
    /// CCSD total energy (without triples).
    pub total_energy: f64,
    /// The (T) correction when requested.
    pub triples_correction: Option<f64>,
    /// Active-space denominator checks, present only for a completed (T).
    pub triples_diagnostics: Option<crate::correlation::TriplesDiagnostics>,
    /// True only after evaluating the equations at the returned amplitudes.
    pub converged: bool,
    /// Dimensionless 2-norm of Ω/D at the returned T, even at the iteration
    /// limit. Symmetry-equivalent doubles have their full multiplicity.
    pub amplitude_residual_norm: f64,
    pub iterations: usize,
    /// `t_i^a` over the active window, `[o, v]`.
    pub t1: Array2<f64>,
    /// `t_ij^ab` over the active window, `[o, o, v, v]`.
    pub t2: Array4<f64>,
    /// `sqrt(sum t1^2 / (2 o))`, the closed-shell T1 diagnostic.
    pub t1_diagnostic: f64,
    pub frozen_occupied_orbitals: usize,
    pub frozen_virtual_orbitals: usize,
    pub active_occupied_orbitals: usize,
    pub active_virtual_orbitals: usize,
    /// "exact", `Cholesky <threshold>` or the RI auxiliary basis.
    pub integrals: String,
    pub timings: CcsdTimings,
}
