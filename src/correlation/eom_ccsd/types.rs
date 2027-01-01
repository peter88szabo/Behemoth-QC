//! Public closed-shell neutral excitation interface (atomic units).

use anyhow::{ensure, Result};

/// Charge-conserving, spin-adapted excitations of a singlet RHF determinant.
/// Each triplet is represented by its M_S = 0 member exactly once.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EomSpin {
    Singlet,
    Triplet,
}

/// In-memory execution of the neutral response equations. The compact
/// schedule uses exact pair transformations and shorter tensor lifetimes.
/// The triples correction reads intermediates unique to the original plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum EomAlgorithm {
    /// Use the compact schedule for ordinary EOM-CCSD, legacy for CCSD*.
    #[default]
    Auto,
    /// Request the compact schedule explicitly.
    Compact,
    /// Retain the full spin-block graph for comparison.
    Legacy,
}

/// Select an EOM-EE-CCSD surface. The reference is restricted and
/// canonical. Roots in a spin sector are numbered from zero in Rust.
/// For an energy spectrum without choosing a surface, leave state unset.
#[derive(Clone, Debug)]
pub struct EomOptions {
    /// Number of lowest spatial occupied orbitals frozen in both T and R.
    pub frozen_occupied_orbitals: usize,
    /// Correlation fitting basis for RI-EOM-CCSD. None selects exact ERIs.
    /// Both options use a canonical RHF determinant with exact J and K.
    pub auxiliary_basis: Option<String>,
    /// Number of excited roots. A zero value requests only the ground state.
    pub roots: usize,
    pub spin: EomSpin,
    pub algorithm: EomAlgorithm,
    /// Stanton–Gauss perturbative triples correction to each excited state.
    pub perturbative_triples: bool,
    /// None selects the CCSD ground energy, Some(0) selects S1 or T1.
    pub state: Option<usize>,
    /// Optional AO-overlap matching by the normalized singles character.
    pub root_following: Option<crate::hamiltonian::tddft::root_following::SharedRootFollowing>,
    /// Maximum unprojected Davidson residual norm in hartree.
    pub tolerance: f64,
    pub max_iterations: usize,
    pub max_memory_mb: usize,
    pub verbosity: usize,
}
impl Default for EomOptions {
    fn default() -> Self {
        Self {
            frozen_occupied_orbitals: 0,
            auxiliary_basis: None,
            roots: 1,
            spin: EomSpin::Singlet,
            algorithm: EomAlgorithm::Auto,
            perturbative_triples: false,
            state: None,
            root_following: None,
            tolerance: 1.0e-9,
            max_iterations: 100,
            max_memory_mb: crate::numeric::memory::default_max_memory_mb(),
            verbosity: 0,
        }
    }
}
impl EomOptions {
    /// Select the same contraction policy for a surface and its derivatives.
    pub fn use_compact(&self) -> bool {
        !self.perturbative_triples && self.algorithm != EomAlgorithm::Legacy
    }

    /// Check the requested surface against the dimension of the CIS
    /// start space, before allocating Davidson basis vectors.
    pub(super) fn validate(&self, singles: usize) -> Result<()> {
        if let Some(aux) = &self.auxiliary_basis {
            ensure!(
                !aux.trim().is_empty(),
                "empty RI-EOM-CCSD correlation basis"
            );
            ensure!(
                self.use_compact(),
                "RI-EOM-CCSD needs the compact schedule and does not support EOM-CCSD*"
            );
        }
        ensure!(
            !(self.perturbative_triples && self.algorithm == EomAlgorithm::Compact),
            "EOM-CCSD* requires the legacy intermediates. Use algorithm = auto or legacy"
        );
        ensure!(
            self.tolerance.is_finite() && self.tolerance > 0. && self.tolerance < 1.,
            "invalid EOM-CCSD residual tolerance"
        );
        ensure!(
            self.max_iterations > 0,
            "EOM-CCSD requires a positive iteration limit"
        );
        ensure!(
            self.roots <= singles,
            "requested {} EOM-CCSD roots for {singles} active singles",
            self.roots
        );
        ensure!(
            !self.perturbative_triples || self.roots > 0,
            "EOM-CCSD* requires excited roots. Use CCSD or CCSD(T) for the ground state"
        );
        if let Some(i) = self.state {
            ensure!(
                i < self.roots,
                "the selected EOM-CCSD state must be included among the requested roots"
            )
        }
        Ok(())
    }
}
/// Vertical excitation and full right eigenvector residual, both in Eh.
/// The norm fraction refers to the unit-norm right vector, not a
/// transition probability. Singles are separately normalized for tracking.
#[derive(Clone, Debug)]
pub struct EomRoot {
    /// Corrected energy difference from the CCSD reference, in Eh.
    pub excitation_energy: f64,
    /// Eigenvalue of the parent CCSD Jacobian in Eh.
    pub ccsd_excitation_energy: f64,
    /// Final state correction to that eigenvalue, in Eh, if requested.
    pub triples_correction: Option<f64>,
    pub residual_norm: f64,
    pub singles_weight: f64,
    pub singles: Vec<f64>,
}
/// Correlation energies are relative to the converged RHF determinant.
/// total_energy is ground_state_energy plus the selected excitation.
#[derive(Debug, Clone)]
pub struct EomResult {
    pub reference_energy: f64,
    pub correlation_energy: f64,
    pub ground_state_energy: f64,
    pub total_energy: f64,
    pub roots: Vec<EomRoot>,
    /// Selected index after any character tracking, in parent CCSD energy order.
    pub state: Option<usize>,
    /// Closest resolved excitation to this state (including an extra
    /// neighbour above the search window if available), in hartree.
    pub state_gap: Option<f64>,
    pub iterations: usize,
    pub amplitude_residual: f64,
    pub response_iterations: usize,
    pub active_occupied: usize,
    pub virtual_orbitals: usize,
    /// Retained dimension of the Coulomb metric, present only for RI.
    pub fitting_rank: Option<usize>,
}
