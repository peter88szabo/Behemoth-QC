//! Shared closed-shell CC2 and ADC(2) settings and results in atomic units.
use crate::correlation::adc2::Adc2Scaling;
use anyhow::{ensure, Result};

/// Select the equations before building a contraction plan. A fit
/// changes the integral factors independently of this selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::correlation) enum Theory {
    Cc2,
    Adc2(Adc2Scaling),
}
impl Theory {
    /// Method label for response diagnostics and convergence failures.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cc2 => "CC2",
            Self::Adc2(scaling) => scaling.name(false),
        }
    }

    /// The input block used to change the requested excitation window.
    pub fn block(self) -> &'static str {
        match self {
            Self::Cc2 => "@cc2",
            Self::Adc2(_) => "@adc2",
        }
    }
}

/// Spin of a spin-adapted CC2 or ADC(2) response to a closed-shell RHF reference.
/// Root labels are counted separately for each channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cc2Spin {
    Singlet,
    Triplet,
}

/// Specify the correlated orbital window, integral model and response
/// solve for either second-order model. No virtuals are frozen. A fit applies only to correlation.
#[derive(Clone, Debug)]
pub struct Cc2Options {
    pub frozen_occupied_orbitals: usize,
    /// Set to the correlation fitting basis for RI-CC2 or RI-ADC(2). None uses the
    /// reference's conventional four-centre repulsion integrals.
    pub auxiliary_basis: Option<String>,
    /// Number of positive excitation roots to request. Zero is ground only.
    pub roots: usize,
    pub spin: Cc2Spin,
    /// Select the state whose total energy and derivatives will be returned.
    /// None is the ground state. Some(0) is the lowest requested excited state.
    pub state: Option<usize>,
    /// Job-local overlap anchor. A clone shares the initial geometry.
    /// Matching uses normalized right singles amplitudes in the AO metric.
    pub root_following: Option<crate::hamiltonian::tddft::root_following::SharedRootFollowing>,
    /// Euclidean residual target in hartree for cluster and excited amplitudes.
    pub tolerance: f64,
    pub max_iterations: usize,
    /// Minimum absolute energy denominator (Eh) in the folded equations.
    pub pole_tolerance: f64,
    pub max_memory_mb: usize,
    pub verbosity: usize,
}
impl Default for Cc2Options {
    fn default() -> Self {
        Self {
            frozen_occupied_orbitals: 0,
            auxiliary_basis: None,
            roots: 0,
            spin: Cc2Spin::Singlet,
            state: None,
            root_following: None,
            tolerance: 1.0e-9,
            max_iterations: 80,
            pole_tolerance: 1.0e-9,
            max_memory_mb: crate::numeric::memory::default_max_memory_mb(),
            verbosity: 0,
        }
    }
}
impl Cc2Options {
    /// Reject undefined branches and impractical control values before
    /// allocating the integral representation.
    pub(super) fn validate(&self, singles: usize, name: &str) -> Result<()> {
        ensure!(
            self.tolerance.is_finite() && self.tolerance > 0. && self.tolerance < 1.,
            "invalid {name} residual tolerance"
        );
        ensure!(
            self.pole_tolerance.is_finite() && self.pole_tolerance > 0. && self.pole_tolerance < 1.,
            "invalid {name} pole tolerance"
        );
        ensure!(
            self.max_iterations > 0,
            "{name} requires a positive iteration limit"
        );
        ensure!(
            self.roots <= singles,
            "requested {} {name} roots for {singles} active singles",
            self.roots
        );
        if let Some(i) = self.state {
            ensure!(
                i < self.roots,
                "the selected {name} state must be included in the requested roots"
            )
        }
        if let Some(aux) = &self.auxiliary_basis {
            ensure!(!aux.trim().is_empty(), "empty RI-{name} correlation basis")
        }
        Ok(())
    }
}
/// An isolated real right root. The singles component uses Euclidean norm
/// one and has occupied-major order. It is not a transition density or an
/// oscillator strength. The residual refers to the full right eigenproblem.
#[derive(Debug, Clone)]
pub struct Cc2Root {
    pub excitation_energy: f64,
    pub residual_norm: f64,
    pub singles: Vec<f64>,
}
/// Correlation energies are relative to the converged RHF determinant.
/// total_energy is ground_state_energy plus the selected excitation.
#[derive(Debug, Clone)]
pub struct Cc2Result {
    pub reference_energy: f64,
    pub correlation_energy: f64,
    pub ground_state_energy: f64,
    pub total_energy: f64,
    pub roots: Vec<Cc2Root>,
    /// Selected index after any character tracking, in current energy order.
    pub state: Option<usize>,
    /// Closest resolved excitation to this state (including an extra
    /// neighbour above the search window if available), in hartree.
    pub state_gap: Option<f64>,
    /// Ground singles iterations, always zero for ADC(2) with MP2 doubles.
    pub iterations: usize,
    pub amplitude_residual: f64,
    pub response_iterations: usize,
    pub active_occupied: usize,
    pub virtual_orbitals: usize,
    pub fitting_rank: Option<usize>,
}
