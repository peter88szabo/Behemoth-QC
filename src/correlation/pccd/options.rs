use anyhow::{bail, Result};

use crate::numeric::memory::default_max_memory_mb;

/// Controls a restricted pair-coupled-cluster-doubles calculation.
///
/// The defaults reproduce QuAcK's `pCCD.f90` on a Hartree-Fock reference, which
/// is the path Stage 1 is validated against. Anything that would change the
/// converged amplitudes is opt-in, so a bare call stays comparable digit for
/// digit with the reference implementation.
#[derive(Debug, Clone)]
pub struct PccdOptions {
    /// Maximum memory available to the integral transformation in MiB.
    pub max_memory_mb: usize,

    /// Number of lowest-energy doubly occupied orbitals excluded from the
    /// correlation treatment. Zero requests all-electron pCCD.
    pub frozen_occupied_orbitals: usize,

    /// Number of highest-energy virtual orbitals excluded.
    ///
    /// The virtual space dominates the pair space, so this is the main lever on
    /// cost. It is an approximation and is reported, never applied silently.
    pub frozen_virtual_orbitals: usize,

    /// Convergence threshold on the largest absolute amplitude residual.
    pub amplitude_threshold: f64,

    /// Maximum amplitude iterations before the solve is declared failed.
    pub max_amplitude_iterations: usize,

    /// Number of retained DIIS vectors. Values below two disable extrapolation,
    /// matching QuAcK's `max_diis > 1` test.
    pub diis_depth: usize,

    /// Smallest allowed absolute pair energy denominator in Hartree.
    ///
    /// A denominator below this means the reference has a vanishing gap, where
    /// the Jacobi update that divides by it is meaningless.
    pub denominator_tolerance: f64,

    /// Convergence threshold on the largest orbital-gradient element.
    pub orbital_threshold: f64,

    /// Maximum orbital-optimisation macro-iterations.
    pub max_orbital_iterations: usize,

    /// Level shift added to the diagonal preconditioner, and the floor below
    /// which its curvature is not trusted. Keeps the step finite where the
    /// Fock difference or the occupation difference vanishes.
    pub orbital_level_shift: f64,

    /// Smallest curvature the diagonal preconditioner will divide by.
    ///
    /// Dominates the step for the nearly flat occupied-occupied and
    /// virtual-virtual rotations, where the Fock-difference estimate is close
    /// to zero and an unfloored division produces a step limited only by the
    /// trust radius.
    pub orbital_curvature_floor: f64,

    /// Largest trust radius (norm of the rotation-parameter step) of the
    /// trust-region optimiser, and its starting value; PyBEST's 0.75. The
    /// line-search optimiser does not read it.
    pub orbital_trust_radius: f64,

    /// Which orbital optimiser OO-pCCD uses.
    pub orbital_solver: PccdOrbitalSolver,

    /// Backtracking halvings, and doubling expansions, attempted per
    /// macro-iteration.
    pub orbital_line_search_steps: usize,


    /// Number of (step, gradient-change) pairs L-BFGS retains.
    pub orbital_history: usize,

    /// Controls summary output. Zero is silent, one prints energies and
    /// timings, two adds the per-iteration amplitude and orbital tables.
    pub verbosity: u8,
}

/// The OO-pCCD orbital optimiser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PccdOrbitalSolver {
    /// PyBEST's optimiser: Newton step on the signed exact diagonal Hessian
    /// in a 0.75 trust region (double dogleg), natural-orbital re-sorting
    /// (`orbital_trust_region.rs`). Finds the stationary point PyBEST reports.
    /// A better Hessian model (an ARH-style secant model was tried) sees the
    /// negative curvature the diagonal hides and descends past that point:
    /// water/6-31G -76.04871 against PyBEST -76.03290 Eh.
    TrustRegion,
    /// The same trust region as a minimiser: `|diagonal|` + L-BFGS. Leaves a
    /// saddle of the pCCD energy and can descend far below it.
    TrustRegionDescent,
    /// The earlier L-BFGS line search with step doubling (`driver.rs`).
    LineSearch,
}

impl Default for PccdOptions {
    fn default() -> Self {
        Self {
            max_memory_mb: default_max_memory_mb(),
            frozen_occupied_orbitals: 0,
            frozen_virtual_orbitals: 0,
            amplitude_threshold: 1.0e-10,
            max_amplitude_iterations: 256,
            diis_depth: 8,
            denominator_tolerance: 1.0e-12,
            orbital_threshold: 1.0e-6,
            max_orbital_iterations: 200,
            orbital_level_shift: 1.0e-3,
            orbital_curvature_floor: 0.5,
            orbital_trust_radius: 0.75,
            orbital_solver: PccdOrbitalSolver::TrustRegion,
            orbital_line_search_steps: 12,
            orbital_history: 20,
            verbosity: 1,
        }
    }
}

impl PccdOptions {
    /// Validates numerical settings before any integral is transformed.
    pub(super) fn validate(&self) -> Result<()> {
        if self.max_memory_mb == 0 {
            bail!("pCCD max_memory_mb must be greater than zero");
        }
        if !self.amplitude_threshold.is_finite() || self.amplitude_threshold <= 0.0 {
            bail!(
                "pCCD amplitude_threshold must be finite and greater than zero, got {}",
                self.amplitude_threshold
            );
        }
        if self.max_amplitude_iterations == 0 {
            bail!("pCCD max_amplitude_iterations must be greater than zero");
        }
        if !self.denominator_tolerance.is_finite() || self.denominator_tolerance <= 0.0 {
            bail!(
                "pCCD denominator_tolerance must be finite and greater than zero, got {}",
                self.denominator_tolerance
            );
        }
        if !self.orbital_threshold.is_finite() || self.orbital_threshold <= 0.0 {
            bail!(
                "pCCD orbital_threshold must be finite and greater than zero, got {}",
                self.orbital_threshold
            );
        }
        if !self.orbital_trust_radius.is_finite() || self.orbital_trust_radius <= 0.0 {
            bail!(
                "pCCD orbital_trust_radius must be finite and greater than zero, got {}",
                self.orbital_trust_radius
            );
        }
        if !self.orbital_level_shift.is_finite() || self.orbital_level_shift <= 0.0 {
            bail!(
                "pCCD orbital_level_shift must be finite and greater than zero, got {}",
                self.orbital_level_shift
            );
        }
        Ok(())
    }
}
