use anyhow::{bail, Result};

use crate::hamiltonian::hartree_fock::RhfEriAlgorithm;
use crate::molecule_integrals::EriShellScreening;

/// Numerical and diagnostic controls for a closed-shell MP2 gradient.
#[derive(Debug, Clone)]
pub struct Mp2GradientOptions {
    /// ERI derivative implementation used for the final direct contraction.
    pub eri_algorithm: RhfEriAlgorithm,
    /// Absolute shell and primitive screening tolerance.
    pub eri_screening_tolerance: f64,
    /// Shell-quartet bound used before derivative recurrence evaluation.
    pub eri_shell_screening: EriShellScreening,
    /// Maximum number of RHF Z-vector Krylov iterations.
    pub z_maximum_iterations: usize,
    /// Required Euclidean Z-vector residual relative to max(1,norm(y)).
    pub z_relative_tolerance: f64,
    /// Required largest absolute Z-vector residual component.
    pub z_maximum_tolerance: f64,
    /// Number of Arnoldi vectors retained by the restarted GMRES fallback.
    pub z_gmres_restart: usize,
    /// Safety floor used only by the orbital-gap preconditioner.
    pub z_preconditioner_floor: f64,
    /// Controls the standard gradient and timing report.
    pub verbosity: u8,
}

impl Default for Mp2GradientOptions {
    fn default() -> Self {
        Self {
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            eri_screening_tolerance: 1.0e-12,
            eri_shell_screening: EriShellScreening::Schwarz,
            z_maximum_iterations: 100,
            z_relative_tolerance: 1.0e-10,
            z_maximum_tolerance: 1.0e-9,
            z_gmres_restart: 24,
            z_preconditioner_floor: 1.0e-6,
            verbosity: 1,
        }
    }
}

impl Mp2GradientOptions {
    pub(crate) fn validate(&self) -> Result<()> {
        if !self.eri_screening_tolerance.is_finite() || self.eri_screening_tolerance < 0.0 {
            bail!("MP2-gradient ERI screening tolerance must be finite and nonnegative");
        }
        if self.z_maximum_iterations == 0 || self.z_gmres_restart == 0 {
            bail!("MP2-gradient Z-vector iteration limits must be positive");
        }
        if !self.z_relative_tolerance.is_finite()
            || !self.z_maximum_tolerance.is_finite()
            || !self.z_preconditioner_floor.is_finite()
            || self.z_relative_tolerance <= 0.0
            || self.z_maximum_tolerance <= 0.0
            || self.z_preconditioner_floor <= 0.0
        {
            bail!("MP2-gradient Z-vector tolerances must be finite and positive");
        }
        Ok(())
    }
}
