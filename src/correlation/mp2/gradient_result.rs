use ndarray::Array2;

use super::result::Mp2Result;

/// Wall-clock decomposition of a conventional MP2 analytical gradient.
#[derive(Debug, Clone, Default)]
pub struct Mp2GradientTimings {
    pub pair_integral_transformation_seconds: f64,
    pub amplitude_formation_seconds: f64,
    pub amplitude_back_transformation_seconds: f64,
    pub dense_intermediate_seconds: f64,
    pub quarter_transformed_y_seconds: f64,
    pub z_vector_seconds: f64,
    pub effective_density_seconds: f64,
    /// One-time preparation of packed MP2 coefficients for ERI derivatives.
    pub two_electron_coefficient_seconds: f64,
    pub one_electron_derivative_seconds: f64,
    pub two_electron_derivative_seconds: f64,
    pub nuclear_repulsion_seconds: f64,
    pub gradient_seconds: f64,
    pub rhf_plus_gradient_seconds: f64,
}

/// Complete conventional all-electron RHF-MP2 energy and nuclear gradient.
#[derive(Debug, Clone)]
pub struct Mp2GradientResult {
    pub mp2: Mp2Result,
    /// Total RHF plus MP2 gradient in Hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    pub one_electron_gradient: Vec<[f64; 3]>,
    pub two_electron_gradient: Vec<[f64; 3]>,
    pub overlap_gradient: Vec<[f64; 3]>,
    pub nuclear_repulsion_gradient: Vec<[f64; 3]>,
    pub z_vector_norm: f64,
    pub z_iterations: usize,
    pub z_relative_residual: f64,
    pub z_maximum_residual: f64,
    pub z_used_gmres_fallback: bool,
    /// Relaxed (orbital-response-corrected) one-particle AO density matrix,
    /// `P_ref + P_unrelaxed_MP2 + P_Z-vector`, in the reference's own
    /// `basis_representation` (Cartesian or spherical -- *not* the
    /// Cartesian-only representation the one-electron derivative integrals
    /// use internally). Diagonalizing it in the Löwdin-orthogonalized AO
    /// basis gives the relaxed MP2 natural orbitals and occupations.
    pub relaxed_density: Array2<f64>,
    pub timings: Mp2GradientTimings,
}

impl Mp2GradientResult {
    pub fn maximum_component(&self) -> f64 {
        self.gradient
            .iter()
            .flat_map(|atom| atom.iter())
            .fold(0.0_f64, |maximum, value| maximum.max(value.abs()))
    }
}
