use crate::correlation::mp2::frozen_core::{FrozenCoreOrbitalSpaces, FrozenCoreSelection};
use crate::correlation::mp2::Mp2GradientResult;

/// Detailed timings for a frozen-core RI-MP2 analytical gradient.
#[derive(Clone, Copy, Debug, Default)]
pub struct RiMp2GradientTimings {
    pub three_center_and_metric_seconds: f64,
    pub metric_factorization_seconds: f64,
    pub factor_and_amplitude_seconds: f64,
    pub dense_response_intermediates_seconds: f64,
    pub fitted_y_and_overlap_seconds: f64,
    pub z_vector_seconds: f64,
    pub relaxed_density_seconds: f64,
    pub fitted_adjoint_seconds: f64,
    pub one_electron_derivative_seconds: f64,
    pub separable_two_electron_derivative_seconds: f64,
    pub fitted_three_center_and_metric_derivative_seconds: f64,
    pub nuclear_repulsion_seconds: f64,
    pub gradient_seconds: f64,
    pub rhf_plus_gradient_seconds: f64,
}

/// Complete conventional-RHF plus frozen-core RI-MP2 gradient.
#[derive(Clone, Debug)]
pub struct RiMp2GradientResult {
    pub mp2_gradient: Mp2GradientResult,
    pub auxiliary_basis: String,
    pub auxiliary_functions: usize,
    pub selection: FrozenCoreSelection,
    pub orbital_spaces: FrozenCoreOrbitalSpaces,
    pub separable_two_electron_gradient: Vec<[f64; 3]>,
    pub fitted_three_center_gradient: Vec<[f64; 3]>,
    pub fitted_metric_gradient: Vec<[f64; 3]>,
    pub core_active_density_norm: f64,
    pub timings: RiMp2GradientTimings,
}

impl RiMp2GradientResult {
    pub fn maximum_component(&self) -> f64 {
        self.mp2_gradient.maximum_component()
    }
}
