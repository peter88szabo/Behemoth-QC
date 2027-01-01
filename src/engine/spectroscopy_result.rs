//! Public, owned records for harmonic spectroscopy. No files are needed to
//! use these values from a library client. Tables in the executable are
//! derived from these same values.

use super::{Excitation, Geometry, SpinChannel};
use crate::normalmode::raman_activity::RamanActivity;
use crate::normalmode::vibronic::{
    CorrelationProfile, Coverage, FranckCondonAnalysis, OpticalSum, VibronicLine,
};
use serde::Serialize;

/// A relaxed or user-supplied geometry. Vibrational quantities are absent
/// for an electronic-only calculation. Modes are Cartesian vectors in atom
/// order, one vector per positive vibrational frequency, L^T M L = I in au.
#[derive(Clone, Debug, Serialize)]
pub struct SpectroscopicSurface {
    pub geometry: Geometry,
    pub optimized: bool,
    pub energy_hartree: f64,
    pub max_force_hartree_per_bohr: f64,
    pub hessian_kind: Option<String>,
    pub frequencies_cm1: Vec<f64>,
    pub modes: Vec<Vec<f64>>,
    pub zero_point_hartree: Option<f64>,
}

/// Projected overlap J (excited modes by ground modes), excited-state
/// dimensionless displacement K and the *squared* vacuum overlap.
#[derive(Clone, Debug, Serialize)]
pub struct ModeMixing {
    pub matrix: Vec<Vec<f64>>,
    pub displacement: Vec<f64>,
    pub singular_values: Vec<f64>,
    pub origin_fc: f64,
}

/// Positive-photon stick. The one-based mode list repeats an index for each
/// quantum of that mode. The origin has an empty list. Energy is in hartrees.
#[derive(Clone, Debug, Serialize)]
pub struct SpectralLine {
    pub final_quanta: Vec<usize>,
    #[serde(flatten)]
    pub optical: VibronicLine,
}

/// Initial-well transition moment and optional derivatives with respect to
/// dimensionless modes. Absorption observables are oscillator strengths.
/// Emission observables are Einstein A coefficients in inverse seconds.
#[derive(Clone, Debug, Serialize)]
pub struct OpticalBand {
    pub transition_dipole_au: [f64; 3],
    pub derivatives_au: Option<Vec<[f64; 3]>>,
    pub sticks: Vec<SpectralLine>,
    pub sum: Option<OpticalSum>,
    pub profile: Option<CorrelationProfile>,
}

/// Coherent fundamental Stokes line. Mode numbers start at one. Complex
/// components use [real, imaginary] pairs in scattered-by-incident order.
/// These intensities are relative within the one-state model.
#[derive(Clone, Debug, Serialize)]
pub struct StokesLine {
    pub mode: usize,
    pub shift_cm1: f64,
    pub laser_ev: f64,
    pub scattered_ev: f64,
    pub tensor_au: [[[f64; 2]; 3]; 3],
    pub total: f64,
    pub parallel: f64,
    pub perpendicular: f64,
    pub condon: f64,
    pub truncation_bound: f64,
}

/// The four distinct transition energies and the property calculations
/// requested for the two wells. Static Raman alone uses one ground well.
/// The selected state at the second endpoint is reported by the parent
/// calculation result. The initial label and moment are retained here.
#[derive(Clone, Debug, Serialize)]
pub struct SpectroscopyResult {
    /// Spin of the selected response, independent of the closed-shell
    /// reference multiplicity. A ground-only Raman job has no such root.
    pub channel: Option<SpinChannel>,
    pub ground: SpectroscopicSurface,
    pub excited: Option<SpectroscopicSurface>,
    pub initial_transition: Option<Excitation>,
    pub final_overlap: Option<f64>,
    pub vertical_absorption_ev: Option<f64>,
    pub vertical_emission_ev: Option<f64>,
    pub adiabatic_ev: Option<f64>,
    pub zero_zero_ev: Option<f64>,
    pub ground_deformation_ev: Option<f64>,
    pub excited_relaxation_ev: Option<f64>,
    pub duschinsky: Option<ModeMixing>,
    pub vertical_gradient: Option<FranckCondonAnalysis>,
    pub absorption: Option<OpticalBand>,
    pub emission: Option<OpticalBand>,
    pub resonance_raman: Vec<StokesLine>,
    pub intermediate_coverage: Option<Coverage>,
    pub static_raman: Vec<RamanActivity>,
}
