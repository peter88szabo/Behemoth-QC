//! Harmonic molecular spectroscopy in the electric dipole approximation.
//!
//! For harmonic vibronic and resonance Raman theory see Baiardi, Bloino
//! and Barone, <https://doi.org/10.1021/ct400450k> and
//! <https://doi.org/10.1063/1.4895534>. The resonance Raman routine uses
//! a sum over intermediate states in the frequency domain.
//!
//! Use the vertical gradient for a short-time estimate or compare projected
//! modes at two minima with a Duschinsky transformation. Signed harmonic
//! overlaps support Franck–Condon and Herzberg–Teller spectra and coherent
//! resonance Raman amplitudes. Time correlation gives a separate thermal
//! spectrum with a Gaussian linewidth.
//!
//! Masses in amu, coordinates in bohr and wavenumbers in cm⁻¹. Cartesian
//! mode columns are mass-normalized in atomic units as in super::normal_modes.

mod band_shape;
#[cfg(test)]
mod band_shape_tests;
mod correlation;
#[cfg(test)]
mod correlation_tests;
mod duschinsky;
mod franck_condon;
mod harmonic;
#[cfg(test)]
mod harmonic_tests;
mod herzberg_teller;
#[cfg(all(test, feature = "libxc"))]
mod integration_tests;
mod resonance_raman;
mod spectroscopy;
#[cfg(test)]
mod spectroscopy_tests;
#[cfg(test)]
mod tests;
mod thermal;
mod units;

pub use band_shape::{vibronic_band, BandKind, VibronicBand};
pub use duschinsky::{align_geometry, duschinsky, Duschinsky, ModeCorrespondence};
pub use franck_condon::{franck_condon_activity, FranckCondonAnalysis, ModeActivity};
pub(crate) use harmonic::state_count;
pub use harmonic::{Coverage, HarmonicMap, Progression};
pub use herzberg_teller::{herzberg_teller_activity, HerzbergTellerActivity};
pub use resonance_raman::{resonance_raman, RamanLine};
pub use spectroscopy::{optical_lines, OpticalMoment, OpticalSum, VibronicLine};
pub use thermal::{correlation_profile, CorrelationOptions, CorrelationProfile};
use units::{AMU_TO_ELECTRON_MASS, CM1_TO_AU, LIGHT_SPEED_AU};

mod internal_conversion;
#[cfg(test)]
mod internal_conversion_tests;
mod kinetics;
pub use internal_conversion::{
    accepting_modes, internal_conversion, internal_conversion_sticks, promoting_modes,
    ConversionRate, ConversionSticks, PromotingMode,
};
pub use kinetics::{
    EventMoment, KineticEdge, KineticModel, KineticSnapshot, KineticSolution, PulseMoments,
};
