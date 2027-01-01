//! Multi-stage workflows composed from library calculations.

pub mod counterpoise;
#[cfg(test)]
#[path = "counterpoise_tests.rs"]
mod counterpoise_tests;
pub mod embedded_spectra;
pub mod emission_driver;
#[cfg(test)]
#[path = "emission_driver_tests.rs"]
mod emission_driver_tests;
pub mod emission_spectrum;
#[cfg(test)]
#[path = "emission_spectrum_tests.rs"]
mod emission_spectrum_tests;
pub mod frame_identity;
pub mod frame_properties;
pub mod spectra_checkpoint;
