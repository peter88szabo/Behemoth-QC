//! Wave functions, density functionals, response theory and correlation energies.
pub mod ccsd;
pub mod dft;
pub mod double_hybrid;
pub mod frozen_core;
pub mod mp2;
pub mod ri_mp2;
pub mod rijk;
mod triples;
pub use triples::TriplesDiagnostics;
pub mod uccsd;
pub mod ump2;
#[cfg(test)]
mod triples_tests;
pub mod ac;
pub mod casci;
pub mod casscf;
pub mod nevpt2;
pub mod pccd;
pub mod dy2;
pub mod unoslgpt;
pub mod xtb_correlation_methods;
pub mod cc2;
pub mod adc2;
pub mod eom_ccsd;
mod cc_davidson;
pub mod gw;
pub use xtb_correlation_methods::{apsg_frozen, apsg_rossolov, rpa_xtb};
pub mod bse;

pub mod ring_series;
