//! RPA-xTB dynamic-correlation correction.
//!
//! This module is intentionally split into small files. The public API is
//! re-exported here, while the implementation lives in named modules.

pub mod configurations;
pub mod correction;
pub mod labels;
pub mod matrices;
pub mod solver;
pub mod spectrum;
pub mod transition_density;
pub mod types;
pub mod xtb;

#[cfg(test)]
mod tests;

pub use correction::{rpa_xtb_correction, tda_xtb_spectrum};
pub use types::{
    RpaAtomicHardnessSource, RpaConfiguration, RpaKernelModel, RpaTransitionChargeDiagnostics,
    RpaXtbInput, RpaXtbOptions, RpaXtbResult, RpaXtbStability, TdaXtbResult,
};
pub use xtb::{rpa_xtb_correction_from_xtb, tda_xtb_spectrum_from_xtb};
