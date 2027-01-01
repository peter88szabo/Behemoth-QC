//! Grimme-style simplified TD-DFT (sTD-DFT) and Tamm-Dancoff (sTDA).
//!
//! See Grimme, <https://doi.org/10.1063/1.4811331> (sTDA), Bannwarth
//! and Grimme, <https://doi.org/10.1016/j.comptc.2014.02.023> (sTDDFT),
//! and Grimme and Bannwarth, <https://doi.org/10.1063/1.4959605> (xTB4sTDA).
//!
//! [`stddft_spectrum`] is the Hamiltonian-independent closed-shell response
//! engine; [`unrestricted_stddft_spectrum`] is its explicit-spin open-shell
//! counterpart. [`StddftResponseMode::Stda`] solves A' alone (B'=0), while
//! [`StddftResponseMode::Stddft`] includes the published B' matrix through a
//! symmetric Casida transformation. Dedicated adapters supply global-hybrid
//! RKS/UKS, published sTDA-xTB, Behemoth GFN1-xTB, or TASI SEOEM orbitals.

mod charges;
mod configurations;
mod dft;
mod kernels;
mod matrix;
mod original_xtb;
mod solver;
mod spectrum;
mod tasi;
mod types;
mod unrestricted;
mod xtb;

#[cfg(test)]
mod tests;

pub use dft::stddft_spectrum_from_rks;
pub use original_xtb::{
    stda_spectrum_from_original_xtb, OriginalStdaXtbOptions, StddftOrbitalSource,
};
pub use solver::stddft_spectrum;
pub use tasi::{stda_spectrum_from_tasi, tasi_stda_default_options};
pub use types::{
    global_hybrid_kernel_exponents, StddftConfiguration, StddftConfigurationOrigin,
    StddftDiagnostics, StddftHardnessSource, StddftInput, StddftKernelParameterization,
    StddftOptions, StddftResponseMode, StddftResult, StddftRootContribution, StddftSolver,
    StddftSpinChannel,
};
pub use unrestricted::{
    stddft_spectrum_from_uks, unrestricted_stddft_spectrum, StddftOrbitalSpin,
    UnrestrictedStddftConfiguration, UnrestrictedStddftInput, UnrestrictedStddftResult,
    UnrestrictedStddftRootContribution,
};
pub use xtb::stda_spectrum_from_xtb;

#[cfg(all(test, feature = "libxc"))]
mod rijk_tests;
