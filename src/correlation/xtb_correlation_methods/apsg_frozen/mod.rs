//! Frozen-subspace APSG post-SCF correction.
//!
//! This module is the public surface for the frozen-subspace APSG correction.
//! The implementation is split into focused submodules so localization backend
//! selection, orbital partitioning, geminal solving, xTB wrapping, and public
//! result types can evolve independently.
//!
//! Basic method in this frozen version:
//! 1. start from a converged xTB wavefunction;
//! 2. localize the occupied paired orbitals using PM or BoysApprox;
//! 3. assign one canonical virtual to each localized occupied orbital by
//!    population-pattern similarity;
//! 4. keep these two-orbital subspaces fixed, with no migration loop;
//! 5. solve one analytical 2x2 geminal problem per subspace and add the summed
//!    intra-pair static-correlation correction to the xTB energy.

mod correction;
mod geminal_solver;
mod localization_backend;
mod orbital_partition;
mod types;
mod xtb;

pub use correction::frozen_apsg_correction;
pub use types::{
    FrozenApsgGeminal, FrozenApsgInput, FrozenApsgLocalization, FrozenApsgLocalizationResult,
    FrozenApsgOptions, FrozenApsgResult,
};
pub use xtb::frozen_apsg_correction_from_xtb;

#[cfg(test)]
mod tests;
