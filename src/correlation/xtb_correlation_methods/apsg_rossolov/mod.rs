//! Rassolov-type strongly orthogonal geminal correction machinery.
//!
//! This module intentionally keeps implementation code out of the module root.
//! The current implementation is the first practical Rassolov stage for this
//! codebase: fixed localized orbitals, variational geminal coefficients for
//! arbitrary subspace sizes, and direct energy-tested Arai subspace migration.
//! Self-consistent SSG density feedback and orbital rotations are exposed as
//! options but are not silently approximated here.

pub mod correction;
mod integrals;
mod localization;
mod migration;
mod pair_hamiltonian;
mod partition;
#[cfg(test)]
mod tests;
pub mod types;
pub mod xtb;

pub use correction::rassolov_ssg_correction;
pub use types::{
    RassolovMigrationEvent, RassolovSsgGeminal, RassolovSsgInput, RassolovSsgLocalization,
    RassolovSsgOptions, RassolovSsgResult, RassolovSsgSubspace,
};
pub use xtb::rassolov_ssg_correction_from_xtb;
