//! In-core RI-JK two-electron provider: restricted/unrestricted Fock builds
//! layered on [`crate::integrals::ri_jk`]'s density-fitted J and K.

mod options;
mod provider;

pub use options::RiJkOptions;
pub use provider::{RestrictedRiJkBuild, RiJkProvider, UnrestrictedRiJkBuild};
