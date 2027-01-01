//! Canonical unrestricted (UHF-reference) MP2.
//!
//! This is the open-shell counterpart of [`crate::correlation::mp2`], for a
//! genuine UHF single-determinant reference (independently optimized alpha
//! and beta canonical orbitals, so `F^sigma_ai = 0` already holds and no
//! semicanonicalization is needed).
//!
//! See `energy.rs` for the three-spin-sector energy expression and why it is
//! a genuinely different formula from the closed-shell one, not a relabeling
//! of it.

mod driver;
pub(crate) mod energy;
mod options;
mod output;
mod result;

pub use driver::unrestricted_mp2;
pub(crate) use driver::validate_occupations;
pub use options::UmpOptions;
pub use result::UmpResult;
pub use super::mp2::derivatives::{unrestricted_mp2_gradient, unrestricted_mp2_hessian};

#[cfg(test)]
mod tests;
