//! Analytical RKS and UKS Hessians for LDA, GGA and τ-meta-GGA,
//! including global and fixed-omega erf/erfc exchange.
//!
//! The spatial grid moves with the parent atom. We differentiate the
//! discretized XC energy (including the normalized weights) twice on a
//! fixed choice of radial and angular shells. Only first and second
//! derivatives of the local energy density are needed from LibXC.
//! VV10 uses a separate moving grid and a tiled two-point derivative.

mod driver;
pub(crate) mod cbse_force;
mod functional;
mod grid;
mod nonlocal;
mod point;
mod pt2;
pub(crate) use functional::{ResponseXc, WeightedGga};
pub(crate) use pt2::Pt2Grid;
#[cfg(test)]
mod tests;

pub use driver::{check_libxc_hessian_model, KsHessianResult};
