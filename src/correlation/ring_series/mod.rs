//! Analytic structure of the direct-ring series and the static phRPAx extension on RHF references.
//!
//! The direct-ring energy `E_c(l) = sum_m l^m E^(m)` of a finite positive-gap
//! reference, expanded in the Coulomb coupling `l`: its static diagnostic and
//! exact radius `R = 1 / rho(K_0)`, the coefficients to high order from one
//! eigenvalue sweep on the imaginary frequency axis, ratio and large-order
//! tests, positive-moment bounds, the conformal resummation fixed by `rho`,
//! the soft mode at negative coupling, and quadrature-free checks using the plasmon formula and the ring-CCD recursion.

mod conformal;
mod driver;
mod exchange;
mod frequency_series;
mod gap_kernel;
mod options;
mod plasmon;
mod ratio_tests;
mod result;
mod ring_ccd;
mod soft_mode;
mod static_diagnostic;

#[cfg(test)]
mod tests;

pub use driver::{analyse_ring_series, restricted_kohn_sham_ring_series, restricted_ring_series, RingSystem};
pub use exchange::ExchangeAnalysis;
pub use options::RingSeriesOptions;
pub use result::{
    ConformalSums, DenseChecks, GridCheck, MomentBounds, RatioTests, RingSeriesAnalysis,
    RingSeriesTimings, SoftMode, StaticDiagnostic,
};
