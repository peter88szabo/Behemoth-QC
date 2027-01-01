//! Restricted closed-shell Kohn-Sham LDA implementation.
//!
//! Options, returned data, matrix helpers, formatted output, and the SCF driver
//! live in separate files. This module contains declarations and public exports
//! only, so the numerical work remains easy to locate and inspect.

pub(crate) mod kernel_gradient;
pub(crate) mod lda_kernel_gradient;
pub(crate) mod mgga_kernel_gradient;
#[cfg(all(test, feature = "libxc"))]
mod kernel_gradient_tests;
#[cfg(all(test, feature = "libxc"))]
mod mgga_kernel_gradient_tests;
pub(crate) mod gradient;
pub(super) mod gradient_reference;
mod gradient_result;
mod matrices;
mod options;
mod output;
mod result;
mod direct_fallback;
pub(crate) mod scf;

pub use gradient::{
    restricted_kohn_sham_gga_gradient, restricted_kohn_sham_gga_gradient_from_result,
    restricted_kohn_sham_hybrid_gga_gradient, restricted_kohn_sham_hybrid_mgga_gradient,
    restricted_kohn_sham_lda_gradient, restricted_kohn_sham_lda_gradient_from_result,
    restricted_kohn_sham_lda_gradient_with_functional,
    restricted_kohn_sham_mgga_gradient, restricted_kohn_sham_mgga_gradient_from_result,
};
pub use kernel_gradient::{
    kernel_geometric_gradient, potential_geometric_gradient, XcGradientTerm,
};
pub use lda_kernel_gradient::{
    restricted_lda_kernel_geometric_gradient, restricted_lda_potential_geometric_gradient,
};
pub use mgga_kernel_gradient::{
    restricted_mgga_kernel_geometric_gradient, restricted_mgga_potential_geometric_gradient,
};
pub use gradient_result::RksGradientResult;
pub use options::{CorrectedGrid, DftTwoElectronMode, RksOptions};
pub(crate) use result::FittedExchangeReference;
pub use result::{CorrectedGridStats, RksIteration, RksResult, RksTimings};
pub use scf::{
    restricted_kohn_sham_gga, restricted_kohn_sham_hybrid_gga, restricted_kohn_sham_hybrid_mgga,
    restricted_kohn_sham_lda, restricted_kohn_sham_mgga, restricted_kohn_sham_pbe,
};

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "libxc"))]
mod gga_rijk_tests;

#[cfg(all(test, feature = "libxc"))]
mod mgga_rijk_tests;
