//! Unrestricted spin-polarized Kohn--Sham DFT.

mod gradient;
mod initial_frontier;
pub(crate) mod kernel_gradient;
pub(crate) mod lda_kernel_gradient;
pub(crate) mod mgga_kernel_gradient;
#[cfg(all(test, feature = "libxc"))]
mod mgga_kernel_gradient_tests;
#[cfg(all(test, feature = "libxc"))]
mod lda_kernel_gradient_tests;
#[cfg(all(test, feature = "libxc"))]
mod kernel_gradient_tests;
mod gradient_reference;
mod gradient_result;
mod result;
pub(crate) mod scf;

pub use result::{UksIteration, UksPreliminaryScf, UksResult};
pub(crate) use scf::{open_shell_options, UksBuild};
pub use scf::{
    unrestricted_kohn_sham_gga, unrestricted_kohn_sham_hybrid_gga,
    unrestricted_kohn_sham_hybrid_mgga, unrestricted_kohn_sham_lda,
    unrestricted_kohn_sham_lda_with_functional, unrestricted_kohn_sham_mgga,
};

#[cfg(test)]
mod rijk_tests;
#[cfg(test)]
mod tests;
pub use gradient::{
    unrestricted_kohn_sham_gga_gradient, unrestricted_kohn_sham_hybrid_gga_gradient,
    unrestricted_kohn_sham_hybrid_mgga_gradient, unrestricted_kohn_sham_lda_gradient,
    unrestricted_kohn_sham_lda_gradient_with_functional,
    unrestricted_kohn_sham_mgga_gradient,
};
pub use gradient_result::UksGradientResult;

pub use kernel_gradient::{
    unrestricted_kernel_geometric_gradient, unrestricted_potential_geometric_gradient,
};
pub use lda_kernel_gradient::{
    unrestricted_lda_kernel_geometric_gradient, unrestricted_lda_potential_geometric_gradient,
};
pub use mgga_kernel_gradient::{
    unrestricted_mgga_kernel_geometric_gradient, unrestricted_mgga_potential_geometric_gradient,
};
