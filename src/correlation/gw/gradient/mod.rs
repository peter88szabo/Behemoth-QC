//! Analytic nuclear gradients of GW quasiparticle energies.
//!
//! Reverse mode in two layers:
//!
//! 1. [`spectral_adjoint`] differentiates the spectral G0W0 energies with
//!    respect to their primitive inputs: orbital energies, `(ia|jb)` and
//!    `(pq|jb)`.  The RPA eigenproblem enters through Daleckii-Krein divided
//!    differences, so no eigenvector derivative is ever formed.
//! 2. [`orbital_response`] turns those adjoints into a nuclear gradient with
//!    canonical RHF orbital relaxation (algebraic oo/vv multipliers and one
//!    Z-vector solve) and AO derivative integrals.
//!
//! Scope: RHF or closed-shell (hybrid-)GGA Kohn-Sham reference, exact
//! four-centre integrals, full direct-RPA screening, Newton or linearised
//! quasiparticle equation, static BSE (TDA or full) on top.

mod bse;
mod initial_screen;
mod optical;
mod contour;
mod driver;
mod evgw;
mod factorised;
#[cfg(feature = "libxc")]
mod kohn_sham;
mod orbital_response;
mod rpa;
mod spectral_adjoint;
#[cfg(test)]
mod tests;

pub use bse::{
    closed_shell_bse_gradient, BseFollowStep, BseGradientResult, BseRootFollower, BseStateSelection,
};
pub use contour::closed_shell_g0w0_contour_gradient;
pub use driver::{
    closed_shell_evgw_gradient, closed_shell_g0w0_gradient, G0W0GradientResult, GwGradientOptions, GwIntegralSource,
    QuasiparticleWindow,
};
#[cfg(feature = "libxc")]
pub use kohn_sham::{
    closed_shell_kohn_sham_bse_gradient, closed_shell_kohn_sham_evgw_gradient,
    closed_shell_kohn_sham_g0w0_contour_gradient, closed_shell_kohn_sham_g0w0_gradient,
    closed_shell_kohn_sham_rpa_gradient,
};
pub use orbital_response::RelaxedGradient;
pub use rpa::{closed_shell_rpa_gradient, RpaGradientResult};
