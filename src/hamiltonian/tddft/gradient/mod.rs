//! Analytical nuclear gradients of excitation energies.
//!
//! Follows Furche and Ahlrichs, *J. Chem. Phys.* **117**, 7433 (2002), with
//! the 2004 erratum (*ibid.* **121**, 12772).
//!
//! # Why a Lagrangian
//!
//! Differentiating an excitation energy directly needs the derivatives of the
//! MO coefficients, which means one coupled-perturbed solve per nuclear
//! degree of freedom -- `3N` of them. Furche and Ahlrichs instead make the
//! excitation energy *fully variational* by adding Lagrange multipliers that
//! enforce the ground-state SCF and orthonormality conditions:
//!
//! ```text
//! L[X,Y,Omega,C,Z,W] = G[X,Y,Omega] + sum_ia Z_ia F_ia - sum_pq W_pq (S_pq - delta_pq)
//! ```
//!
//! Because `L` is stationary in every parameter, the implicit dependence of
//! the coefficients on the perturbation drops out and the gradient becomes an
//! explicit derivative at fixed coefficients. The cost is **one** linear
//! solve, whatever the system size.
//!
//! # The three steps
//!
//! 1. solve the response equations for `Omega` and `|X,Y>` -- done elsewhere;
//! 2. solve the Z-vector equation `sum_jb (A+B)_ia,jb Z_jb = -R_ia` for the
//!    orbital-relaxation multipliers, then build the energy-weighted density
//!    `W`;
//! 3. contract the resulting densities with derivative integrals.
//!
//! # Why step 3 needs no new integral code
//!
//! The effective two-particle density (Furche Eq. 27) never has to be built.
//! It separates into products of one-particle-like matrices, so the
//! two-electron derivative contraction has the same *shape* as a ground-state
//! gradient -- a Coulomb-type contraction and an exchange-type one -- driven
//! by four matrices instead of one: the ground-state density `D`, the relaxed
//! difference density `P = T + Z`, and `(X+Y)`, `(X-Y)`.

mod derivative_integrals;
#[cfg(all(test, feature = "libxc"))]
mod derivative_integral_tests;
mod difference_density;
mod driver;
mod lagrangian;
mod relaxed;
mod response_solver;
#[cfg(test)]
mod response_solver_tests;
mod spin_blocks;
mod tda;
pub mod timings;
mod two_particle;
mod unrestricted_driver;
#[cfg(feature = "libxc")]
mod excited_state_xc;
#[cfg(feature = "libxc")]
mod restricted_excited_state_xc;
#[cfg(feature = "libxc")]
mod restricted_kohn_sham_driver;
#[cfg(feature = "libxc")]
mod hessian;
#[cfg(feature = "libxc")]
mod state_target;
#[cfg(feature = "libxc")]
pub use hessian::{
    restricted_kohn_sham_optical_hessian,
    check_excited_state_hessian, degenerate_excited_state_hessian, DegenerateStateHessian, StateMatrixElement,
    restricted_kohn_sham_excited_state_hessian_in_continuum,
    unrestricted_kohn_sham_excited_state_hessian_in_continuum,
    restricted_kohn_sham_excited_state_hessian, supports_restricted_excited_state_hessian,
    RestrictedExcitedStateHessianResult, RestrictedExcitedStateHessianTimings,
    unrestricted_kohn_sham_excited_state_hessian, supports_unrestricted_excited_state_hessian,
    UnrestrictedExcitedStateHessianResult, StateHessianResult,
};
#[cfg(feature = "libxc")]
mod unrestricted_kohn_sham_driver;
#[cfg(all(test, feature = "libxc"))]
mod continuum_gradient_tests;
#[cfg(all(test, feature = "libxc"))]
mod point_charge_tests;
#[cfg(all(test, feature = "libxc"))]
mod restricted_kohn_sham_driver_tests;
#[cfg(all(test, feature = "libxc"))]
mod unrestricted_kohn_sham_driver_tests;
mod unrestricted_two_particle;
mod zvector;

#[cfg(test)]
mod tests;

pub(crate) use difference_density::{unrelaxed_difference_density, DifferenceDensities};
pub(crate) use lagrangian::{
    energy_weighted_density, energy_weighted_density_spin, right_hand_side, right_hand_side_spin,
};
pub(crate) use relaxed::{
    relaxed_difference_density, relaxed_difference_density_spin, RelaxedDensity,
    SpinRelaxedDensity,
};
#[cfg(test)]
pub(crate) use driver::excited_state_gradient;
pub(crate) use driver::ExcitedStateGradient;
pub(crate) use unrestricted_driver::unrestricted_excited_state_gradient;
pub(crate) use two_particle::ExcitedDensities;
pub(crate) use unrestricted_two_particle::UnrestrictedExcitedDensities;
pub(crate) use spin_blocks::SpinBlocks;
pub(crate) use zvector::{solve_z_vector, solve_z_vector_spin, ZVectorOptions};

#[cfg(all(test, feature = "libxc"))]
mod kohn_sham_tests;

#[cfg(test)]
mod unrestricted_tests;
#[cfg(all(test, feature = "libxc"))]
mod unrestricted_kohn_sham_tests;

#[cfg(feature = "libxc")]
pub use restricted_kohn_sham_driver::{
    restricted_kohn_sham_excited_state_gradient,
    restricted_kohn_sham_excited_state_gradient_in_continuum,
    RestrictedExcitedStateGradientResult,
};
#[cfg(feature = "libxc")]
pub use unrestricted_kohn_sham_driver::{
    unrestricted_kohn_sham_excited_state_gradient,
    unrestricted_kohn_sham_excited_state_gradient_in_continuum,
    ExcitedStateDipole, UnrestrictedExcitedStateGradientResult,
};
