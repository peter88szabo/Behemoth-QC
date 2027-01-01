//! Exact molecular-orbital linear-response methods.
//!
//! Linear response, Casida, <https://doi.org/10.1142/9789812830586_0005>.
//! Tamm–Dancoff approximation, Hirata and Head-Gordon,
//! <https://doi.org/10.1016/S0009-2614(99)01149-5>. For the HF limits see
//! McLachlan and Ball, <https://doi.org/10.1103/RevModPhys.36.844> (TDHF),
//! and Foresman et al., <https://doi.org/10.1021/j100180a030> (CIS).
//!
//! This engine is deliberately separate from [`crate::hamiltonian::stddft`].
//! The simplified model uses damped monopole kernels and selected excitation
//! spaces, whereas this module starts from exact transformed electron-
//! repulsion integrals. Dense TDA and coupled TDDFT implementations remain the
//! numerical reference. TDA can additionally use AO-direct matrix-free block
//! Davidson operators for restricted and unrestricted HF, LDA, GGA, and
//! full-range hybrid-GGA references. Coupled TDDFT deliberately remains on the
//! dense symmetric Casida path.

mod gga;
mod gradient;
mod mgga;
#[cfg(feature = "libxc")]
mod continuum_spectrum;
mod environment_guard;
#[cfg(all(test, feature = "libxc"))]
mod continuum_tests;
#[cfg(test)]
mod environment_guard_tests;
mod integral_source;
mod range_integrals;
#[cfg(all(test, feature = "libxc", any(feature = "openblas", feature = "intel-mkl")))]
mod range_response_tests;
mod coupled_operator;
pub mod dominant;
#[cfg(test)]
mod dominant_tests;
mod unrestricted_coupled_operator;
#[cfg(test)]
mod unrestricted_coupled_operator_tests;
mod operator;
mod rhf;
mod rks;
mod solver;
#[cfg(feature = "libxc")]
pub(crate) use solver::solve_coupled;
mod stratmann;
mod types;
pub mod guess_extrapolation;
pub mod state_overlap;
pub mod root_following;
pub mod spin_flip;
#[cfg(test)]
#[path = "spin_flip_tests.rs"]
mod spin_flip_tests;
mod uks;

pub use integral_source::ResponseIntegralSource;
#[cfg(feature = "libxc")]
pub use continuum_spectrum::{unrestricted_excitations_in_continuum, ContinuumSpectrum};
#[cfg(feature = "libxc")]
pub use gradient::{
    restricted_kohn_sham_optical_hessian,
    check_excited_state_hessian, degenerate_excited_state_hessian, DegenerateStateHessian, StateMatrixElement,
    restricted_kohn_sham_excited_state_hessian_in_continuum,
    unrestricted_kohn_sham_excited_state_hessian_in_continuum,
    restricted_kohn_sham_excited_state_hessian, supports_restricted_excited_state_hessian,
    RestrictedExcitedStateHessianResult, RestrictedExcitedStateHessianTimings,
    unrestricted_kohn_sham_excited_state_hessian, supports_unrestricted_excited_state_hessian,
    UnrestrictedExcitedStateHessianResult, StateHessianResult,
    restricted_kohn_sham_excited_state_gradient,
    restricted_kohn_sham_excited_state_gradient_in_continuum,
    unrestricted_kohn_sham_excited_state_gradient,
    unrestricted_kohn_sham_excited_state_gradient_in_continuum,
    ExcitedStateDipole, RestrictedExcitedStateGradientResult,
    UnrestrictedExcitedStateGradientResult,
};
pub use gga::{
    build_exact_gga_response_matrices, build_exact_hybrid_gga_response_matrices,
    gga_tddft_from_rks_with_functional, hybrid_gga_tddft_from_rks_with_functional,
};
#[cfg(feature = "libxc")]
pub use gga::{hybrid_gga_tddft_from_rks, pbe_tddft_from_rks};
#[cfg(feature = "libxc")]
pub use mgga::{
    hybrid_mgga_tddft_from_rks, mgga_tddft_from_rks, unrestricted_hybrid_mgga_tddft_from_uks,
    unrestricted_mgga_tddft_from_uks,
};
pub use mgga::{
    hybrid_mgga_tddft_from_rks_with_functional, mgga_tddft_from_rks_with_functional,
    unrestricted_mgga_tddft_from_uks_with_functional,
};
pub use rhf::{build_exact_rhf_response_matrices, tdhf_from_rhf};
#[cfg(feature = "libxc")]
pub use rks::lda_tddft_from_rks;
pub use rks::{build_exact_lda_response_matrices, lda_tddft_from_rks_with_functional};
pub use solver::{solve_exact_response, solve_exact_response_with_configuration_dipoles};
pub use types::{
    ExactConfiguration, ExactOperatorTimings, ExactOrbitalSpin, ExactReferenceMethod,
    ExactResponseDiagnostics, ExactResponseMatrices, ExactResponseMode, ExactResponseOptions,
    ExactResponseResult, ExactResponseSolver, ExactSpinChannel, StateHessianSolver,
};
pub use uks::{
    build_exact_unrestricted_gga_response_matrices,
    build_exact_unrestricted_hybrid_gga_response_matrices,
    build_exact_unrestricted_lda_response_matrices,
    unrestricted_gga_tddft_from_uks_with_functional,
    unrestricted_hybrid_gga_tddft_from_uks_with_functional,
    unrestricted_lda_tddft_from_uks_with_functional,
};
#[cfg(feature = "libxc")]
pub use uks::{
    unrestricted_gga_tddft_from_uks, unrestricted_hybrid_gga_tddft_from_uks,
    unrestricted_lda_tddft_from_uks,
};

#[cfg(all(test, feature = "libxc"))]
mod fitted_tests;


#[cfg(test)]
mod coupled_operator_tests;
#[cfg(all(test, feature = "libxc"))]
mod mgga_tests;
#[cfg(test)]
mod tests;
