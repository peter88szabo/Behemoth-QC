//! Complete-active-space self-consistent field.
//!
//! See Roos, Taylor and Siegbahn, <https://doi.org/10.1016/0301-0104(80)80045-0>,
//! and Siegbahn et al., <https://doi.org/10.1063/1.441359>. For common
//! orbitals across roots see Werner and Meyer, <https://doi.org/10.1063/1.440892>.
//!
//! CASSCF optimises the CI coefficients and the orbitals together. The CI half
//! is [`crate::correlation::xtb_correlation_methods::casci`], unchanged; the
//! orbital half is the generalised Fock built from the active-space density
//! matrices, stepped through `C -> C exp(kappa)` with
//! [`crate::solver::orbital_rotation`].
//!
//! What is new here is therefore small: the reduced density matrices, the
//! generalised Fock, and the macro-iteration that alternates them. Everything
//! else already existed for CASCI, pCCD's orbital optimisation, and qsGW's
//! self-consistency.
//!
//! # Module map
//!
//!   ci / ci_csf       determinant CI; spin-adapted CSF CI over the same sigma
//!   csf_basis         genealogical CSFs and the CSF <-> determinant transform
//!   ci_solve          the CI entry point: P-space start (ci_guess), solve, missed-root probe (ci_root_probe)
//!   root_check        cold CI at the final orbitals; re-optimise if lower roots appear
//!   rdm               weighted 1- and 2-RDM from CI vectors, one intermediate at a time
//!   generalised_fock  inactive/active Fock, generalised Fock, orbital gradient
//!   transform         rebuilding the active-space Hamiltonian at new orbitals
//!   orbital_step      the solver interface; one file per solver beside it
//!   orbital_lbfgs / orbital_bfgs / orbital_diis   the three orbital solvers
//!   packed_contraction batched Coulomb builds over the packed AO integrals
//!   options / result  settings, per-stage timings, the result record
//!   driver            the macro-iteration
//!

pub mod canonicalise;
pub mod casci_reference;
pub mod ci;
pub mod ci_csf;
pub mod ci_guess;
pub mod ci_pspace_precondition;
pub mod ci_root_probe;
pub mod ci_solve;
mod ci_sigma_parallel;
pub mod csf_basis;
pub(crate) mod determinant_block_gather;
pub mod driver;
pub mod degenerate_convention;
pub mod driver_trust_region;
pub mod generalised_fock;
pub mod initial_guess;
pub mod integral_source;
mod integral_source_factors;
pub mod options;
pub mod open_shell;
pub mod orbital_augmented_hessian;
pub mod orbital_bfgs;
pub mod orbital_diis;
pub mod orbital_hessian_product;
pub mod orbital_integrals;
pub mod orbital_lbfgs;
pub mod orbital_step;
pub mod orbital_steihaug_cg;
pub mod orbital_subspace;
pub mod orbital_super_ci;
pub mod orbital_super_ci_qn;
pub mod orbital_trust_newton;
mod packed_contraction;
pub mod rdm;
pub mod relaxed_hessian_product;
pub mod rdm_blocked;
pub mod rdm_gemm;
pub mod root_check;
pub mod root_tracking;
pub mod result;
pub mod rotation_space;
pub mod second_order_step;
pub mod spin_blocks;
pub mod spin_penalty;
pub mod stability;
pub(crate) mod strings;
pub mod transform;
pub mod transition_properties;

#[cfg(test)]
mod ci_sigma_tests;
#[cfg(test)]
mod csf_tests;
#[cfg(test)]
mod ci_start_tests;
#[cfg(test)]
mod initial_guess_tests;
#[cfg(test)]
mod integral_source_tests;
#[cfg(test)]
mod orbital_hessian_product_tests;
#[cfg(test)]
mod relaxed_hessian_tests;
#[cfg(test)]
mod orbital_strategy_tests;
#[cfg(test)]
mod packed_contraction_tests;
#[cfg(test)]
mod reference_tests;
#[cfg(test)]
mod open_shell_tests;
#[cfg(test)]
mod spin_penalty_tests;
#[cfg(test)]
mod stability_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod transition_properties_tests;

pub use driver::restricted_casscf;
pub use options::{CasscfOptions, CasscfTimings, CiBackend, CiBasis, CiMethod, HessianProductScheme, OrbitalSolver};
pub use orbital_step::OrbitalStep;
pub use result::CasscfResult;
pub use generalised_fock::{orbital_gradient, OrbitalGradient, OrbitalGradientInput};
pub use rdm::{reduced_density_matrices, ActiveSpaceRdms, WeightedState};
pub use spin_blocks::SpinBlock;
pub use spin_penalty::SpinPenalty;
pub use stability::{StabilityAction, StabilityOutcome, StabilityReport, StabilityStop};
pub use transition_properties::{absorption_spectrum, Transition};
