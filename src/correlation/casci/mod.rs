//! Ab initio complete-active-space configuration interaction.
//!
//! The complete active space of Roos, Taylor and Siegbahn,
//! <https://doi.org/10.1016/0301-0104(80)80045-0>, is diagonalized for
//! fixed orbitals. For determinant-based CI see Knowles and Handy,
//! <https://doi.org/10.1016/0009-2614(84)85513-X>.
//!
//! This module constructs exact or explicitly density-fitted active-space
//! Hamiltonians from RHF and common-orbital ROHF references. It is deliberately
//! separate from [`crate::correlation::xtb_correlation_methods::casci`]: the
//! latter retains the xTB-specific active-interaction builders, while this
//! module supplies conventional ab initio Gaussian-integral providers.
//!
//! The determinant algebra and Davidson solver are Hamiltonian-independent,
//! so the established xTB-CASCI engine is reused rather than forked. This
//! also keeps iteration diagnostics and result conventions identical.

pub(crate) mod common;
mod output;
mod rhf;
mod ri;
mod rks;
mod rohf;
mod types;
mod uks;
mod uks_ri;

pub use output::print_casci_result;
pub use rhf::{
    build_rhf_active_space_hamiltonian, restricted_hartree_fock_casci,
    restricted_hartree_fock_casci_from_result,
};
pub use ri::{
    build_rhf_ri_active_space_hamiltonian, build_rks_ri_active_space_hamiltonian,
    build_rohf_ri_active_space_hamiltonian, restricted_hartree_fock_ri_casci,
    restricted_kohn_sham_ri_casci, restricted_open_shell_hartree_fock_ri_casci,
    RiCasciActiveSpaceHamiltonian, RiCasciAuxiliaryRole, RiCasciOptions, RiCasciResult,
    RiCasciTimings, RksRiCasciResult,
};
pub use rks::{build_rks_active_space_hamiltonian, restricted_kohn_sham_casci, RksCasciResult};
pub use rohf::{build_rohf_active_space_hamiltonian, restricted_open_shell_hartree_fock_casci};
pub use types::{
    AbInitioActiveSpaceHamiltonian, AbInitioCasciActiveSpace, AbInitioCasciOptions,
    AbInitioCasciResult, AbInitioCasciTimings, RhfActiveSpaceHamiltonian,
    RksActiveSpaceHamiltonian, RohfActiveSpaceHamiltonian,
};
pub use uks::{
    build_uks_active_space_hamiltonian, unrestricted_kohn_sham_casci, UksActiveSpaceHamiltonian,
    UksCasciResult,
};
pub use uks_ri::{
    build_uks_ri_active_space_hamiltonian, unrestricted_kohn_sham_ri_casci,
    UksRiCasciActiveSpaceHamiltonian, UksRiCasciResult,
};

// These are generic determinant-engine controls and results. Reexporting them
// here gives ab initio callers a self-contained public API while the xTB
// implementation remains available at its explicit xTB path.
pub use crate::correlation::xtb_correlation_methods::casci::{
    one_rdm, oscillator_strength, oscillator_strengths_from_ground, transition_one_rdm, two_rdm,
    ActiveSpaceIntegrals, CasciHamiltonian, CasciOptions, CasciResult, CasciState, Determinant,
    DipoleIntegrals, LeadingDeterminant, SolverMode, SpinLabel, SpinPenaltyMode,
    SpinPenaltyOptions, SpinResolvedActiveSpaceIntegrals, SpinResolvedCasciHamiltonian,
};

#[cfg(test)]
mod tests;
