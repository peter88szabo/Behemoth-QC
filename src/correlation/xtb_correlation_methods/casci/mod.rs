//! Exact determinant CASCI for small active spaces and validation before DMRG.

pub mod active_space;
pub mod density;
pub mod determinant;
pub mod hamiltonian;
pub mod multipole;
pub mod solver;
pub mod sparse;
pub mod spin;
pub mod spin_resolved;
pub mod state;
pub mod types;

#[cfg(test)]
mod tests;

pub use active_space::{
    natural_orbitals_from_density, natural_orbitals_from_spin_summed_density, select_active_space,
    select_active_space_rpa_weighted, ActiveSpaceInput, ActiveSpaceMode, ActiveSpaceOptions,
    ActiveSpaceSelection, NaturalOrbitalResult, OrbitalScore, ShellType,
};
pub use density::{
    one_rdm, oscillator_strength, oscillator_strengths_from_ground, transition_one_rdm, two_rdm,
};
pub use determinant::{
    generate_bitstrings, generate_determinants, Annihilation, Creation, Determinant,
};
pub use hamiltonian::CasciHamiltonian;
pub use multipole::{
    build_improved_active_interaction, build_multipole_enhanced_interaction,
    ImprovedActiveInteraction, MultipoleCasciOptions,
};
pub use solver::{solve_casci, solve_casci_dense};
pub use sparse::{build_csr_hamiltonian, CsrMatrix};
pub use spin::{
    determinant_occupation_columns, determinant_occupation_string, leading_determinants,
    spin_squared_apply, spin_squared_apply_with_alpha_beta_overlap, spin_squared_expectation,
    spin_squared_expectation_with_alpha_beta_overlap, SpinPenaltyHamiltonian,
};
pub use spin_resolved::{
    solve_spin_resolved_casci, SpinResolvedActiveSpaceIntegrals, SpinResolvedCasciHamiltonian,
};
pub use state::{root_overlap_matrix, state_averaged_energy};
pub use types::{
    ActiveSpaceIntegrals, CasciOptions, CasciResult, CasciState, DipoleIntegrals,
    LeadingDeterminant, SolverMode, SpinLabel, SpinPenaltyMode, SpinPenaltyOptions,
};
