//! Native generation of numerical atom-centered orbitals.
//!
//! Everything here produces basis data rather than consuming it, and none of
//! it depends on any external code or data: the radial equation is solved
//! directly, so a Behemoth NAO library can have fully independent provenance.

pub mod atomic_scf;
pub mod auxiliary_enrichment;
pub mod basis_fit;
pub mod confinement;
pub mod minimal_basis;
pub mod radial_schrodinger;
pub mod species_recipe;
pub mod tier_basis;

pub use atomic_scf::{
    aufbau_configuration, solve_atom, AtomicScfOptions, AtomicSolution, ShellOccupation,
};
pub use basis_fit::{
    default_training_set, ConfinementParameters, ObjectiveWeights, TrainingSystem, TrainingTarget,
};
pub use confinement::Confinement;
pub use minimal_basis::{
    default_auxiliary_extras, generating_species_basis, minimal_species_basis, GeneratedBasis,
    GenerationOptions,
};
pub use radial_schrodinger::{logarithmic_mesh, solve_bound_state, BoundState, SolverOptions};
