//! Normalized, method-independent views of converged orbital references.
//!
//! Solver results remain the authoritative owners of numerical data. These
//! types borrow them and normalize spin conventions, occupations, energies,
//! and molecular metadata for post-SCF and property consumers.

mod adapters;
mod molecular_metadata;
mod natural_orbitals;
#[cfg(test)]
mod natural_orbitals_tests;
pub mod orbital_file;
#[cfg(test)]
mod orbital_file_tests;
mod orbital_reference;
pub mod orbital_sets;
#[cfg(test)]
mod orbital_sets_tests;
#[cfg(test)]
mod tests;
mod validation;
#[cfg(test)]
mod validation_tests;

pub use adapters::OrbitalReferenceAdapter;
pub(crate) use natural_orbitals::{
    check_symmetric, diagonalize_natural_density, symmetric_overlap_powers,
};
pub use natural_orbitals::{
    natural_orbitals_from_density, natural_orbitals_from_spin_summed_density, NaturalOrbitalResult,
};
pub(crate) use orbital_reference::density_from_spin_orbitals;
pub use orbital_reference::{
    ao_to_atom_mapping, MolecularMetadata, OrbitalReference, ReferenceMethod, SpinOrbitalBlock,
    SpinTreatment,
};
