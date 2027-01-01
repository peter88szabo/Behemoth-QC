//! Atomic identity and explicit-electron ionic charges for orbital references.
use super::MolecularMetadata;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::properties::dispersion::ao_to_atom_mapping;

impl MolecularMetadata {
    /// Keep true atomic numbers for element identification and provide effective
    /// ionic charges separately for populations/dipoles with ECP densities.
    /// `atom_core_z` is the positive ionic charge, not the number of removed
    /// core electrons, matching the existing valence-reference convention.
    pub fn from_ao_molecule(
        molecule: &Molecule,
        basis_representation: RhfBasisRepresentation,
    ) -> Self {
        Self {
            atom_labels: molecule.atom.iter().map(|a| a.element.clone()).collect(),
            atom_z: molecule.atom.iter().map(|a| a.nproton as f64).collect(),
            atom_core_z: molecule.has_ecp().then(|| {
                molecule
                    .atom
                    .iter()
                    .map(|a| a.effective_nuclear_charge() as f64)
                    .collect()
            }),
            atom_coords_bohr: molecule.atom.iter().map(|a| a.coord).collect(),
            ao_to_atom: ao_to_atom_mapping(molecule, basis_representation),
        }
    }
}
