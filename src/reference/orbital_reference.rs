//! Borrowed orbital data and spin conventions shared by solver adapters,
//! population analysis and orbital writers. Validation lives in `validation`.

use std::borrow::Cow;

use anyhow::{bail, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReferenceMethod {
    Xtb,
    Rhf,
    Rohf,
    Uhf,
    Rks,
    Uks,
    /// Eigenvectors of a local potential fitted to a relaxed MP2 density.
    /// The occupations are integral. These are distinct from natural orbitals.
    Mp2Density,
    /// CASSCF orbitals on a closed-shell reference: fractional occupations
    /// in the active space.
    Casscf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpinTreatment {
    RestrictedClosedShell,
    RestrictedOpenShell,
    Unrestricted,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MolecularMetadata {
    pub atom_labels: Vec<String>,
    pub atom_z: Vec<f64>,
    pub atom_core_z: Option<Vec<f64>>,
    pub atom_coords_bohr: Vec<[f64; 3]>,
    pub ao_to_atom: Vec<usize>,
}

#[derive(Debug)]
pub struct SpinOrbitalBlock<'a> {
    pub coefficients: &'a Array2<f64>,
    /// One is the maximum occupation of each spin orbital.
    pub occupations: Cow<'a, [f64]>,
    pub orbital_energies: Option<&'a [f64]>,
    pub density: Cow<'a, Array2<f64>>,
    pub fock: Option<&'a Array2<f64>>,
}

impl SpinOrbitalBlock<'_> {
    pub fn electron_count_from_occupations(&self) -> f64 {
        self.occupations.iter().sum()
    }

    pub fn occupied_orbitals(&self, threshold: f64) -> usize {
        self.occupations
            .iter()
            .filter(|&&occupation| occupation > threshold)
            .count()
    }
}

/// Borrowed, normalized view over a supported orbital reference.
#[derive(Debug)]
pub struct OrbitalReference<'a> {
    pub method: ReferenceMethod,
    pub spin_treatment: SpinTreatment,
    pub converged: bool,
    pub total_energy: f64,
    pub electronic_energy: Option<f64>,
    pub nuclear_repulsion_energy: Option<f64>,
    pub basis_representation: Option<RhfBasisRepresentation>,
    pub overlap: &'a Array2<f64>,
    pub core_hamiltonian: Option<&'a Array2<f64>>,
    pub alpha: SpinOrbitalBlock<'a>,
    pub beta: SpinOrbitalBlock<'a>,
    pub metadata: MolecularMetadata,
}

impl OrbitalReference<'_> {
    /// Return one common spatial spectrum in Eh only when both spin blocks
    /// actually share it. For UHF and UKS inspect each block separately.
    pub fn canonical_orbital_energies(&self) -> Option<&[f64]> {
        if self.spin_treatment != SpinTreatment::Unrestricted
            && self.alpha.orbital_energies == self.beta.orbital_energies
        {
            self.alpha.orbital_energies
        } else {
            None
        }
    }

    pub fn spin_blocks_are_equivalent(&self) -> bool {
        self.alpha.coefficients == self.beta.coefficients
            && self.alpha.occupations == self.beta.occupations
    }
}

/// Build a single-spin AO density P = C diag(f) Cᵀ. Each retained occupation
/// is in electrons, between zero and one on the normalized spin convention.
pub(crate) fn density_from_spin_orbitals(
    coefficients: &Array2<f64>,
    occupations: &[f64],
) -> Result<Array2<f64>> {
    if occupations.len() != coefficients.ncols() {
        bail!("occupation count does not match the orbital coefficient count");
    }
    let mut density = Array2::zeros((coefficients.nrows(), coefficients.nrows()));
    for orbital in 0..coefficients.ncols() {
        let occupation = occupations[orbital];
        if occupation == 0.0 {
            continue;
        }
        for mu in 0..coefficients.nrows() {
            for nu in 0..coefficients.nrows() {
                density[(mu, nu)] +=
                    occupation * coefficients[(mu, orbital)] * coefficients[(nu, orbital)];
            }
        }
    }
    Ok(density)
}

/// Electron count of one spin in a nonorthogonal AO basis, Tr(P S).
pub(super) fn density_electron_count(density: &Array2<f64>, overlap: &Array2<f64>) -> f64 {
    let mut trace = 0.0;
    for mu in 0..density.nrows() {
        for nu in 0..density.ncols() {
            trace += density[(mu, nu)] * overlap[(nu, mu)];
        }
    }
    trace
}

/// AO ownership mapping in the representation returned by an AO solver.
pub fn ao_to_atom_mapping(
    molecule: &Molecule,
    basis_representation: RhfBasisRepresentation,
) -> Vec<usize> {
    match basis_representation {
        RhfBasisRepresentation::Cartesian => molecule
            .ao_data_flat
            .iter()
            .map(|ao| ao.atomindex)
            .collect(),
        RhfBasisRepresentation::Spherical => {
            let mut mapping = Vec::with_capacity(molecule.ao_data_flat.len());
            let mut cartesian_index = 0;
            while cartesian_index < molecule.ao_data_flat.len() {
                let ao = &molecule.ao_data_flat[cartesian_index];
                let angular_momentum = ao.lquant.iter().sum::<isize>() as usize;
                let cartesian_count = (angular_momentum + 1) * (angular_momentum + 2) / 2;
                let spherical_count = 2 * angular_momentum + 1;
                mapping.extend(std::iter::repeat(ao.atomindex).take(spherical_count));
                cartesian_index += cartesian_count;
            }
            mapping
        }
    }
}
