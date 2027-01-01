use std::borrow::Cow;

use anyhow::{Context, Result};
use ndarray::Array2;

use crate::correlation::dft::{RksResult, UksResult};
use crate::hamiltonian::hartree_fock::{RhfResult, RohfResult, UhfResult};
use crate::hamiltonian::xtb_hamiltonian::XtbEnergy;
use crate::molecule::Molecule;

use super::{
    density_from_spin_orbitals, MolecularMetadata, OrbitalReference, ReferenceMethod,
    SpinOrbitalBlock, SpinTreatment,
};

/// Adapts solver-owned results to the normalized orbital-reference view.
pub trait OrbitalReferenceAdapter<'a> {
    fn to_orbital_reference(&'a self, molecule: &Molecule) -> Result<OrbitalReference<'a>>;
}

impl<'a> OrbitalReferenceAdapter<'a> for RhfResult {
    fn to_orbital_reference(&'a self, molecule: &Molecule) -> Result<OrbitalReference<'a>> {
        let occupations = spin_occupations(self.molecular_orbitals.ncols(), self.occupied_orbitals);
        let alpha_density = &self.density * 0.5;
        let beta_density = alpha_density.clone();
        validated(OrbitalReference {
            method: ReferenceMethod::Rhf,
            spin_treatment: SpinTreatment::RestrictedClosedShell,
            converged: self.converged,
            total_energy: self.total_energy,
            electronic_energy: Some(self.electronic_energy),
            nuclear_repulsion_energy: Some(self.nuclear_repulsion_energy),
            basis_representation: Some(self.basis_representation),
            overlap: &self.overlap,
            core_hamiltonian: Some(&self.core_hamiltonian),
            alpha: SpinOrbitalBlock {
                coefficients: &self.molecular_orbitals,
                occupations: Cow::Owned(occupations.clone()),
                orbital_energies: Some(&self.orbital_energies),
                density: Cow::Owned(alpha_density),
                fock: Some(&self.fock),
            },
            beta: SpinOrbitalBlock {
                coefficients: &self.molecular_orbitals,
                occupations: Cow::Owned(occupations),
                orbital_energies: Some(&self.orbital_energies),
                density: Cow::Owned(beta_density),
                fock: Some(&self.fock),
            },
            metadata: MolecularMetadata::from_ao_molecule(molecule, self.basis_representation),
        })
    }
}

impl<'a> OrbitalReferenceAdapter<'a> for UhfResult {
    fn to_orbital_reference(&'a self, molecule: &Molecule) -> Result<OrbitalReference<'a>> {
        validated(OrbitalReference {
            method: ReferenceMethod::Uhf,
            spin_treatment: SpinTreatment::Unrestricted,
            converged: self.converged,
            total_energy: self.total_energy,
            electronic_energy: Some(self.electronic_energy),
            nuclear_repulsion_energy: Some(self.nuclear_repulsion_energy),
            basis_representation: Some(self.basis_representation),
            overlap: &self.overlap,
            core_hamiltonian: Some(&self.core_hamiltonian),
            alpha: open_shell_block(
                &self.alpha_molecular_orbitals,
                self.alpha_electrons,
                Some(&self.alpha_orbital_energies),
                &self.alpha_density,
                Some(&self.alpha_fock),
            ),
            beta: open_shell_block(
                &self.beta_molecular_orbitals,
                self.beta_electrons,
                Some(&self.beta_orbital_energies),
                &self.beta_density,
                Some(&self.beta_fock),
            ),
            metadata: MolecularMetadata::from_ao_molecule(molecule, self.basis_representation),
        })
    }
}

impl<'a> OrbitalReferenceAdapter<'a> for RohfResult {
    fn to_orbital_reference(&'a self, molecule: &Molecule) -> Result<OrbitalReference<'a>> {
        validated(OrbitalReference {
            method: ReferenceMethod::Rohf,
            spin_treatment: SpinTreatment::RestrictedOpenShell,
            converged: self.converged,
            total_energy: self.total_energy,
            electronic_energy: Some(self.electronic_energy),
            nuclear_repulsion_energy: Some(self.nuclear_repulsion_energy),
            basis_representation: Some(self.basis_representation),
            overlap: &self.overlap,
            core_hamiltonian: Some(&self.core_hamiltonian),
            alpha: open_shell_block(
                &self.molecular_orbitals,
                self.alpha_electrons,
                None,
                &self.alpha_density,
                Some(&self.alpha_fock),
            ),
            beta: open_shell_block(
                &self.molecular_orbitals,
                self.beta_electrons,
                None,
                &self.beta_density,
                Some(&self.beta_fock),
            ),
            metadata: MolecularMetadata::from_ao_molecule(molecule, self.basis_representation),
        })
    }
}

impl<'a> OrbitalReferenceAdapter<'a> for RksResult {
    fn to_orbital_reference(&'a self, molecule: &Molecule) -> Result<OrbitalReference<'a>> {
        let occupations = spin_occupations(self.molecular_orbitals.ncols(), self.occupied_orbitals);
        let alpha_density = &self.density * 0.5;
        let beta_density = alpha_density.clone();
        validated(OrbitalReference {
            method: ReferenceMethod::Rks,
            spin_treatment: SpinTreatment::RestrictedClosedShell,
            converged: self.converged,
            total_energy: self.total_energy,
            electronic_energy: Some(self.electronic_energy),
            nuclear_repulsion_energy: Some(self.nuclear_repulsion_energy),
            basis_representation: Some(self.basis_representation),
            overlap: &self.overlap,
            core_hamiltonian: Some(&self.core_hamiltonian),
            alpha: SpinOrbitalBlock {
                coefficients: &self.molecular_orbitals,
                occupations: Cow::Owned(occupations.clone()),
                orbital_energies: Some(&self.orbital_energies),
                density: Cow::Owned(alpha_density),
                fock: Some(&self.kohn_sham_matrix),
            },
            beta: SpinOrbitalBlock {
                coefficients: &self.molecular_orbitals,
                occupations: Cow::Owned(occupations),
                orbital_energies: Some(&self.orbital_energies),
                density: Cow::Owned(beta_density),
                fock: Some(&self.kohn_sham_matrix),
            },
            metadata: MolecularMetadata::from_ao_molecule(molecule, self.basis_representation),
        })
    }
}

impl<'a> OrbitalReferenceAdapter<'a> for UksResult {
    fn to_orbital_reference(&'a self, molecule: &Molecule) -> Result<OrbitalReference<'a>> {
        validated(OrbitalReference {
            method: ReferenceMethod::Uks,
            spin_treatment: SpinTreatment::Unrestricted,
            converged: self.converged,
            total_energy: self.total_energy,
            electronic_energy: Some(self.electronic_energy),
            nuclear_repulsion_energy: Some(self.nuclear_repulsion_energy),
            basis_representation: Some(self.basis_representation),
            overlap: &self.overlap,
            core_hamiltonian: Some(&self.core_hamiltonian),
            alpha: open_shell_block(
                &self.alpha_molecular_orbitals,
                self.alpha_electrons,
                Some(&self.alpha_orbital_energies),
                &self.alpha_density,
                Some(&self.alpha_kohn_sham_matrix),
            ),
            beta: open_shell_block(
                &self.beta_molecular_orbitals,
                self.beta_electrons,
                Some(&self.beta_orbital_energies),
                &self.beta_density,
                Some(&self.beta_kohn_sham_matrix),
            ),
            metadata: MolecularMetadata::from_ao_molecule(molecule, self.basis_representation),
        })
    }
}

impl<'a> OrbitalReferenceAdapter<'a> for XtbEnergy {
    fn to_orbital_reference(&'a self, molecule: &Molecule) -> Result<OrbitalReference<'a>> {
        let wavefunction = self
            .wavefunction
            .as_ref()
            .context("xTB orbital-reference adaptation requires a retained wavefunction")?;
        let alpha_density =
            density_from_spin_orbitals(&wavefunction.c_alpha, &wavefunction.occ_alpha)?;
        let beta_density =
            density_from_spin_orbitals(&wavefunction.c_beta, &wavefunction.occ_beta)?;
        let mut metadata = MolecularMetadata {
            atom_labels: wavefunction.atom_labels.clone(),
            atom_z: molecule
                .atom
                .iter()
                .map(|atom| atom.nproton as f64)
                .collect(),
            atom_core_z: None,
            atom_coords_bohr: wavefunction.atom_coords_bohr.clone(),
            ao_to_atom: wavefunction.ao_to_atom.clone(),
        };
        if let Some(population_input) = &self.scf_data {
            metadata.atom_z = population_input.atom_z.clone();
            metadata.atom_core_z = population_input.atom_core_z.clone();
        }
        let spin_treatment = if wavefunction.c_alpha == wavefunction.c_beta
            && wavefunction.occ_alpha == wavefunction.occ_beta
        {
            SpinTreatment::RestrictedClosedShell
        } else if wavefunction.c_alpha == wavefunction.c_beta {
            SpinTreatment::RestrictedOpenShell
        } else {
            SpinTreatment::Unrestricted
        };
        validated(OrbitalReference {
            method: ReferenceMethod::Xtb,
            spin_treatment,
            converged: self.scf_report.converged,
            total_energy: self.e_total,
            electronic_energy: Some(self.e_elec),
            nuclear_repulsion_energy: None,
            basis_representation: None,
            overlap: &wavefunction.overlap,
            core_hamiltonian: Some(&wavefunction.h0),
            alpha: SpinOrbitalBlock {
                coefficients: &wavefunction.c_alpha,
                occupations: Cow::Borrowed(&wavefunction.occ_alpha),
                orbital_energies: Some(&wavefunction.mo_energies_alpha),
                density: Cow::Owned(alpha_density),
                fock: Some(&wavefunction.fock_alpha),
            },
            beta: SpinOrbitalBlock {
                coefficients: &wavefunction.c_beta,
                occupations: Cow::Borrowed(&wavefunction.occ_beta),
                orbital_energies: Some(&wavefunction.mo_energies_beta),
                density: Cow::Owned(beta_density),
                fock: Some(&wavefunction.fock_beta),
            },
            metadata,
        })
    }
}

fn validated(reference: OrbitalReference<'_>) -> Result<OrbitalReference<'_>> {
    reference.validate(1.0e-5)?;
    Ok(reference)
}

/// One spin's occupations: 1 for the first `occupied` orbitals, 0 after.
pub(super) fn spin_occupations(number_of_orbitals: usize, occupied: usize) -> Vec<f64> {
    let mut occupations = vec![0.0; number_of_orbitals];
    occupations
        .iter_mut()
        .take(occupied)
        .for_each(|value| *value = 1.0);
    occupations
}

fn open_shell_block<'a>(
    coefficients: &'a Array2<f64>,
    occupied: usize,
    orbital_energies: Option<&'a [f64]>,
    density: &'a Array2<f64>,
    fock: Option<&'a Array2<f64>>,
) -> SpinOrbitalBlock<'a> {
    SpinOrbitalBlock {
        coefficients,
        occupations: Cow::Owned(spin_occupations(coefficients.ncols(), occupied)),
        orbital_energies,
        density: Cow::Borrowed(density),
        fock,
    }
}
