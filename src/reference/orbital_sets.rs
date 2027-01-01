//! Orbital sets that are not an SCF result, as [`OrbitalReference`] views.
//!
//! # Why
//!
//! Writers and property consumers take an [`OrbitalReference`], which the SCF
//! adapters (`super::adapters`) build from solver results. Some calculations
//! end on other orbitals:
//! - qsGW relaxes them;
//! - a local potential fit to the MP2 density replaces them
//!   from an inverted density.
//!
//! Their Bethe-Salpeter and excitation spectra are read in those orbitals.
//! For example, the symmetry of a root follows from the irreducible
//! representations of its dominant orbital pair, read from a Molden file of
//! the same orbitals. So the same view is needed for them.
//!
//! # What is claimed
//!
//! Only the orbitals, their energies and the occupation counts. The spin
//! densities are rebuilt from the occupied orbitals. Nothing solver-specific
//! (Fock matrix, core Hamiltonian, electronic energy) is attached, since such
//! a set need not be the eigenvector set of any one operator that the caller
//! still holds.

use std::borrow::Cow;

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

use super::adapters::spin_occupations;
use super::{
    density_from_spin_orbitals, MolecularMetadata, OrbitalReference, ReferenceMethod,
    SpinOrbitalBlock, SpinTreatment,
};

/// A closed-shell orbital set: doubly occupied orbitals `0..occupied`.
pub struct ClosedShellOrbitalSet<'a> {
    /// The method whose orbitals these are (e.g. `Mp2Density` for the fitted MP2 potential).
    pub method: ReferenceMethod,
    /// AO-by-MO coefficients.
    pub coefficients: &'a Array2<f64>,
    /// One energy per orbital, in the column order of `coefficients`.
    pub orbital_energies: &'a [f64],
    /// Number of doubly occupied orbitals (the first `occupied` columns).
    pub occupied: usize,
    pub overlap: &'a Array2<f64>,
    pub basis_representation: RhfBasisRepresentation,
    /// Total energy of the calculation that produced the set (metadata only).
    pub total_energy: f64,
    pub converged: bool,
}

/// An unrestricted orbital set: alpha and beta, each occupied `0..occupied[s]`.
pub struct OpenShellOrbitalSet<'a> {
    pub method: ReferenceMethod,
    /// `[alpha, beta]` AO-by-MO coefficients.
    pub coefficients: [&'a Array2<f64>; 2],
    /// `[alpha, beta]` orbital energies.
    pub orbital_energies: [&'a [f64]; 2],
    /// `[alpha, beta]` occupied counts.
    pub occupied: [usize; 2],
    pub overlap: &'a Array2<f64>,
    pub basis_representation: RhfBasisRepresentation,
    pub total_energy: f64,
    pub converged: bool,
}

/// One spin block with occupations `0..occupied` and the density they build.
fn spin_block<'a>(coefficients: &'a Array2<f64>, orbital_energies: &'a [f64], occupied: usize) -> Result<SpinOrbitalBlock<'a>> {
    ensure!(
        orbital_energies.len() == coefficients.ncols(),
        "orbital set has {} energies for {} orbitals",
        orbital_energies.len(),
        coefficients.ncols()
    );
    ensure!(occupied <= coefficients.ncols(), "orbital set has {occupied} occupied of {} orbitals", coefficients.ncols());
    let occupations = spin_occupations(coefficients.ncols(), occupied);
    let density = density_from_spin_orbitals(coefficients, &occupations)?;
    Ok(SpinOrbitalBlock {
        coefficients,
        occupations: Cow::Owned(occupations),
        orbital_energies: Some(orbital_energies),
        density: Cow::Owned(density),
        fock: None,
    })
}

/// The [`OrbitalReference`] view of a closed-shell orbital set.
///
/// Alpha and beta share the orbitals; each spin density is
/// `C_occ C_occ^T`. Validated as the SCF adapters are (electron counts to 1e-5).
pub fn closed_shell_orbital_reference<'a>(
    molecule: &Molecule,
    set: &ClosedShellOrbitalSet<'a>,
) -> Result<OrbitalReference<'a>> {
    let alpha = spin_block(set.coefficients, set.orbital_energies, set.occupied)?;
    let beta = spin_block(set.coefficients, set.orbital_energies, set.occupied)?;
    let reference = OrbitalReference {
        method: set.method,
        spin_treatment: SpinTreatment::RestrictedClosedShell,
        converged: set.converged,
        total_energy: set.total_energy,
        electronic_energy: None,
        nuclear_repulsion_energy: None,
        basis_representation: Some(set.basis_representation),
        overlap: set.overlap,
        core_hamiltonian: None,
        alpha,
        beta,
        metadata: MolecularMetadata::from_ao_molecule(molecule, set.basis_representation),
    };
    reference.validate(1.0e-5)?;
    Ok(reference)
}

/// The [`OrbitalReference`] view of an unrestricted orbital set.
pub fn open_shell_orbital_reference<'a>(
    molecule: &Molecule,
    set: &OpenShellOrbitalSet<'a>,
) -> Result<OrbitalReference<'a>> {
    let alpha = spin_block(set.coefficients[0], set.orbital_energies[0], set.occupied[0])?;
    let beta = spin_block(set.coefficients[1], set.orbital_energies[1], set.occupied[1])?;
    let reference = OrbitalReference {
        method: set.method,
        spin_treatment: SpinTreatment::Unrestricted,
        converged: set.converged,
        total_energy: set.total_energy,
        electronic_energy: None,
        nuclear_repulsion_energy: None,
        basis_representation: Some(set.basis_representation),
        overlap: set.overlap,
        core_hamiltonian: None,
        alpha,
        beta,
        metadata: MolecularMetadata::from_ao_molecule(molecule, set.basis_representation),
    };
    reference.validate(1.0e-5)?;
    Ok(reference)
}
