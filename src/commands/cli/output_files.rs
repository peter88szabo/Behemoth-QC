//! Files a run writes next to its input, named `<input stem>.<suffix>`.
//!
//! # Why
//!
//! A spectrum is read in the orbitals it was solved in: the symmetry of a
//! root follows from the irreducible representations of its dominant orbital
//! pair, and the character of a state (valence or Rydberg) from the extent of
//! its virtual orbital. Behemoth's output names the pair ("H-1 -> L+2") but
//! does not include orbital coefficients. Each BSE run can save them in the Molden
//! format external symmetry and visualization tools read.
//!
//! The orbitals written are the ones the spectrum is solved in:
//! - BSE on G0W0 or evGW keeps the reference orbitals, including the
//! - BSE on qsGW: the qsGW orbitals;

use std::path::{Path, PathBuf};

use anyhow::Result;
use behemoth::molecule::Molecule;
use behemoth::correlation::gw::{QsGwResult, UnrestrictedQsGwResult};
use behemoth::hamiltonian::hartree_fock::RhfBasisRepresentation;
use behemoth::reference::orbital_sets::{closed_shell_orbital_reference, open_shell_orbital_reference, ClosedShellOrbitalSet, OpenShellOrbitalSet};
use behemoth::reference::{OrbitalReference, ReferenceMethod};
use ndarray::Array2;
use behemoth::writers::molden::write_canonical_molden_to;

use super::Cli;

/// Suffix of the Molden file of the orbitals a BSE spectrum is solved in.
pub(crate) const BSE_ORBITALS_SUFFIX: &str = "bse_orbitals.molden";

/// `<input stem>.<suffix>` in the working directory (the xyz stem without an
/// input file, `behemoth` without either).
pub(crate) fn orbital_file_path(cli: &Cli, suffix: &str) -> PathBuf {
    let stem = cli
        .input_source
        .as_ref()
        .and_then(|path| path.file_stem())
        .or_else(|| cli.xyz_path.file_stem())
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .unwrap_or("behemoth");
    PathBuf::from(format!("{stem}.{suffix}"))
}

/// Writes the canonical orbitals of `reference` to `path` and says so. A
/// failure (e.g. an xTB reference, which has no Gaussian basis) is a printed
/// note: the spectrum it accompanies stands without it.
pub(crate) fn write_orbitals_molden(molecule: &Molecule, reference: Result<OrbitalReference<'_>>, path: &Path, what: &str) {
    match reference.and_then(|reference| write_canonical_molden_to(molecule, &reference, path)) {
        Ok(path) => println!("  {what} orbitals (Molden): {}", path.display()),
        Err(error) => println!("  note: {what} orbitals not written to {}: {error:#}", path.display()),
    }
}

/// Writes `<input>.bse_orbitals.molden`, the orbitals a BSE spectrum is
/// solved in, and says so (a failure is a printed note).
pub(crate) fn write_bse_orbitals(cli: &Cli, molecule: &Molecule, orbitals: Result<OrbitalReference<'_>>) {
    write_orbitals_molden(molecule, orbitals, &orbital_file_path(cli, BSE_ORBITALS_SUFFIX), "BSE");
}

/// The AO data of the SCF a qsGW run started from, which its orbitals share.
pub(crate) struct ScfFrame<'a> {
    pub method: ReferenceMethod,
    pub overlap: &'a Array2<f64>,
    pub basis_representation: RhfBasisRepresentation,
    pub total_energy: f64,
}

/// The closed-shell qsGW orbitals (coefficients and quasiparticle energies)
/// as an orbital reference.
pub(crate) fn closed_shell_qsgw_orbitals<'a>(molecule: &Molecule, qsgw: &'a QsGwResult, occupied: usize, frame: &ScfFrame<'a>) -> Result<OrbitalReference<'a>> {
    closed_shell_orbital_reference(
        molecule,
        &ClosedShellOrbitalSet {
            method: frame.method,
            coefficients: &qsgw.coefficients,
            orbital_energies: &qsgw.orbital_energies,
            occupied,
            overlap: frame.overlap,
            basis_representation: frame.basis_representation,
            total_energy: frame.total_energy,
            converged: qsgw.converged,
        },
    )
}

/// The unrestricted qsGW orbitals as an orbital reference.
pub(crate) fn open_shell_qsgw_orbitals<'a>(molecule: &Molecule, qsgw: &'a UnrestrictedQsGwResult, occupied: [usize; 2], frame: &ScfFrame<'a>) -> Result<OrbitalReference<'a>> {
    open_shell_orbital_reference(
        molecule,
        &OpenShellOrbitalSet {
            method: frame.method,
            coefficients: [&qsgw.coefficients[0], &qsgw.coefficients[1]],
            orbital_energies: [&qsgw.orbital_energies[0], &qsgw.orbital_energies[1]],
            occupied,
            overlap: frame.overlap,
            basis_representation: frame.basis_representation,
            total_energy: frame.total_energy,
            converged: qsgw.converged,
        },
    )
}
