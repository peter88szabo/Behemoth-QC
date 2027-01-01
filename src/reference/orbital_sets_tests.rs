//! Tests of `orbital_sets`: an orbital set built from bare coefficients must
//! be indistinguishable, for a writer, from the SCF adapter of the same orbitals.

use super::orbital_sets::{
    closed_shell_orbital_reference, open_shell_orbital_reference, ClosedShellOrbitalSet,
    OpenShellOrbitalSet,
};
use super::{OrbitalReference, OrbitalReferenceAdapter, ReferenceMethod};
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, unrestricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;
use crate::writers::molden::write_canonical_molden_to;

fn quiet() -> RhfOptions {
    RhfOptions { verbosity: 0, ..RhfOptions::default() }
}

/// The canonical Molden text a reference produces.
fn molden_text(molecule: &Molecule, reference: &OrbitalReference<'_>, tag: &str) -> String {
    let path = std::env::temp_dir().join(format!("behemoth_orbital_sets_{tag}_{}.molden", std::process::id()));
    write_canonical_molden_to(molecule, reference, &path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    text
}

#[test]
fn closed_shell_set_writes_the_same_molden_as_the_rhf_adapter() {
    let mut molecule = Molecule::new("3
water
O 0.0 0.0 0.1173
H 0.0 0.7572 -0.4692
H 0.0 -0.7572 -0.4692
").basis("sto-3g");
    let result = restricted_hartree_fock(&mut molecule, &quiet()).unwrap();
    let adapter = result.to_orbital_reference(&molecule).unwrap();
    let set = closed_shell_orbital_reference(
        &molecule,
        &ClosedShellOrbitalSet {
            method: ReferenceMethod::Rhf,
            coefficients: &result.molecular_orbitals,
            orbital_energies: &result.orbital_energies,
            occupied: result.occupied_orbitals,
            overlap: &result.overlap,
            basis_representation: result.basis_representation,
            total_energy: result.total_energy,
            converged: result.converged,
        },
    )
    .unwrap();

    // The density is rebuilt from the occupied orbitals: the SCF one.
    let difference = (&*set.alpha.density - &*adapter.alpha.density).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(difference < 1.0e-10, "rebuilt alpha density differs by {difference:e}");
    assert_eq!(molden_text(&molecule, &adapter, "rhf_adapter"), molden_text(&molecule, &set, "rhf_set"));
}

#[test]
fn closed_shell_set_writes_the_coefficients_it_is_given() {
    // Not an SCF result: the two lowest virtuals swapped (as a reordered
    // orbital set from another calculation would be). The file follows the set.
    let mut molecule = Molecule::new("3
water
O 0.0 0.0 0.1173
H 0.0 0.7572 -0.4692
H 0.0 -0.7572 -0.4692
").basis("sto-3g");
    let result = restricted_hartree_fock(&mut molecule, &quiet()).unwrap();
    let occupied = result.occupied_orbitals;
    let mut coefficients = result.molecular_orbitals.clone();
    let mut energies = result.orbital_energies.clone();
    let (lumo, next) = (occupied, occupied + 1);
    let lumo_column = coefficients.column(lumo).to_owned();
    let next_column = coefficients.column(next).to_owned();
    coefficients.column_mut(lumo).assign(&next_column);
    coefficients.column_mut(next).assign(&lumo_column);
    energies.swap(lumo, next);
    let set = closed_shell_orbital_reference(
        &molecule,
        &ClosedShellOrbitalSet {
            method: ReferenceMethod::Rks,
            coefficients: &coefficients,
            orbital_energies: &energies,
            occupied,
            overlap: &result.overlap,
            basis_representation: result.basis_representation,
            total_energy: result.total_energy,
            converged: true,
        },
    )
    .unwrap();
    let text = molden_text(&molecule, &set, "swapped");
    let written: Vec<f64> = text
        .lines()
        .filter_map(|line| line.trim().strip_prefix("Ene="))
        .map(|value| value.trim().parse().unwrap())
        .collect();
    assert_eq!(written.len(), energies.len());
    for (written, given) in written.iter().zip(&energies) {
        assert!((written - given).abs() < 1.0e-8, "Ene {written} != {given}");
    }
    assert!(written[lumo] > written[next], "the swapped order is written as given");
}

#[test]
fn open_shell_set_writes_the_same_molden_as_the_uhf_adapter() {
    let mut molecule = Molecule::new("2
OH
O 0.0 0.0 0.0
H 0.0 0.0 0.97
").multi(2).basis("sto-3g");
    let result = unrestricted_hartree_fock(&mut molecule, &quiet()).unwrap();
    let adapter = result.to_orbital_reference(&molecule).unwrap();
    let set = open_shell_orbital_reference(
        &molecule,
        &OpenShellOrbitalSet {
            method: ReferenceMethod::Uhf,
            coefficients: [&result.alpha_molecular_orbitals, &result.beta_molecular_orbitals],
            orbital_energies: [&result.alpha_orbital_energies, &result.beta_orbital_energies],
            occupied: [result.alpha_electrons, result.beta_electrons],
            overlap: &result.overlap,
            basis_representation: result.basis_representation,
            total_energy: result.total_energy,
            converged: result.converged,
        },
    )
    .unwrap();
    assert_eq!(molden_text(&molecule, &adapter, "uhf_adapter"), molden_text(&molecule, &set, "uhf_set"));
}
