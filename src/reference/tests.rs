//! Adapter and population regressions for normalized reference views.

use super::orbital_reference::density_electron_count;
use super::*;
use crate::correlation::dft::RksOptions;
use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, restricted_open_shell_hartree_fock, unrestricted_hartree_fock,
    RhfOptions,
};
use crate::hamiltonian::xtb_hamiltonian::{gfn1_energy_closed_shell, XtbParams};
use crate::molecule::Molecule;
use crate::properties::PopulationAnalysisInput;
use ndarray::array;
use ndarray::Array2;

#[test]
fn spin_density_builder_obeys_the_occupation_trace() {
    let coefficients = Array2::eye(2);
    let occupations = [1.0, 0.25];
    let density = density_from_spin_orbitals(&coefficients, &occupations).unwrap();
    assert_eq!(density, array![[1.0, 0.0], [0.0, 0.25]]);
    assert!((density_electron_count(&density, &Array2::eye(2)) - 1.25).abs() < 1.0e-12);
}

#[test]
fn rhf_adapter_supplies_a_generic_population_input() {
    let mut molecule = Molecule::new(
        "2
H2 at 1.4 bohr
H 0.0 0.0 0.0
H 0.0 0.0 0.740848
",
    )
    .basis("sto-3g");
    let result = restricted_hartree_fock(&mut molecule, &RhfOptions::default()).unwrap();
    let reference = result.to_orbital_reference(&molecule).unwrap();
    let input = PopulationAnalysisInput::from_orbital_reference(&reference).unwrap();

    assert_eq!(reference.method, ReferenceMethod::Rhf);
    reference.validate_canonical(1e-5, 1e-5).unwrap();
    assert_eq!(reference.alpha.occupied_orbitals(1.0e-8), 1);
    assert_eq!(input.ao_to_atom, vec![0, 1]);
    assert!((&input.p_alpha + &input.p_beta - &result.density)
        .iter()
        .all(|value| value.abs() < 1.0e-12));
}

#[test]
fn open_shell_hf_adapters_preserve_spin_occupations() {
    let options = RhfOptions {
        verbosity: 0,
        ..RhfOptions::default()
    };
    let mut hydrogen = Molecule::new(
        "1
H
H 0.0 0.0 0.0
",
    )
    .multi(2)
    .basis("sto-3g");
    let uhf = unrestricted_hartree_fock(&mut hydrogen, &options).unwrap();
    let uhf_reference = uhf.to_orbital_reference(&hydrogen).unwrap();
    assert_eq!(uhf_reference.method, ReferenceMethod::Uhf);
    uhf_reference.validate_canonical(1e-5, 1e-5).unwrap();
    assert_eq!(uhf_reference.alpha.electron_count_from_occupations(), 1.0);
    assert_eq!(uhf_reference.beta.electron_count_from_occupations(), 0.0);

    let mut hydroxyl = Molecule::new(
        "2
OH
O 0.0 0.0 0.0
H 0.0 0.0 0.9697
",
    )
    .multi(2)
    .basis("sto-3g");
    let rohf = restricted_open_shell_hartree_fock(&mut hydroxyl, &options).unwrap();
    let rohf_reference = rohf.to_orbital_reference(&hydroxyl).unwrap();
    assert_eq!(rohf_reference.method, ReferenceMethod::Rohf);
    assert_eq!(
        rohf_reference.alpha.coefficients,
        rohf_reference.beta.coefficients
    );
    assert_eq!(rohf_reference.alpha.electron_count_from_occupations(), 5.0);
    assert_eq!(rohf_reference.beta.electron_count_from_occupations(), 4.0);
}

#[test]
fn rks_and_uks_adapters_share_the_same_property_contract() {
    const WATER: &str = "3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.587
H 0.0 -0.757 0.587
";
    let options = RksOptions {
        verbosity: 0,
        ..RksOptions::default()
    };
    let mut restricted_molecule = Molecule::new(WATER).basis("sto-3g");
    let rks = restricted_molecule
        .density_functional_closed_shell(&options)
        .unwrap();
    let rks_reference = rks.to_orbital_reference(&restricted_molecule).unwrap();
    assert_eq!(rks_reference.method, ReferenceMethod::Rks);
    rks_reference.validate_canonical(1e-5, 1e-5).unwrap();
    PopulationAnalysisInput::from_orbital_reference(&rks_reference).unwrap();

    let mut unrestricted_molecule = Molecule::new(WATER).basis("sto-3g");
    let uks = unrestricted_molecule
        .density_functional_unrestricted(&options)
        .unwrap();
    let uks_reference = uks.to_orbital_reference(&unrestricted_molecule).unwrap();
    assert_eq!(uks_reference.method, ReferenceMethod::Uks);
    uks_reference.validate_canonical(1e-5, 1e-5).unwrap();
    PopulationAnalysisInput::from_orbital_reference(&uks_reference).unwrap();
}

#[test]
fn xtb_adapter_reconstructs_spin_densities_from_retained_orbitals() {
    let params = XtbParams::from_default_gfn1_json_file().unwrap();
    let molecule = Molecule::new(
        "2
H2
H 0.0 0.0 0.0
H 0.0 0.0 0.74
",
    );
    let energy = gfn1_energy_closed_shell(&molecule, &params, 0).unwrap();
    let reference = energy.to_orbital_reference(&molecule).unwrap();
    assert_eq!(reference.method, ReferenceMethod::Xtb);
    assert_eq!(
        reference.spin_treatment,
        SpinTreatment::RestrictedClosedShell
    );
    PopulationAnalysisInput::from_orbital_reference(&reference).unwrap();
}
