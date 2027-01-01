//! Physical input conventions and regression checks for the molecular frontend.

use super::calculation_input::NegfInput;
use super::observables::HARTREE_TO_EV;
use super::reference_runner::energy_panels;
use super::Reservoir;
use std::collections::BTreeMap;
use std::path::Path;

/// Minimal explicit two-reservoir model, with the Fermi level away from zero.
fn entries() -> BTreeMap<String, String> {
    [
        ("fermi_energy_ev", "-10"),
        ("tip_atoms", "1-2, 4"),
        ("tip_width_ev", "0.1"),
        ("sample_aos", "3"),
        ("sample_width_ev", "0.2"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect()
}

#[test]
fn panel_validation_keeps_original_window_when_adding_reservoirs() {
    let input = NegfInput::from_entries(&entries(), Path::new("model.inp")).unwrap();
    let reservoirs = [-9.9, -10.1].map(|mu| Reservoir {
        chemical_potential: mu / HARTREE_TO_EV,
        temperature_kelvin: 300.0,
    });
    let panels = energy_panels(&input, &reservoirs).unwrap();
    assert!((panels[0] * HARTREE_TO_EV + 15.0).abs() < 1e-12);
    assert!((panels.last().unwrap() * HARTREE_TO_EV + 5.0).abs() < 1e-12);
    assert!(panels.windows(2).all(|p| p[0] < p[1]));
    for r in reservoirs {
        assert!(panels.contains(&r.chemical_potential));
    }
    assert_eq!(input.contacts[0].atoms, vec![1, 2, 4]);
}

#[test]
fn reject_ambiguous_contact_physics_and_missing_energy_alignment() {
    let mut e = entries();
    e.remove("fermi_energy_ev");
    assert!(NegfInput::from_entries(&e, Path::new("test.inp")).is_err());
    e = entries();
    e.insert("tip_aos".into(), "1".into());
    assert!(NegfInput::from_entries(&e, Path::new("test.inp")).is_err());
    e = entries();
    e.insert("tip_atoms".into(), "1-3, 2".into());
    assert!(NegfInput::from_entries(&e, Path::new("test.inp")).is_err());
    e = entries();
    e.insert("tip_width_ev".into(), "-1".into());
    assert!(NegfInput::from_entries(&e, Path::new("test.inp")).is_err());
}

#[test]
fn zero_bias_does_not_bypass_invalid_regulator_checks() {
    use super::{Device, Lead, Matrix, Reservoir, SolveOptions, WideBandLead};
    let d = Device::new(Matrix::zeros((1, 1)), Matrix::eye(1), 1e-12).unwrap();
    let l = WideBandLead::on_aos(d.overlap(), &[0], 0.1, 0.0).unwrap();
    let leads: [&dyn Lead; 2] = [&l, &l];
    let reservoirs = [Reservoir {
        chemical_potential: 0.0,
        temperature_kelvin: 300.0,
    }; 2];
    let invalid = SolveOptions {
        eta: -1e-8,
        ..Default::default()
    };
    assert!(super::integration::current(
        &d,
        &leads,
        &reservoirs,
        0,
        1,
        1,
        &[-1.0, 1.0],
        invalid,
        Default::default()
    )
    .is_err());
    assert!(super::density::nonequilibrium_density(
        &d,
        &leads,
        &reservoirs,
        0,
        16,
        &[-1.0, 1.0],
        &[],
        invalid,
        Default::default()
    )
    .is_err());
}

#[test]
fn angular_contacts_select_all_radial_contractions_in_both_ao_representations() {
    use crate::hamiltonian::hartree_fock::{
        restricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
    };
    use crate::molecule::Molecule;
    use crate::reference::OrbitalReferenceAdapter;
    for basis in [
        RhfBasisRepresentation::Cartesian,
        RhfBasisRepresentation::Spherical,
    ] {
        let mut molecule = Molecule::new(
            "2
H2 contact ordering
H 0 0 -0.37
H 0 0 0.37
",
        )
        .basis("cc-pvtz");
        let result = restricted_hartree_fock(
            &mut molecule,
            &RhfOptions {
                basis_representation: basis,
                ..Default::default()
            },
        )
        .unwrap();
        let reference = result.to_orbital_reference(&molecule).unwrap();
        let mut e = entries();
        e.insert("tip_atoms".into(), "1".into());
        e.insert("tip_orbitals".into(), "s".into());
        e.remove("sample_aos");
        e.insert("sample_atoms".into(), "2".into());
        e.insert("sample_orbitals".into(), "pz".into());
        let input = NegfInput::from_entries(&e, Path::new("contacts.inp")).unwrap();
        let resolved = super::contact_selection::resolve(&input, &molecule, &reference).unwrap();
        // H/cc-pVTZ is [3s,2p,1d]; each component selection must keep all
        // radial contractions, irrespective of Cartesian/spherical d ordering.
        assert_eq!(resolved.contacts[0].resolved_aos.as_ref().unwrap().len(), 3);
        assert_eq!(resolved.contacts[1].resolved_aos.as_ref().unwrap().len(), 2);
        for &ao in resolved.contacts[1].resolved_aos.as_ref().unwrap() {
            assert_eq!(reference.metadata.ao_to_atom[ao - 1], 1);
        }
    }
}
