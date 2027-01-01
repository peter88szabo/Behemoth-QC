//! Reference invariants with known exact AO and MO matrices.

use super::{
    MolecularMetadata, OrbitalReference, ReferenceMethod, SpinOrbitalBlock, SpinTreatment,
};
use ndarray::{array, Array2};
use std::borrow::Cow;

/// Two electrons in the first spatial orbital. Identity coefficients are
/// the control. The caller also supplies scaled or rank-reduced AO metrics.
fn closed<'a>(
    c: &'a Array2<f64>,
    s: &'a Array2<f64>,
    density: &'a Array2<f64>,
) -> OrbitalReference<'a> {
    let block = || SpinOrbitalBlock {
        coefficients: c,
        occupations: Cow::Owned(
            (0..c.ncols())
                .map(|i| if i == 0 { 1.0 } else { 0.0 })
                .collect(),
        ),
        orbital_energies: None,
        density: Cow::Borrowed(density),
        fock: None,
    };
    OrbitalReference {
        method: ReferenceMethod::Rhf,
        spin_treatment: SpinTreatment::RestrictedClosedShell,
        converged: true,
        total_energy: -1.0,
        electronic_energy: None,
        nuclear_repulsion_energy: None,
        basis_representation: None,
        overlap: s,
        core_hamiltonian: None,
        alpha: block(),
        beta: block(),
        metadata: MolecularMetadata {
            atom_labels: vec!["He".into()],
            atom_z: vec![2.0],
            atom_core_z: None,
            atom_coords_bohr: vec![[0.0; 3]],
            ao_to_atom: vec![0; s.nrows()],
        },
    }
}

/// All invalid cases except the count control have the same trace as the
/// valid determinant. Occupied and virtual columns both require checks.
#[test]
fn the_trace_does_not_certify_an_orbital_reference() {
    let i = Array2::eye(2);
    let p = array![[1., 0.], [0., 0.]];
    let control = || closed(&i, &i, &p);
    control().validate(1e-8).unwrap();
    let wrong = array![[0., 0.], [0., 1.]];
    assert!(closed(&i, &i, &wrong)
        .validate(1e-8)
        .unwrap_err()
        .to_string()
        .contains("occupations"));
    let doubled = array![[1., 1.], [0., 0.]];
    assert!(closed(&doubled, &i, &p)
        .validate(1e-8)
        .unwrap_err()
        .to_string()
        .contains("orthonormal"));
    assert!(closed(&i, &i, &i).validate(1e-8).is_err());
    let mut r = control();
    r.converged = false;
    assert!(r.validate(1e-8).is_err());
    let mut r = control();
    r.beta.orbital_energies = Some(&[-1.0, f64::NAN]);
    assert!(r.validate(1e-8).is_err());
    let bad = array![[0., 0.], [0., f64::NAN]];
    let mut r = control();
    r.beta.fock = Some(&bad);
    assert!(r.validate(1e-8).is_err());
    let mut r = control();
    r.core_hamiltonian = Some(&bad);
    assert!(r.validate(1e-8).is_err());
    let mut r = control();
    r.electronic_energy = Some(f64::INFINITY);
    assert!(r.validate(1e-8).is_err());
}

/// A rectangular MO matrix is legitimate. In this metric the first AO
/// has norm 2, so the one-electron density coefficient is a quarter.
#[test]
fn reduced_spaces_require_metric_normalization_and_density_support() {
    let s = array![[4., 0.], [0., 1.]];
    let c = array![[0.5], [0.0]];
    let p = array![[0.25, 0.], [0., 0.]];
    closed(&c, &s, &p).validate(1e-8).unwrap();
    let leaking = array![[0.25, 0.1], [0.1, 0.]];
    assert!(closed(&c, &s, &leaking)
        .validate(1e-8)
        .unwrap_err()
        .to_string()
        .contains("outside"));
}

/// Active-space occupations give the diagonal of the one-body RDM.
/// Real coherences are legal in a non-natural active basis.
#[test]
fn only_correlated_orbitals_allow_off_diagonal_occupations() {
    let i = Array2::eye(2);
    let p = array![[0.6, 0.1], [0.1, 0.4]];
    let mut r = closed(&i, &i, &p);
    r.alpha.occupations = Cow::Owned(vec![0.6, 0.4]);
    r.beta.occupations = r.alpha.occupations.clone();
    assert!(r.validate(1e-8).is_err());
    r.method = ReferenceMethod::Casscf;
    r.validate(1e-8).unwrap();
    r.alpha.occupations = Cow::Owned(vec![0.4, 0.6]);
    r.beta.occupations = r.alpha.occupations.clone();
    assert!(r.validate(1e-8).is_err());
}

/// A rotated correlated density can need the eigenvalue check even if
/// every orbital occupation is legal. The first example is a rank-one
/// projector and the second has the same diagonal but impossible coherence.
#[test]
fn active_density_requires_physical_natural_spin_occupations() {
    let i = Array2::eye(2);
    for (coherence, accepted) in [(0.4, true), (0.45, false)] {
        let p = array![[0.8, coherence], [coherence, 0.2]];
        let mut r = closed(&i, &i, &p);
        r.method = ReferenceMethod::Casscf;
        r.alpha.occupations = Cow::Owned(vec![0.8, 0.2]);
        r.beta.occupations = r.alpha.occupations.clone();
        let result = r.validate(1e-8);
        if accepted {
            result.unwrap();
        } else {
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("natural spin occupations"));
        }
    }
}

/// An energy-bearing canonical reference claims more than a density. The
/// operator must be diagonal in the supplied basis, with the supplied roots.
#[test]
fn canonical_eigenpairs_are_checked_in_each_spin() {
    let i = Array2::eye(2);
    let p = array![[1., 0.], [0., 0.]];
    let mut r = closed(&i, &i, &p);
    assert!(r.validate_canonical(1e-8, 1e-8).is_err());
    let f = array![[-0.5, 0.], [0., 0.2]];
    for spin in [&mut r.alpha, &mut r.beta] {
        spin.fock = Some(&f);
        spin.orbital_energies = Some(&[-0.5, 0.2]);
    }
    r.validate_canonical(1e-8, 1e-8).unwrap();
    let rotated = array![[-0.5, 0.1], [0.1, 0.2]];
    r.beta.fock = Some(&rotated);
    r.validate(1e-8).unwrap();
    assert!(r.validate_canonical(1e-8, 1e-8).is_err());
    r.beta.fock = Some(&f);
    r.alpha.orbital_energies = Some(&[-0.5, 0.3]);
    assert!(r.validate_canonical(1e-8, 1e-8).is_err());
}
