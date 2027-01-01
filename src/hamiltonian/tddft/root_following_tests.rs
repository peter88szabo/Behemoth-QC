//! Physical mixed-AO overlaps on a minimal water basis with deliberately
//! permuted and rotated transition densities. The matrices are constructed
//! so the expected state identities are independent of eigenvalue ordering.

use super::super::ExactResponseOptions;
use super::*;
use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
};
use crate::molecule::Molecule;
use std::fs;

/// Three independent normalized single transitions on the same converged
/// orbitals. This separates the matching test from the response solver.
fn water() -> Result<ResponseWavefunction> {
    let mut mol = Molecule::new(
        "\
O 0 0 0
H 0 -.757 .587
H 0 .757 .587",
    )
    .basis("sto-3g");
    let hf = restricted_hartree_fock(
        &mut mol,
        &RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            ..Default::default()
        },
    )?;
    let (o, v) =
        super::super::state_overlap::split_orbitals(&hf.molecular_orbitals, hf.occupied_orbitals);
    let roots = (0..3)
        .map(|k| {
            let mut x = Array2::zeros((o.ncols(), v.ncols()));
            x[(k, 0)] = 1.;
            vec![x]
        })
        .collect();
    Ok(ResponseWavefunction::new(
        vec![o],
        vec![v],
        roots,
        &mol,
        true,
    ))
}

fn choose(
    t: &SharedRootFollowing,
    frame: &ResponseWavefunction,
    requested: usize,
    window: usize,
    e: [f64; 3],
) -> Result<usize> {
    let opt = ExactResponseOptions {
        number_of_roots: Some(window),
        gradient_response_tolerance: 1e-8,
        ..Default::default()
    };
    select_response(t, frame.clone(), requested, e.into_iter(), &opt)
}

#[test]
fn ordered_crossing_boundary_and_degeneracy_are_distinct() -> Result<()> {
    let base = water()?;
    let t = RootFollowing::shared();
    let energies = [0.1, 0.2, 0.3];
    assert!(choose(&t, &base, 0, 2, [0.1, 0.1, 0.3]).is_err());
    assert!(t.lock().unwrap().anchor.is_none());
    assert_eq!(choose(&t, &base, 0, 2, energies)?, 0);
    let mut later = base.clone();
    later.roots.swap(0, 1);
    assert_eq!(choose(&t, &later, 0, 2, energies)?, 1);
    assert!(choose(&t, &later, 0, 1, energies).is_err());
    assert!(choose(&t, &later, 0, 2, [0.1, 0.2, 0.200000001]).is_err());
    later.roots.swap(1, 2);
    assert!(choose(&t, &later, 0, 2, energies)
        .unwrap_err()
        .to_string()
        .contains("outside"));
    assert_eq!(choose(&t, &later, 0, 3, energies)?, 2);
    assert_eq!(choose(&t, &base, 0, 2, energies)?, 0);
    Ok(())
}

/// A 45-degree rotation defeats individual matching. The 2D span still
/// has unit area overlap. Chosen indices remain distinct and an outside
/// state at the same energy invalidates the identified manifold.
#[test]
fn meci_span_keeps_distinct_rotated_and_exchanged_roots() -> Result<()> {
    let mut frame = water()?;
    let t = RootFollowing::intersection(0, 1, true)?;
    let energies = [0.1, 0.2, 0.3];
    assert_eq!(choose(&t, &frame, 0, 3, energies)?, 0);
    assert_eq!(choose(&t, &frame, 1, 3, energies)?, 1);
    frame.roots.swap(0, 1);
    assert_eq!(choose(&t, &frame, 0, 3, energies)?, 1);
    assert_eq!(choose(&t, &frame, 1, 3, energies)?, 0);
    let (x, y) = (frame.roots[0][0].clone(), frame.roots[1][0].clone());
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    frame.roots[0][0] = (&x + &y) * scale;
    frame.roots[1][0] = (&x - &y) * scale;
    for root in 0..2 {
        assert_eq!(choose(&t, &frame, root, 3, [0.1, 0.1, 0.3])?, root);
    }
    assert!(choose(&t, &frame, 0, 3, [0.1, 0.2, 0.2]).is_err());
    frame.roots.swap(0, 2);
    let a = choose(&t, &frame, 0, 3, energies)?;
    let b = choose(&t, &frame, 1, 3, energies)?;
    assert!(a != b && a >= 1 && b >= 1);
    assert!(choose(&t, &frame, 0, 2, energies).is_err());
    frame.roots[1] = frame.roots[2].clone();
    assert!(choose(&t, &frame, 0, 3, energies).is_err());
    Ok(())
}

/// Restoring the pair by one of its members must keep the original
/// two-dimensional anchor. Reordering the roots does not change the span.
#[test]
fn meci_restart_keeps_both_labels_when_the_upper_state_is_seen_first() -> Result<()> {
    let mut frame = water()?;
    let energies = [0.1, 0.2, 0.3];
    let path = std::env::temp_dir()
        .join(format!("behemoth-follow-pair-{}.state", std::process::id()))
        .to_str()
        .unwrap()
        .to_string();
    let tracker = |save: bool, second: usize| -> Result<SharedRootFollowing> {
        let t = RootFollowing::intersection(0, second, true)?;
        t.lock().unwrap().configure(
            "TDA".into(),
            (!save).then(|| path.clone()),
            save.then(|| path.clone()),
        )?;
        Ok(t)
    };
    choose(&tracker(true, 1)?, &frame, 0, 2, energies)?;
    frame.roots.swap(0, 2);
    frame.roots.swap(0, 1);
    let restarted = tracker(false, 1)?;
    assert_eq!(choose(&restarted, &frame, 1, 3, energies)?, 0);
    assert_eq!(choose(&restarted, &frame, 0, 3, energies)?, 2);
    assert!(choose(&tracker(false, 2)?, &frame, 0, 3, energies).is_err());
    fs::remove_file(path)?;
    Ok(())
}

/// Saving has no implicit read-back behavior. A fresh tracker restores
/// the original state and refuses truncated data or incompatible settings.
#[test]
fn explicit_reference_round_trip_preserves_a_reordered_state() -> Result<()> {
    let mut frame = water()?;
    let energies = [0.1, 0.2, 0.3];
    let path = std::env::temp_dir()
        .join(format!("behemoth-follow-{}.state", std::process::id()))
        .to_str()
        .unwrap()
        .to_string();
    let tracker = |save: bool, model: &str| -> Result<SharedRootFollowing> {
        let t = RootFollowing::shared();
        t.lock().unwrap().configure(
            model.into(),
            (!save).then(|| path.clone()),
            save.then(|| path.clone()),
        )?;
        Ok(t)
    };
    choose(&tracker(true, "TDA")?, &frame, 0, 2, energies)?;
    assert!(choose(&tracker(true, "TDA")?, &frame, 0, 2, energies).is_err());
    frame.roots.swap(0, 2);
    assert_eq!(choose(&tracker(false, "TDA")?, &frame, 0, 3, energies)?, 2);
    assert!(choose(&tracker(false, "TDA")?, &frame, 1, 3, energies).is_err());
    assert!(choose(&tracker(false, "TDA")?, &frame, 0, 1, energies).is_err());
    assert!(choose(&tracker(false, "TDDFT")?, &frame, 0, 3, energies).is_err());
    let mut other = frame.clone();
    other.molecule.atom[0].basis.name = "different".into();
    assert!(choose(&tracker(false, "TDA")?, &other, 0, 3, energies).is_err());
    let mut bytes = fs::read(&path)?;
    bytes.pop();
    fs::write(&path, bytes)?;
    assert!(choose(&tracker(false, "TDA")?, &frame, 0, 3, energies).is_err());
    fs::remove_file(path)?;
    Ok(())
}
