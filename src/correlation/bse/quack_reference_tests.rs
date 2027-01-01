//! BSE against QuAcK, water/cc-pVDZ on QuAcK's geometry (`mol/water.xyz`),
//! spherical basis, all electrons, singlets (QuAcK runs 2026-10-03). The
//! agreement used to be checked by hand only.
//!
//! * G0W0@RHF + full phBSE + first-order dynamical correction (`dBSE = T`,
//!   `dTDA = T`): static 8.433677 10.485932 11.086372 13.145712 14.942217 eV,
//!   shifts -0.118036 -0.155005 -0.091029 -0.116739 -0.104142 eV.
//! * SRG-qsGW@RHF (`reg = T`, s = 500) + full phBSE: 8.336369 10.308432
//!   10.984227 13.036737 14.890081 eV.

use super::restricted_driver::{closed_shell_bse_tda, closed_shell_bse_tda_on_orbitals, BseOptions};
use super::unrestricted_driver::open_shell_bse_tda;
use crate::correlation::gw::{closed_shell_qsgw, windows_for, EvGwOptions, GwOptions};
use crate::hamiltonian::hartree_fock::{
    build_packed_eris_for_representation, restricted_hartree_fock, unrestricted_hartree_fock, RhfBasisRepresentation,
    RhfOptions, RhfResult,
};
use crate::molecule::Molecule;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const QUACK_G0W0_STATIC: [f64; 5] = [8.433677, 10.485932, 11.086372, 13.145712, 14.942217];
const QUACK_G0W0_SHIFT: [f64; 5] = [-0.118036, -0.155005, -0.091029, -0.116739, -0.104142];
const QUACK_QSGW: [f64; 5] = [8.336369, 10.308432, 10.984227, 13.036737, 14.890081];

fn water_molecule() -> Molecule {
    Molecule::new(
        "3
water (QuAcK mol/water.xyz)
O 0.00000000 0.00000000 -0.06990256
H 0.00000000 0.75753241 0.51843495
H 0.00000000 -0.75753241 0.51843495
",
    )
    .charge(0)
    .multi(1)
    .basis("cc-pvdz")
}

fn tight_spherical_scf() -> RhfOptions {
    RhfOptions {
        verbosity: 0,
        basis_representation: RhfBasisRepresentation::Spherical,
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        ..RhfOptions::default()
    }
}

fn water() -> (Molecule, RhfResult) {
    let mut molecule = water_molecule();
    let rhf = restricted_hartree_fock(&mut molecule, &tight_spherical_scf()).expect("water/cc-pVDZ RHF");
    (molecule, rhf)
}

fn all_electron() -> GwOptions {
    BseOptions::default().gw
}

#[test]
fn full_bse_at_g0w0_with_the_dynamical_correction_matches_quack() {
    let (mut molecule, rhf) = water();
    let bse = closed_shell_bse_tda(
        &mut molecule,
        &rhf,
        &BseOptions {
            gw: all_electron(),
            tamm_dancoff: false,
            roots: 5,
            dynamical: true,
            ..BseOptions::default()
        },
    )
    .expect("BSE@G0W0");
    let singlets = bse.singlet.as_ref().expect("singlets");
    let corrections = bse.dynamical[0].as_ref().expect("dynamical corrections");
    for root in 0..5 {
        let energy = singlets.excitations[root] * HARTREE_TO_EV;
        let shift = corrections[root].shift * HARTREE_TO_EV;
        println!(
            "  root {}: static {energy:.6} (QuAcK {}), shift {shift:.6} (QuAcK {})",
            root + 1,
            QUACK_G0W0_STATIC[root],
            QUACK_G0W0_SHIFT[root]
        );
        assert!((energy - QUACK_G0W0_STATIC[root]).abs() < 2.0e-5, "static root {}", root + 1);
        // The shift contracts the resonant X; X+Y (the old full-BSE input)
        // misses QuAcK by far more than this.
        assert!((shift - QUACK_G0W0_SHIFT[root]).abs() < 2.0e-5, "dynamical shift root {}", root + 1);
    }
}

/// The open-shell dynamical correction must contract the resonant `X`, as the
/// closed-shell one does (dynamical TDA, QuAcK `dTDA = T`).
///
/// A closed shell run through the unrestricted path is an exact oracle: its
/// spin-conserved manifold is the direct sum of the restricted singlets and the
/// `M_s = 0` triplets, with `X_alpha = +-X_beta = X_R / sqrt(2)`. The screened
/// dynamical kernel is same-spin only, so `<X_U|K|X_U> = <X_R|K|X_R>` and every
/// unrestricted root must carry the shift and `Z` of its restricted partner,
/// which `full_bse_at_g0w0_with_the_dynamical_correction_matches_quack` ties to
/// QuAcK. Contracting `X+Y` instead (the full-BSE amplitudes kept for the
/// oscillator strengths) changes both `<X|K(Om)-K_s|X>` and the slope.
#[test]
fn full_bse_dynamical_correction_on_a_closed_shell_uhf_equals_rhf() {
    const ROOTS: usize = 10;
    let options = BseOptions {
        gw: all_electron(),
        singlet: true,
        triplet: true,
        tamm_dancoff: false,
        roots: ROOTS,
        dynamical: true,
        ..BseOptions::default()
    };
    let (mut molecule, rhf) = water();
    let restricted = closed_shell_bse_tda(&mut molecule, &rhf, &options).expect("restricted BSE@G0W0");
    // (static energy, shift, Z, label) of every restricted root that was corrected.
    let mut reference = Vec::new();
    for (slot, label) in [(0usize, 'S'), (1usize, 'T')] {
        let solution = [restricted.singlet.as_ref(), restricted.triplet.as_ref()][slot].expect("both channels");
        let corrections = restricted.dynamical[slot].as_ref().expect("restricted dynamical corrections");
        for (root, correction) in corrections.iter().enumerate() {
            reference.push((solution.excitations[root], correction.shift, correction.renormalisation, label));
        }
    }

    let mut molecule = water_molecule();
    let uhf = unrestricted_hartree_fock(&mut molecule, &tight_spherical_scf()).expect("water/cc-pVDZ UHF");
    // Spherical, like the UHF itself.
    let eris = build_packed_eris_for_representation(&mut molecule, RhfBasisRepresentation::Spherical);
    let unrestricted = open_shell_bse_tda(&mut molecule, &uhf, &eris, &options).expect("unrestricted BSE@G0W0");
    let corrections = unrestricted.dynamical.as_ref().expect("unrestricted dynamical corrections");
    assert_eq!(corrections.len(), ROOTS);

    let mut matched = [0usize; 2];
    for (root, correction) in corrections.iter().enumerate() {
        let energy = unrestricted.spin_conserved.excitations[root];
        // Identify the partner by its static energy: distinct water roots are
        // separated by far more than this window.
        let partners: Vec<_> = reference.iter().filter(|entry| (entry.0 - energy).abs() * HARTREE_TO_EV < 1.0e-4).collect();
        assert_eq!(partners.len(), 1, "unrestricted root {} at {:.6} eV has no unique restricted partner", root + 1, energy * HARTREE_TO_EV);
        let (_, shift, renormalisation, label) = *partners[0];
        println!(
            "  root {}: {label} {:.6} eV, shift UHF {:.6} / RHF {:.6} eV, Z UHF {:.6} / RHF {:.6}",
            root + 1,
            energy * HARTREE_TO_EV,
            correction.shift * HARTREE_TO_EV,
            shift * HARTREE_TO_EV,
            correction.renormalisation,
            renormalisation
        );
        assert!((correction.shift - shift).abs() * HARTREE_TO_EV < 1.0e-5, "dynamical shift of unrestricted root {}", root + 1);
        assert!((correction.renormalisation - renormalisation).abs() < 1.0e-6, "Z of unrestricted root {}", root + 1);
        matched[usize::from(label == 'T')] += 1;
    }
    // Both kinds of state must have been exercised.
    assert!(matched[0] >= 2 && matched[1] >= 2, "matched singlets/triplets {matched:?}");
}

#[test]
fn full_bse_at_srg_qsgw_matches_quack() {
    let (mut molecule, rhf) = water();
    let gw = all_electron();
    let windows = windows_for(&rhf, &gw).expect("windows");
    let qsgw = closed_shell_qsgw(
        &rhf,
        &windows,
        &gw.g0w0,
        &EvGwOptions { convergence: 1.0e-7, damping: 0.5, ..EvGwOptions::default() },
    )
    .expect("qsGW");
    assert!(qsgw.converged, "SRG-qsGW must converge on water/cc-pVDZ");
    let bse = closed_shell_bse_tda_on_orbitals(
        &mut molecule,
        rhf.packed_ao_electron_repulsion_integrals.as_ref().expect("packed ERIs"),
        &qsgw.coefficients,
        &qsgw.orbital_energies,
        rhf.occupied_orbitals,
        rhf.basis_representation,
        &BseOptions { gw, tamm_dancoff: false, roots: 5, ..BseOptions::default() },
    )
    .expect("BSE@qsGW");
    let singlets = bse.singlet.as_ref().expect("singlets");
    for root in 0..5 {
        let energy = singlets.excitations[root] * HARTREE_TO_EV;
        println!("  root {}: {energy:.6} (QuAcK {})", root + 1, QUACK_QSGW[root]);
        assert!((energy - QUACK_QSGW[root]).abs() < 2.0e-5, "root {}", root + 1);
    }
}

/// Test the oscillator normalisation on a molecule independently of the
/// two-coordinate resolvent tests. QuAcK supplies the water geometry and
/// energy controls above. This is a spin-reduction identity, not a reference
/// C6 value from QuAcK. Both explicit spin blocks must reproduce the
/// restricted singlet tensor for a closed shell, with no factor of two.
#[test]
fn dipole_response_water_explicit_spin_reduces_to_the_singlet() {
    let (mut mol, rhf) = water();
    let mut open = water_molecule();
    let uhf = unrestricted_hartree_fock(&mut open, &tight_spherical_scf()).unwrap();
    let eris = build_packed_eris_for_representation(&mut open, RhfBasisRepresentation::Spherical);
    for tamm_dancoff in [true, false] {
        let options = BseOptions { tamm_dancoff, roots: 0, ..BseOptions::default() };
        let r = closed_shell_bse_tda(&mut mol, &rhf, &options).unwrap().dipole_response().unwrap();
        let u = open_shell_bse_tda(&mut open, &uhf, &eris, &options).unwrap().dipole_response().unwrap();
        assert_eq!(u.pole_count(), 2 * r.pole_count());
        for frequency in [0.0, 0.1, 0.76, 8.0] {
            let ar = r.polarizability(frequency).unwrap();
            let au = u.polarizability(frequency).unwrap();
            for i in 0..3 {
                for j in 0..3 {
                    assert!((ar[i][j] - au[i][j]).abs() < 1e-7, "{frequency} {ar:?} {au:?}");
                }
            }
        }
        assert!((r.c6_with(&r).unwrap() - u.c6_with(&u).unwrap()).abs() < 1e-6);
    }
    // A one-root Davidson solve is valid for excitation spectroscopy only.
    let low = BseOptions { tamm_dancoff: true, roots: 1, ..BseOptions::default() };
    let partial = closed_shell_bse_tda(&mut mol, &rhf, &low).unwrap();
    assert!(partial.singlet.as_ref().unwrap().excitations.len() < partial.gw.screening_window.particle_hole_dimension());
    assert!(partial.dipole_response().is_err());
}
