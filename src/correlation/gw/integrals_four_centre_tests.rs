//! Index ordering is the whole risk here.
//!
//! Every block these tests check is a four-index tensor whose meaning depends
//! entirely on which index is which. A transposed pair does not crash, does
//! not produce a NaN, and does not fail a symmetry check -- it produces
//! quasiparticle energies that are wrong by a few electronvolts, which is
//! indistinguishable from a physics result.
//!
//! So each test computes the **full** MO tensor once, with a single call whose
//! argument order is unambiguous, and then requires the trait's block to equal
//! a slice of it. The oracle is independent of the code under test in the only
//! way that matters: it never asks the backend where an index went.

use super::integrals::GwIntegrals;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::reference::GwReference;
use super::test_fixtures::{
    full_mo_tensor, packed_eris, reference, unrestricted_reference, unrestricted_windows, AOS,
    OCCUPIED,
};
use crate::molecule_integrals::PackedAoEri;

fn integrals_for(window: OrbitalWindow) -> (PackedAoEri, GwReference, OrbitalWindow) {
    (packed_eris(), reference(), window)
}

#[test]
fn the_occupied_virtual_block_is_the_full_transform_restricted_to_ov_pairs() {
    let window = OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap();
    let (eris, reference, window) = integrals_for(window);
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let block = integrals.occupied_virtual_pairs(0, 0).unwrap();
    let full = full_mo_tensor();

    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();
    assert_eq!(block.dim(), (occupied, virtuals, occupied, virtuals));

    for i in 0..occupied {
        for a in 0..virtuals {
            for j in 0..occupied {
                for b in 0..virtuals {
                    let expected = full[(i, OCCUPIED + a, j, OCCUPIED + b)];
                    assert!(
                        (block[(i, a, j, b)] - expected).abs() < 1.0e-12,
                        "(ia|jb) at ({i},{a},{j},{b}) is {} but the full transform has {expected}",
                        block[(i, a, j, b)]
                    );
                }
            }
        }
    }
}

/// The excitation-density block is `(pq|jb)`, an orbital *pair* against an
/// occupied-virtual pair.
///
/// QuAcK writes this as `ERI(p,j,q,b)` because its array is in physicists'
/// notation. Transcribing that index order into a chemists' call gives
/// `(pj|qb)`, which is a real integral of the right shape and entirely the
/// wrong one. This test is what distinguishes them.
#[test]
fn the_excitation_density_block_pairs_two_orbitals_against_an_occupied_virtual_pair() {
    let window = OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap();
    let (eris, reference, window) = integrals_for(window);
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let block = integrals.orbital_pair_occupied_virtual(0, 0).unwrap();
    let full = full_mo_tensor();

    let orbitals = window.active_orbital_count();
    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();
    assert_eq!(block.dim(), (orbitals, orbitals, occupied, virtuals));

    for p in 0..orbitals {
        for q in 0..orbitals {
            for j in 0..occupied {
                for b in 0..virtuals {
                    let expected = full[(p, q, j, OCCUPIED + b)];
                    assert!(
                        (block[(p, q, j, b)] - expected).abs() < 1.0e-12,
                        "(pq|jb) at ({p},{q},{j},{b}) is {} but the full transform has {expected}",
                        block[(p, q, j, b)]
                    );
                }
            }
        }
    }
}

/// The wrong transcription is a *different number*, not a rounding difference.
///
/// Without this, nothing in the suite would notice a reviewer "simplifying"
/// the block back to QuAcK's literal index order.
#[test]
fn the_chemists_and_physicists_readings_of_the_density_block_are_not_the_same_integral() {
    let window = OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap();
    let full = full_mo_tensor();
    let mut largest_gap = 0.0f64;
    for p in 0..window.active_orbital_count() {
        for q in 0..window.active_orbital_count() {
            for j in 0..OCCUPIED {
                for b in 0..(AOS - OCCUPIED) {
                    let chemists = full[(p, q, j, OCCUPIED + b)];
                    let transcribed = full[(p, j, q, OCCUPIED + b)];
                    largest_gap = largest_gap.max((chemists - transcribed).abs());
                }
            }
        }
    }
    assert!(
        largest_gap > 1.0e-3,
        "(pq|jb) and (pj|qb) differ by at most {largest_gap:.3e} on this test system, so it          cannot tell the two notations apart -- pick a less symmetric one"
    );
}

#[test]
fn a_frozen_window_shifts_the_orbitals_each_index_reaches() {
    // One core frozen, two virtuals frozen: active occupied is orbital 1
    // alone, active virtual is orbitals 2 and 3, active orbitals are 1..4.
    let window = OrbitalWindow::new(1, 2, OCCUPIED, AOS).unwrap();
    let (eris, reference, window) = integrals_for(window);
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let full = full_mo_tensor();

    let ov = integrals.occupied_virtual_pairs(0, 0).unwrap();
    assert_eq!(ov.dim(), (1, 2, 1, 2));
    for a in 0..2 {
        for b in 0..2 {
            let expected = full[(1, 2 + a, 1, 2 + b)];
            assert!(
                (ov[(0, a, 0, b)] - expected).abs() < 1.0e-12,
                "the frozen (ia|jb) block reaches the wrong orbitals at ({a},{b})"
            );
        }
    }

    let density = integrals.orbital_pair_occupied_virtual(0, 0).unwrap();
    assert_eq!(density.dim(), (3, 3, 1, 2));
    for p in 0..3 {
        for q in 0..3 {
            for b in 0..2 {
                let expected = full[(1 + p, 1 + q, 1, 2 + b)];
                assert!(
                    (density[(p, q, 0, b)] - expected).abs() < 1.0e-12,
                    "the frozen (pq|jb) block reaches the wrong orbitals at ({p},{q},{b})"
                );
            }
        }
    }
}

/// A mixed-spin block must be symmetric under swapping the two index pairs.
///
/// `(i^a a^a | j^b b^b) = (j^b b^b | i^a a^a)` is a property of the Coulomb
/// operator, not of the spins, so it holds however the two channels differ.
/// It is the sharpest available check on the spin offsets: getting either
/// offset wrong gives two blocks that are not transposes of one another.
#[test]
fn the_two_mixed_spin_orderings_are_transposes_of_one_another() {
    let eris = packed_eris();
    let reference = unrestricted_reference();
    let windows = unrestricted_windows();
    let integrals = FourCentreGwIntegrals::new(&eris, &reference, windows.clone()).unwrap();

    let alpha_beta = integrals.occupied_virtual_pairs(0, 1).unwrap();
    let beta_alpha = integrals.occupied_virtual_pairs(1, 0).unwrap();

    let (ao, av) = (
        windows[0].active_occupied_count(),
        windows[0].active_virtual_count(),
    );
    let (bo, bv) = (
        windows[1].active_occupied_count(),
        windows[1].active_virtual_count(),
    );
    assert_eq!(alpha_beta.dim(), (ao, av, bo, bv));
    assert_eq!(beta_alpha.dim(), (bo, bv, ao, av));

    for i in 0..ao {
        for a in 0..av {
            for j in 0..bo {
                for b in 0..bv {
                    let forward = alpha_beta[(i, a, j, b)];
                    let backward = beta_alpha[(j, b, i, a)];
                    assert!(
                        (forward - backward).abs() < 1.0e-12,
                        "(i{i} a{a} | j{j} b{b}) is {forward} one way and {backward} the other"
                    );
                }
            }
        }
    }
}

/// With identical spin channels, every spin class collapses to the same block.
///
/// A restricted determinant written as an unrestricted one must give
/// `aaaa = aabb = bbbb`. This catches an offset that reads the right spin by
/// accident on one side only.
#[test]
fn identical_spin_channels_make_every_spin_class_agree() {
    let eris = packed_eris();
    let restricted = reference();
    let window = OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &restricted, [window.clone(), window]).unwrap();

    let same_spin = integrals.occupied_virtual_pairs(0, 0).unwrap();
    for (bra, ket) in [(0usize, 1usize), (1, 0), (1, 1)] {
        let block = integrals.occupied_virtual_pairs(bra, ket).unwrap();
        for (found, expected) in block.iter().zip(same_spin.iter()) {
            assert!(
                (found - expected).abs() < 1.0e-12,
                "the ({bra},{ket}) block differs from the (0,0) one: {found} against {expected}"
            );
        }
    }
}

/// And with different channels they must **not** agree, or the test above is
/// vacuous.
#[test]
fn different_spin_channels_give_different_blocks() {
    let eris = packed_eris();
    let reference = unrestricted_reference();
    let windows = unrestricted_windows();
    let integrals = FourCentreGwIntegrals::new(&eris, &reference, windows).unwrap();

    let alpha = integrals.occupied_virtual_pairs(0, 0).unwrap();
    let beta = integrals.occupied_virtual_pairs(1, 1).unwrap();
    let largest = alpha
        .iter()
        .zip(beta.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        largest > 1.0e-3,
        "the two spin channels differ by at most {largest:.3e}, so the mixed-spin tests \
         cannot distinguish them"
    );
}

#[test]
fn a_window_that_does_not_cover_the_reference_is_refused() {
    let eris = packed_eris();
    let reference = reference();
    let window = OrbitalWindow::all_electron(OCCUPIED, AOS - 1).unwrap();
    // `.err()` rather than `expect_err`: the backend holds packed integrals
    // and does not implement `Debug`.
    let message = FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window])
        .err()
        .expect("a window over fewer orbitals than the reference has is inconsistent")
        .to_string();
    assert!(
        message.contains("orbitals"),
        "the refusal should say what disagrees, got: {message}"
    );
}
