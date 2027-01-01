//! The cutoff has to agree with `OrbitalWindow`'s "top `nR` virtuals"
//! convention, so these check the boundary cases where the two could drift.

use super::orbital_window::OrbitalWindow;
use super::orbital_window_selection::{electronvolts_to_hartree, frozen_virtuals_above};

/// Two occupied below zero, five virtuals climbing past it.
fn energies() -> Vec<f64> {
    vec![-1.0, -0.5, 0.1, 0.4, 0.9, 1.6, 2.5]
}

#[test]
fn a_generous_cutoff_freezes_nothing() {
    assert_eq!(frozen_virtuals_above(&energies(), 2, 10.0).unwrap(), 0);
}

#[test]
fn the_cutoff_counts_only_virtuals_above_it() {
    // Above 0.9: 1.6 and 2.5.
    assert_eq!(frozen_virtuals_above(&energies(), 2, 0.9).unwrap(), 2);
    // Above 0.35: 0.4, 0.9, 1.6, 2.5.
    assert_eq!(frozen_virtuals_above(&energies(), 2, 0.35).unwrap(), 4);
}

/// Strictly above, so an orbital sitting exactly on the cutoff survives. The
/// alternative would make a cutoff written as a printed orbital energy freeze
/// the very orbital the user read it off.
#[test]
fn an_orbital_exactly_on_the_cutoff_is_kept() {
    assert_eq!(frozen_virtuals_above(&energies(), 2, 1.6).unwrap(), 1);
}

/// The whole point: the count this returns must be a legal `nR`, and the
/// window it produces must keep exactly the orbitals below the cutoff.
#[test]
fn the_count_is_a_legal_frozen_virtual_count() {
    let energies = energies();
    let frozen = frozen_virtuals_above(&energies, 2, 0.9).unwrap();
    let window = OrbitalWindow::new(0, frozen, 2, energies.len()).unwrap();

    assert_eq!(window.active_virtual_count(), 3);
    for index in window.active_virtual() {
        assert!(
            energies[index] <= 0.9,
            "orbital {index} at {} survived a cutoff of 0.9",
            energies[index]
        );
    }
}

#[test]
fn a_cutoff_that_freezes_every_virtual_is_rejected() {
    let error = frozen_virtuals_above(&energies(), 2, -0.2).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("no excitations"),
        "the error should say why an empty virtual space is fatal, got: {message}"
    );
}

#[test]
fn a_non_finite_cutoff_is_rejected() {
    assert!(frozen_virtuals_above(&energies(), 2, f64::NAN).is_err());
}

#[test]
fn electronvolts_convert_to_hartree() {
    assert!((electronvolts_to_hartree(27.211_386_245_988) - 1.0).abs() < 1.0e-12);
    assert!((electronvolts_to_hartree(0.0)).abs() < 1.0e-15);
}
