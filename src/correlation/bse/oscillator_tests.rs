//! The spin factor is the whole difference between the closed- and open-shell
//! conventions, so it is what these pin down.

use ndarray::{Array2, Array3};

use super::oscillator::{
    configuration_dipoles, transition_properties, unrestricted_configuration_dipoles,
    SINGLET_FACTOR, TRIPLET_FACTOR, UNRESTRICTED_FACTOR,
};
use crate::correlation::gw::OrbitalWindow;

/// Two occupied, three virtual.
fn window() -> OrbitalWindow {
    OrbitalWindow::new(0, 0, 2, 5).unwrap()
}

fn amplitudes() -> Array2<f64> {
    // Two states over six pairs, normalised enough to be meaningful.
    let mut x = Array2::<f64>::zeros((2, 6));
    x[(0, 0)] = 0.8;
    x[(0, 3)] = 0.6;
    x[(1, 1)] = 1.0;
    x
}

fn dipoles() -> Array2<f64> {
    let mut d = Array2::<f64>::zeros((6, 3));
    for pair in 0..6 {
        d[(pair, 0)] = 0.1 * (pair as f64 + 1.0);
        d[(pair, 2)] = -0.05 * (pair as f64 + 1.0);
    }
    d
}

/// A restricted singlet's dipole carries `sqrt(2)`, so its oscillator
/// strength is exactly twice the unrestricted one built from the same numbers.
#[test]
fn the_singlet_factor_doubles_the_strength_against_the_unrestricted_one() {
    let energies = [0.3, 0.5];
    let singlet =
        transition_properties(&energies, &amplitudes(), &dipoles(), SINGLET_FACTOR).unwrap();
    let open =
        transition_properties(&energies, &amplitudes(), &dipoles(), UNRESTRICTED_FACTOR).unwrap();

    for state in 0..2 {
        assert!(
            (singlet.oscillator_strengths[state] - 2.0 * open.oscillator_strengths[state]).abs()
                < 1.0e-12,
            "state {state}: {} against twice {}",
            singlet.oscillator_strengths[state],
            open.oscillator_strengths[state]
        );
    }
}

/// Triplets are dark from a singlet ground state.
#[test]
fn triplets_have_no_intensity() {
    let energies = [0.3, 0.5];
    let triplet =
        transition_properties(&energies, &amplitudes(), &dipoles(), TRIPLET_FACTOR).unwrap();
    for state in 0..2 {
        assert_eq!(triplet.oscillator_strengths[state], 0.0);
        assert_eq!(triplet.dipoles[state], [0.0; 3]);
    }
}

/// `f = (2/3) Om |mu|^2` with `mu` the contraction: checked by hand.
#[test]
fn the_strength_is_two_thirds_omega_dipole_squared() {
    let energies = [0.4];
    let mut x = Array2::<f64>::zeros((1, 6));
    x[(0, 2)] = 1.0;
    let properties =
        transition_properties(&energies, &x, &dipoles(), UNRESTRICTED_FACTOR).unwrap();

    // Pair 2 has dipole (0.3, 0, -0.15).
    let expected_square: f64 = 0.3 * 0.3 + 0.15 * 0.15;
    assert!((properties.dipoles[0][0] - 0.3).abs() < 1.0e-13);
    assert!(
        (properties.oscillator_strengths[0] - (2.0 / 3.0) * 0.4 * expected_square).abs() < 1.0e-13
    );
}

/// A frozen core shifts which rows of the dipole matrix are taken. Reading
/// from row zero instead would silently use the wrong orbitals.
#[test]
fn a_frozen_core_takes_the_right_rows() {
    let frozen = OrbitalWindow::new(1, 0, 2, 5).unwrap();
    // Occupied rows 0 and 1, virtual columns 0..3; distinguishable entries.
    let block = Array2::from_shape_fn((2, 3), |(i, a)| 10.0 * i as f64 + a as f64);
    let blocks = [block.clone(), block.clone(), block];

    let dipoles = configuration_dipoles(&blocks, &frozen).unwrap();
    // One active occupied (index 1 of the full set) against three virtuals.
    assert_eq!(dipoles.nrows(), 3);
    for a in 0..3 {
        assert!(
            (dipoles[(a, 0)] - (10.0 + a as f64)).abs() < 1.0e-13,
            "row {a} took {} instead of the frozen-core-shifted value",
            dipoles[(a, 0)]
        );
    }
}

/// The open-shell ordering is all alpha pairs, then all beta pairs, matching
/// the particle-hole composite index the screening uses.
#[test]
fn the_open_shell_blocks_stack_alpha_then_beta() {
    let alpha = OrbitalWindow::new(0, 0, 2, 5).unwrap();
    let beta = OrbitalWindow::new(0, 0, 1, 5).unwrap();
    let alpha_block = Array2::from_elem((2, 3), 1.0);
    let beta_block = Array2::from_elem((1, 4), 2.0);
    let alpha_blocks = [alpha_block.clone(), alpha_block.clone(), alpha_block];
    let beta_blocks = [beta_block.clone(), beta_block.clone(), beta_block];

    let dipoles =
        unrestricted_configuration_dipoles([&alpha_blocks, &beta_blocks], [&alpha, &beta]).unwrap();

    assert_eq!(dipoles.nrows(), 6 + 4);
    for pair in 0..6 {
        assert_eq!(dipoles[(pair, 0)], 1.0, "alpha pair {pair}");
    }
    for pair in 6..10 {
        assert_eq!(dipoles[(pair, 0)], 2.0, "beta pair {pair}");
    }
}

#[test]
fn mismatched_shapes_are_rejected() {
    assert!(transition_properties(&[0.3], &amplitudes(), &dipoles(), 1.0).is_err());
    assert!(
        transition_properties(&[0.3, 0.5], &amplitudes(), &Array2::zeros((4, 3)), 1.0).is_err()
    );
    let _ = Array3::<f64>::zeros((1, 1, 1));
}
