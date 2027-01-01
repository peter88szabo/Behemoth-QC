//! The dynamical kernel has one limit that pins its whole structure: at a
//! frequency far from every pole it must reduce to the static kernel.

use ndarray::{Array2, Array3};

use super::dynamical::{dynamical_corrections, dynamical_kernel};
use super::static_kernel::static_screened_kernel;
use crate::correlation::gw::OrbitalWindow;

/// Two occupied, three virtual: `nS = 6`.
fn window() -> OrbitalWindow {
    OrbitalWindow::new(0, 0, 2, 5).unwrap()
}

fn density(states: usize) -> Array3<f64> {
    let orbitals = 5;
    Array3::from_shape_fn((orbitals, orbitals, states), |(p, q, m)| {
        0.1 * (p as f64 + 1.0) * (q as f64 + 1.0) / (m as f64 + 2.0)
    })
}

fn quasiparticle() -> Vec<f64> {
    vec![-0.9, -0.5, 0.2, 0.6, 1.3]
}

/// At `Om = 0` with degenerate, vanishing orbital-energy gaps the dynamical
/// kernel reduces to the static one: both become `sum rho rho / (-Om_m)`
/// times their prefactors. The factor of two against four is the whole
/// difference, so this checks the prefactor as well as the pole structure.
#[test]
fn a_vanishing_gap_at_zero_frequency_reproduces_the_static_kernel() {
    let window = window();
    let excitations = vec![0.3, 0.7, 1.1, 1.5, 2.0, 2.6];
    let rho = density(excitations.len());
    // All quasiparticle energies equal: every `e_a - e_j` vanishes, so the
    // dynamical denominators collapse to `-Om_m` and the two poles coincide.
    let degenerate = vec![0.4; 5];

    let dynamical =
        dynamical_kernel(&rho, &excitations, &degenerate, &window, 0.0, 0.0).unwrap();
    let static_kernel = static_screened_kernel(&rho, &excitations, &window, 0.0).unwrap();

    for ia in 0..6 {
        for jb in 0..6 {
            // Static gives `+4 sum rho rho / Om`; dynamical at these settings
            // gives `-2 sum rho rho * 2 * (-1/Om)`, i.e. the same value.
            assert!(
                (dynamical.kernel[(ia, jb)] - static_kernel[(ia, jb)]).abs() < 1.0e-10,
                "({ia},{jb}): dynamical {} against static {}",
                dynamical.kernel[(ia, jb)],
                static_kernel[(ia, jb)]
            );
        }
    }
}

/// The derivative must be the numerical derivative of the kernel.
#[test]
fn the_derivative_matches_a_finite_difference() {
    let window = window();
    let excitations = vec![0.3, 0.7, 1.1, 1.5, 2.0, 2.6];
    let rho = density(excitations.len());
    let energies = quasiparticle();
    let frequency = 0.25;
    let step = 1.0e-6;

    let centre =
        dynamical_kernel(&rho, &excitations, &energies, &window, frequency, 0.0).unwrap();
    let forward =
        dynamical_kernel(&rho, &excitations, &energies, &window, frequency + step, 0.0).unwrap();
    let backward =
        dynamical_kernel(&rho, &excitations, &energies, &window, frequency - step, 0.0).unwrap();

    for ia in 0..6 {
        for jb in 0..6 {
            let numerical =
                (forward.kernel[(ia, jb)] - backward.kernel[(ia, jb)]) / (2.0 * step);
            assert!(
                (centre.derivative[(ia, jb)] - numerical).abs() < 1.0e-4,
                "({ia},{jb}): analytic {} against finite difference {numerical}",
                centre.derivative[(ia, jb)]
            );
        }
    }
}

/// The two poles couple *across* the pair: swapping which occupied index
/// pairs with which virtual changes the kernel. A kernel written with
/// `e_a - e_i` instead would be symmetric under that swap and this fails.
#[test]
fn the_poles_couple_the_bra_and_ket_indices() {
    let window = window();
    let excitations = vec![0.3, 0.7, 1.1, 1.5, 2.0, 2.6];
    let rho = density(excitations.len());
    let energies = quasiparticle();
    let kernel = dynamical_kernel(&rho, &excitations, &energies, &window, 0.25, 0.0)
        .unwrap()
        .kernel;

    // Pair (i=0,a=0) against (j=1,b=2) versus (i=0,a=2) against (j=1,b=0):
    // the same orbitals, redistributed between bra and ket.
    let virtuals = 3;
    let left = kernel[(0 * virtuals, 1 * virtuals + 2)];
    let right = kernel[(0 * virtuals + 2, 1 * virtuals)];
    assert!(
        (left - right).abs() > 1.0e-8,
        "the kernel did not distinguish which orbital sits in the bra: {left} against {right}"
    );
}

/// With no screening there is nothing to be dynamical about, so every root
/// keeps its static energy and `Z` is exactly one.
#[test]
fn vanishing_screening_leaves_the_static_energies_untouched() {
    let window = window();
    let excitations = vec![0.3, 0.7, 1.1, 1.5, 2.0, 2.6];
    let rho = Array3::<f64>::zeros((5, 5, excitations.len()));
    let amplitudes = Array2::<f64>::eye(6);
    let static_energies = vec![0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    let static_kernel = Array2::<f64>::zeros((6, 6));

    let corrections = dynamical_corrections(
        &amplitudes,
        &static_energies,
        &static_kernel,
        &rho,
        &excitations,
        &quasiparticle(),
        &window,
        0.0,
        6,
    )
    .unwrap();

    for (root, correction) in corrections.iter().enumerate() {
        assert!(correction.shift.abs() < 1.0e-14, "root {root} moved");
        assert!((correction.renormalisation - 1.0).abs() < 1.0e-14);
        assert!((correction.corrected_energy - static_energies[root]).abs() < 1.0e-14);
    }
}

#[test]
fn mismatched_inputs_are_rejected() {
    let window = window();
    let excitations = vec![0.3, 0.7];
    assert!(dynamical_kernel(
        &Array3::zeros((4, 4, 2)),
        &excitations,
        &quasiparticle(),
        &window,
        0.2,
        0.0
    )
    .is_err());
    assert!(dynamical_kernel(
        &density(2),
        &excitations,
        &[0.1, 0.2],
        &window,
        0.2,
        0.0
    )
    .is_err());
    assert!(dynamical_kernel(
        &density(2),
        &excitations,
        &quasiparticle(),
        &window,
        0.2,
        -1.0
    )
    .is_err());
}
