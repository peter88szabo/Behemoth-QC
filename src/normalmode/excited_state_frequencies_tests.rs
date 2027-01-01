//! The excited-state frequency wrapper, on analytic surfaces.
//!
//! The wrapper takes a gradient callback, so it can be exercised without any
//! electronic structure at all: a quadratic model potential has an exactly
//! known Hessian, and a finite difference of its exactly linear gradient
//! returns that Hessian to machine precision. What is being tested is the
//! wiring -- units, mode classification, zero-point energy, the diagnostics --
//! and a model potential tests all of it without hiding behind convergence
//! thresholds.

use ndarray::Array2;

use super::excited_state_frequencies::{
    excited_state_frequencies, ThermochemistryConditions,
};

/// Three atoms in a bent arrangement, roughly water-shaped and non-linear.
const COORDS: [f64; 9] = [
    0.0, 0.0, 0.2217, //
    0.0, 1.4309, -0.8867, //
    0.0, -1.4309, -0.8867,
];
const MASSES: [f64; 3] = [15.9949, 1.00783, 1.00783];

/// A harmonic potential built from three springs along the three atom pairs,
/// which is translationally and rotationally invariant by construction.
///
/// Invariance matters: an arbitrary symmetric matrix would give six spurious
/// non-zero "translation and rotation" frequencies and the Eckart projection
/// would have real work to do, muddying what the test measures. Springs
/// between atom pairs depend only on interatomic distances, so the exact
/// Hessian has six zero eigenvalues and the residual diagnostic should come
/// back at essentially zero.
fn spring_hessian(coords: &[f64], constants: [f64; 3]) -> Array2<f64> {
    let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
    let mut hessian = Array2::<f64>::zeros((9, 9));
    for (&(a, b), k) in pairs.iter().zip(constants) {
        // For a spring k/2 (|r_a - r_b| - r0)^2 at its own equilibrium, the
        // Hessian is k uu^T on the diagonal blocks and -k uu^T off them, with
        // u the unit vector along the bond.
        let mut u = [0.0f64; 3];
        for axis in 0..3 {
            u[axis] = coords[3 * a + axis] - coords[3 * b + axis];
        }
        let norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        for value in &mut u {
            *value /= norm;
        }
        for i in 0..3 {
            for j in 0..3 {
                let block = k * u[i] * u[j];
                hessian[(3 * a + i, 3 * a + j)] += block;
                hessian[(3 * b + i, 3 * b + j)] += block;
                hessian[(3 * a + i, 3 * b + j)] -= block;
                hessian[(3 * b + i, 3 * a + j)] -= block;
            }
        }
    }
    hessian
}

/// The gradient of that harmonic potential about `COORDS`, which is linear and
/// therefore exactly differentiated by a central difference.
fn harmonic_gradient(hessian: Array2<f64>) -> impl FnMut(&[f64]) -> anyhow::Result<Vec<f64>> {
    move |displaced: &[f64]| {
        let step: Vec<f64> = (0..9).map(|i| displaced[i] - COORDS[i]).collect();
        Ok((0..9)
            .map(|i| (0..9).map(|j| hessian[(i, j)] * step[j]).sum())
            .collect())
    }
}

/// The wrapper must recover the Hessian it was implicitly given, and with it
/// three real vibrations and six near-zero translations and rotations.
#[test]
fn a_harmonic_surface_returns_its_own_hessian_and_three_vibrations() {
    let exact = spring_hessian(&COORDS, [0.5, 0.5, 0.1]);
    let result = excited_state_frequencies(
        &COORDS,
        &MASSES,
        1.0e-3,
        ThermochemistryConditions::default(),
        0,
        harmonic_gradient(exact.clone()),
    )
    .unwrap();

    for i in 0..9 {
        for j in 0..9 {
            assert!(
                (result.hessian[(i, j)] - exact[(i, j)]).abs() < 1e-9,
                "Hessian ({i},{j}): {} vs exact {}",
                result.hessian[(i, j)],
                exact[(i, j)]
            );
        }
    }
    assert_eq!(
        result.frequencies_cm1.len(),
        3,
        "three atoms, non-linear: three vibrations, got {:?}",
        result.frequencies_cm1
    );
    assert!(result.is_minimum(), "a positive-definite surface has no imaginary modes");
    let worst_residual = result
        .residual_translation_rotation_cm1
        .iter()
        .fold(0.0f64, |worst, value| worst.max(value.abs()));
    assert!(
        worst_residual < 1.0,
        "translations and rotations of an exact Hessian must vanish; worst is {worst_residual} cm^-1"
    );
}

/// The zero-point energy is half the sum of the vibrational quanta.
///
/// This is the definition, and checking it against the frequencies the same
/// call returned ties the thermochemistry to the modes: a unit slip anywhere
/// between the Hessian and `eval_thermo` breaks it.
#[test]
fn the_zero_point_energy_is_half_the_sum_of_the_quanta() {
    const CM1_TO_HARTREE: f64 = 4.556_335_252_913_159e-6;
    let result = excited_state_frequencies(
        &COORDS,
        &MASSES,
        1.0e-3,
        ThermochemistryConditions::default(),
        0,
        harmonic_gradient(spring_hessian(&COORDS, [0.6, 0.6, 0.15])),
    )
    .unwrap();

    let expected: f64 =
        0.5 * result.frequencies_cm1.iter().sum::<f64>() * CM1_TO_HARTREE;
    assert!(
        (result.zero_point_energy - expected).abs() < 1e-9,
        "ZPE {} hartree, half the quanta is {expected}",
        result.zero_point_energy
    );
    assert!(
        (result.thermochemistry.zpe - result.zero_point_energy).abs() < 1e-15,
        "the reported ZPE must be the thermochemistry's own"
    );
}

/// A surface with one negative curvature is a transition state, and the
/// wrapper must report it as such rather than hiding the mode.
///
/// This is the check an excited-state optimisation actually depends on: the
/// gradient vanishes at a saddle point exactly as it does at a minimum, so
/// only the frequencies tell them apart.
#[test]
fn a_negative_curvature_is_reported_as_an_imaginary_frequency() {
    // A negative force constant on the weak angle-like spring tips one mode
    // over without disturbing the other two.
    let hessian = spring_hessian(&COORDS, [0.5, 0.5, -0.05]);
    let result = excited_state_frequencies(
        &COORDS,
        &MASSES,
        1.0e-3,
        ThermochemistryConditions::default(),
        0,
        harmonic_gradient(hessian),
    )
    .unwrap();

    assert!(
        !result.is_minimum(),
        "a surface with negative curvature is not a minimum"
    );
    assert_eq!(
        result.imaginary_cm1.len(),
        1,
        "exactly one imaginary mode, got {:?}",
        result.imaginary_cm1
    );
    assert!(
        result.imaginary_cm1[0] < 0.0,
        "an imaginary frequency is reported as negative, got {}",
        result.imaginary_cm1[0]
    );
    assert_eq!(
        result.frequencies_cm1.len(),
        2,
        "the remaining two vibrations stay real"
    );
}

/// The zero-point correction between two surfaces is their difference, which
/// is the quantity a 0-0 energy needs.
#[test]
fn the_zero_point_correction_is_the_difference_between_surfaces() {
    let ground = excited_state_frequencies(
        &COORDS,
        &MASSES,
        1.0e-3,
        ThermochemistryConditions::default(),
        0,
        harmonic_gradient(spring_hessian(&COORDS, [0.8, 0.8, 0.2])),
    )
    .unwrap();
    // Weaker springs: excitation usually loosens bonds, so the excited state's
    // zero-point energy should come out lower and the correction negative.
    let excited = excited_state_frequencies(
        &COORDS,
        &MASSES,
        1.0e-3,
        ThermochemistryConditions::default(),
        0,
        harmonic_gradient(spring_hessian(&COORDS, [0.4, 0.4, 0.1])),
    )
    .unwrap();

    let correction = excited.zero_point_correction_to(&ground);
    assert!(
        (correction - (excited.zero_point_energy - ground.zero_point_energy)).abs() < 1e-15
    );
    assert!(
        correction < 0.0,
        "looser springs must lower the zero-point energy, got {correction}"
    );
}

/// Inconsistent input is refused before `6N` expensive gradients are spent on
/// it.
#[test]
fn inconsistent_input_is_refused() {
    let gradient = |_: &[f64]| Ok(vec![0.0; 9]);
    // Four masses for three atoms' worth of coordinates.
    assert!(excited_state_frequencies(
        &COORDS,
        &[1.0, 1.0, 1.0, 1.0],
        1.0e-3,
        ThermochemistryConditions::default(),
        0,
        gradient,
    )
    .is_err());
    // A non-positive step.
    assert!(excited_state_frequencies(
        &COORDS,
        &MASSES,
        0.0,
        ThermochemistryConditions::default(),
        0,
        |_: &[f64]| Ok(vec![0.0; 9]),
    )
    .is_err());
    // A temperature that no partition function accepts.
    assert!(excited_state_frequencies(
        &COORDS,
        &MASSES,
        1.0e-3,
        ThermochemistryConditions {
            temperature_kelvin: 0.0,
            ..ThermochemistryConditions::default()
        },
        0,
        |_: &[f64]| Ok(vec![0.0; 9]),
    )
    .is_err());
}
