//! The emission driver, on model surfaces whose spectroscopy is known.
//!
//! Two displaced harmonic surfaces have every quantity the driver reports in
//! closed form: the vertical energies, the adiabatic energy, the zero-point
//! energies, the Stokes shift and both reorganisation energies. Driving the
//! whole six-stage workflow with analytic gradients therefore checks the
//! *orchestration* -- which gradient is evaluated at which geometry, and which
//! mode set each is paired with -- rather than the electronic structure, and
//! orchestration is exactly what this file adds over `emission_spectrum`.

use super::emission_driver::{
    emission_study, EmissionStudyOptions, ExcitedPoint, SurfaceEvaluators,
};
use super::emission_spectrum::BandOptions;
use crate::normalmode::excited_state_frequencies::ThermochemistryConditions;

const CM1_TO_AU: f64 = 4.556_335_252_913_159e-6;

/// A diatomic, so there is one vibration and the algebra stays writable.
const MASSES: [f64; 2] = [1.0, 1.0];
/// Equilibrium separations of the two surfaces, in bohr along z.
const GROUND_BOND: f64 = 2.0;
const EXCITED_BOND: f64 = 2.3;

/// Harmonic force constants, chosen unequal so that the two reorganisation
/// energies differ and a swapped pairing would be visible.
const GROUND_K: f64 = 0.36;
const EXCITED_K: f64 = 0.20;
/// The adiabatic gap: excited minimum above ground minimum.
const ADIABATIC: f64 = 0.28;

fn geometry(bond: f64) -> Vec<f64> {
    vec![0.0, 0.0, 0.0, 0.0, 0.0, bond]
}

/// `E = (k/2)(r - r0)^2 + offset`, with the gradient along z on both atoms.
fn harmonic(coordinates: &[f64], k: f64, r0: f64, offset: f64) -> (f64, Vec<f64>) {
    let r = coordinates[5] - coordinates[2];
    let displacement = r - r0;
    let energy = offset + 0.5 * k * displacement * displacement;
    let force = k * displacement;
    // dE/dz2 = +k dr, dE/dz1 = -k dr; translationally invariant by
    // construction, which the Eckart projection depends on.
    (energy, vec![0.0, 0.0, -force, 0.0, 0.0, force])
}

fn evaluators<'a>() -> SurfaceEvaluators<'a> {
    SurfaceEvaluators {
        ground: Box::new(|coordinates: &[f64]| {
            Ok(harmonic(coordinates, GROUND_K, GROUND_BOND, 0.0))
        }),
        excited: Box::new(|coordinates: &[f64]| {
            let (total, gradient) = harmonic(coordinates, EXCITED_K, EXCITED_BOND, ADIABATIC);
            let (ground, _) = harmonic(coordinates, GROUND_K, GROUND_BOND, 0.0);
            Ok(ExcitedPoint {
                total_energy: total,
                gradient,
                excitation_energy: total - ground,
            })
        }),
    }
}

fn options() -> EmissionStudyOptions {
    EmissionStudyOptions {
        hessian_step_bohr: 1.0e-3,
        skip_zero_point: false,
        conditions: ThermochemistryConditions::default(),
        bands: BandOptions {
            resolution_cm1: 20.0,
            maximum_quanta: 14,
        },
        verbosity: 0,
        hessian_assembly: Default::default(),
    }
}

/// The four energies come out as the model defines them.
///
/// Every one is known in advance from the two parabolas:
///
/// ```text
/// adiabatic          = offset
/// vertical absorption = offset + (k_exc/2)(r_gnd - r_exc)^2
/// vertical emission   = offset - (k_gnd/2)(r_exc - r_gnd)^2
/// ```
///
/// The two differ because the force constants differ, which is the whole point
/// of computing both reorganisation energies rather than assuming one.
#[test]
fn the_four_energies_match_the_model() {
    let delta = EXCITED_BOND - GROUND_BOND;
    let expected_absorption = ADIABATIC + 0.5 * EXCITED_K * delta * delta;
    let expected_emission = ADIABATIC - 0.5 * GROUND_K * delta * delta;

    let study = emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &MASSES,
        evaluators(),
        options(),
    )
    .unwrap();

    println!(
        "vertical absorption {:.8} (model {expected_absorption:.8})",
        study.spectra.vertical_absorption
    );
    println!(
        "vertical emission   {:.8} (model {expected_emission:.8})",
        study.spectra.vertical_emission
    );
    println!("adiabatic           {:.8} (model {ADIABATIC:.8})", study.spectra.adiabatic_energy);

    assert!((study.spectra.vertical_absorption - expected_absorption).abs() < 1e-10);
    assert!((study.spectra.vertical_emission - expected_emission).abs() < 1e-10);
    assert!((study.spectra.adiabatic_energy - ADIABATIC).abs() < 1e-10);
    // The ordering that makes them different quantities.
    assert!(study.spectra.vertical_emission < study.spectra.adiabatic_energy);
    assert!(study.spectra.adiabatic_energy < study.spectra.vertical_absorption);
}

/// The Stokes shift equals the sum of the two reorganisation energies.
///
/// The shift comes from the *energies* the driver evaluated and the
/// reorganisation energies from the *gradients* it projected onto the two mode
/// sets. They are independent routes through the workflow, so their agreement
/// is what says the crossed pairing was done the right way round: swapping the
/// two gradients leaves the shift untouched and moves both reorganisation
/// energies.
#[test]
fn the_stokes_shift_equals_the_reorganisation_sum() {
    let study = emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &MASSES,
        evaluators(),
        options(),
    )
    .unwrap();
    let spectra = &study.spectra;

    println!(
        "Stokes {:.8}, lambda_exc {:.8} + lambda_gnd {:.8} = {:.8}",
        spectra.stokes_shift,
        spectra.excited_reorganisation,
        spectra.ground_reorganisation,
        spectra.reorganisation_sum()
    );
    assert!(
        (spectra.stokes_shift - spectra.reorganisation_sum()).abs() / spectra.stokes_shift < 1e-12,
        "the Stokes shift is the sum of the two reorganisation energies identically"
    );
    // The softer excited surface relaxes less for the same displacement, since
    // lambda = (k/2) dr^2. Getting the crossed pairing backwards would swap
    // these two.
    assert!(
        spectra.excited_reorganisation < spectra.ground_reorganisation,
        "the surface with the smaller force constant reorganises less: excited {} vs ground {}",
        spectra.excited_reorganisation,
        spectra.ground_reorganisation
    );
    assert!(
        spectra.mirror_symmetry() > 0.1,
        "unequal force constants must break the mirror image, got {}",
        spectra.mirror_symmetry()
    );
}

/// The 0-0 energy is the adiabatic energy plus the zero-point difference, and
/// the sign follows the force constants.
///
/// The excited surface here is the softer one, so its zero-point energy is
/// lower and the 0-0 band falls below the adiabatic energy -- the same
/// direction as a real molecule, where excitation weakens bonds.
#[test]
fn the_zero_zero_energy_carries_the_zero_point_difference() {
    let study = emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &MASSES,
        evaluators(),
        options(),
    )
    .unwrap();

    let zero_zero = study
        .spectra
        .zero_zero_energy
        .expect("frequencies were computed, so the 0-0 energy must be reported");
    println!(
        "0-0 {:.8}, adiabatic {:.8}, difference {:.8}",
        zero_zero,
        study.spectra.adiabatic_energy,
        zero_zero - study.spectra.adiabatic_energy
    );
    assert!(
        zero_zero < study.spectra.adiabatic_energy,
        "a softer excited surface lowers the zero-point energy, putting the 0-0 band below the \
         adiabatic energy"
    );
    // Both surfaces are genuine minima, so nothing should be imaginary.
    assert!(study.ground_imaginary.is_empty(), "{:?}", study.ground_imaginary);
    assert!(study.excited_imaginary.is_empty(), "{:?}", study.excited_imaginary);
    assert_eq!(study.both_are_minima(true), Some(true));
}

/// Skipping the frequency stages withholds the 0-0 energy rather than
/// inventing one, and leaves everything else intact.
#[test]
fn skipping_frequencies_withholds_only_the_zero_zero_energy() {
    let full = emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &MASSES,
        evaluators(),
        options(),
    )
    .unwrap();
    let quick = emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &MASSES,
        evaluators(),
        EmissionStudyOptions {
            skip_zero_point: true,
            ..options()
        },
    )
    .unwrap();

    assert!(quick.spectra.zero_zero_energy.is_none());
    assert!(full.spectra.zero_zero_energy.is_some());
    // Everything that does not need zero-point energies is unchanged.
    assert!((quick.spectra.stokes_shift - full.spectra.stokes_shift).abs() < 1e-12);
    assert!(
        (quick.spectra.vertical_absorption - full.spectra.vertical_absorption).abs() < 1e-12
    );
    assert!(
        (quick.spectra.excited_reorganisation - full.spectra.excited_reorganisation).abs() < 1e-12
    );
}

/// The excitation energies at the two geometries are reported, so a state
/// change during the workflow is visible rather than silent.
#[test]
fn the_excitation_energies_at_both_geometries_are_reported() {
    let study = emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &MASSES,
        evaluators(),
        options(),
    )
    .unwrap();

    assert!(
        (study.excitation_energies[0] - study.spectra.vertical_absorption).abs() < 1e-12,
        "the first is the vertical absorption"
    );
    assert!(
        (study.excitation_energies[1] - study.spectra.vertical_emission).abs() < 1e-12,
        "the second is the vertical emission"
    );
    assert!(
        study.excitation_energies[0] > study.excitation_energies[1],
        "the excitation energy must fall as the excited state relaxes"
    );
}

/// The band maxima land where the model puts them, in nanometres.
#[test]
fn the_bands_are_red_shifted_relative_to_each_other() {
    let study = emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &MASSES,
        evaluators(),
        options(),
    )
    .unwrap();

    let (absorption_nm, emission_nm) = study.spectra.maxima_nanometres();
    let (absorption_nm, emission_nm) = (absorption_nm.unwrap(), emission_nm.unwrap());
    println!("absorption max {absorption_nm:.1} nm, emission max {emission_nm:.1} nm");
    assert!(
        emission_nm > absorption_nm,
        "emission must sit at longer wavelength than absorption"
    );
    let shift_cm1 = study.spectra.stokes_shift_cm1();
    println!("Stokes shift {shift_cm1:.0} cm-1");
    assert!(shift_cm1 > 0.0);
}

/// Inconsistent input is refused before any gradient is spent.
#[test]
fn mismatched_geometries_are_refused() {
    assert!(emission_study(
        geometry(GROUND_BOND),
        vec![0.0; 9],
        &MASSES,
        evaluators(),
        options(),
    )
    .is_err());
    assert!(emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &[1.0, 1.0, 1.0],
        evaluators(),
        options(),
    )
    .is_err());
}

/// A single mode's reorganisation energy matches its closed form.
///
/// For one vibration, `lambda = g^2 / (2 w^2)` with `g` the projected
/// gradient. Because the model's excited surface is a displaced parabola of
/// force constant `k_exc`, the excited reorganisation energy must come out as
/// `(k_exc/2) dr^2` -- computed here through the entirely different route of
/// projecting a gradient onto a numerically determined normal mode.
#[test]
fn the_reorganisation_energy_matches_its_closed_form() {
    let delta = EXCITED_BOND - GROUND_BOND;
    let expected_excited = 0.5 * EXCITED_K * delta * delta;
    let expected_ground = 0.5 * GROUND_K * delta * delta;

    let study = emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &MASSES,
        evaluators(),
        options(),
    )
    .unwrap();

    println!(
        "exact:    lambda_exc {:.8} (model {expected_excited:.8}), lambda_gnd {:.8} (model {expected_ground:.8})",
        study.spectra.excited_reorganisation, study.spectra.ground_reorganisation
    );
    println!(
        "harmonic: lambda_exc {:.8}, lambda_gnd {:.8}, discrepancy {:.3}",
        study.spectra.excited_reorganisation_harmonic,
        study.spectra.ground_reorganisation_harmonic,
        study.spectra.harmonic_discrepancy()
    );
    assert!(
        (study.spectra.excited_reorganisation - expected_excited).abs() / expected_excited < 1e-10,
        "the excited reorganisation energy comes from the energies and must be exact"
    );
    assert!(
        (study.spectra.ground_reorganisation - expected_ground).abs() / expected_ground < 1e-10,
        "the ground reorganisation energy comes from the energies and must be exact"
    );

    // The harmonic reconstruction carries the vertical-gradient approximation:
    // projecting the final state's gradient onto the initial state's modes
    // gives the final surface the initial surface's curvature. With force
    // constants deliberately unequal here, it must come out as
    // `k_final^2 dr^2 / (2 k_initial)` rather than `k_final dr^2 / 2`, and the
    // ratio of the two is `k_final / k_initial`.
    let expected_harmonic_excited = EXCITED_K * EXCITED_K * delta * delta / (2.0 * GROUND_K);
    let expected_harmonic_ground = GROUND_K * GROUND_K * delta * delta / (2.0 * EXCITED_K);
    assert!(
        (study.spectra.excited_reorganisation_harmonic - expected_harmonic_excited).abs()
            / expected_harmonic_excited
            < 1e-4,
        "the harmonic excited reorganisation should be {expected_harmonic_excited}, got {}",
        study.spectra.excited_reorganisation_harmonic
    );
    assert!(
        (study.spectra.ground_reorganisation_harmonic - expected_harmonic_ground).abs()
            / expected_harmonic_ground
            < 1e-4,
        "the harmonic ground reorganisation should be {expected_harmonic_ground}, got {}",
        study.spectra.ground_reorganisation_harmonic
    );
    // And the diagnostic must notice: these surfaces differ by nearly a factor
    // of two in curvature, so the approximation is visibly wrong here.
    assert!(
        study.spectra.harmonic_discrepancy() > 0.1,
        "unequal curvatures must show up in the harmonic discrepancy, got {}",
        study.spectra.harmonic_discrepancy()
    );
    let _ = CM1_TO_AU;
}

/// Supplying either force constant must remove displacements only from that
/// surface. Each gradient is still needed at the two original geometries.
#[test]
fn analytical_and_numerical_hessians_can_be_mixed_per_surface() {
    use super::emission_driver::{emission_study_with_hessians, EmissionHessians};
    use std::cell::Cell;

    let curvature = |k: f64| {
        let mut h = ndarray::Array2::zeros((6, 6));
        h[[2, 2]] = k;
        h[[5, 5]] = k;
        h[[2, 5]] = -k;
        h[[5, 2]] = -k;
        h
    };
    let reference = emission_study(
        geometry(GROUND_BOND),
        geometry(EXCITED_BOND),
        &MASSES,
        evaluators(),
        options(),
    )
    .unwrap();
    let origin = reference.spectra.zero_zero_energy.unwrap();

    for (ground, excited) in [(true, false), (false, true), (true, true)] {
        let lower = Cell::new(0);
        let upper = Cell::new(0);
        let mut model = evaluators();
        let counting = SurfaceEvaluators {
            ground: Box::new(|x| {
                lower.set(lower.get() + 1);
                (model.ground)(x)
            }),
            excited: Box::new(|x| {
                upper.set(upper.get() + 1);
                (model.excited)(x)
            }),
        };
        let study = emission_study_with_hessians(
            geometry(GROUND_BOND),
            geometry(EXCITED_BOND),
            &MASSES,
            counting,
            options(),
            EmissionHessians {
                ground: ground.then(|| curvature(GROUND_K)),
                excited: excited.then(|| curvature(EXCITED_K)),
            },
        )
        .unwrap();
        assert_eq!(lower.get() == 2, ground);
        assert_eq!(upper.get() == 2, excited);
        assert!((study.spectra.zero_zero_energy.unwrap() - origin).abs() < 1e-10);
        assert_eq!(study.both_are_minima(true), Some(true));
    }
}
