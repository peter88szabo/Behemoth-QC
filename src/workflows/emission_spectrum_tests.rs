//! The absorption/emission assembly, on constructed surfaces.
//!
//! The arithmetic is checkable exactly: with displaced harmonic surfaces whose
//! displacement and frequencies are chosen, every energy in the output has a
//! closed form. These tests fix the two pairings -- which gradient goes with
//! which modes -- which is the part that produces a plausible but wrong
//! spectrum when reversed.

use ndarray::Array2;

use super::emission_spectrum::{format_spectra, vibronic_spectra, BandOptions, SpectrumInput};

const CM1_TO_AU: f64 = 4.556_335_252_913_159e-6;
const AMU_TO_ELECTRON_MASS: f64 = 1_822.888_486_209;

/// Two atoms, so there is one vibration along `z` after translations and
/// rotations are removed. Masses are equal, which makes the mass-weighted
/// algebra easy to write down by hand.
const MASS_AMU: f64 = 1.0;

/// A single mass-weighted vibration along the bond, normalised so
/// `sum_i m_i L_ik^2 = 1`.
///
/// For two equal masses moving oppositely along `z`, `L = (0,0,a,0,0,-a)` with
/// `2 m a^2 = 1`, so `a = 1/sqrt(2 m)` in electron-mass units.
fn stretch_mode() -> Array2<f64> {
    let m = MASS_AMU * AMU_TO_ELECTRON_MASS;
    let a = 1.0 / (2.0 * m).sqrt();
    let mut modes = Array2::<f64>::zeros((6, 1));
    modes[(2, 0)] = a;
    modes[(5, 0)] = -a;
    modes
}

/// The Cartesian gradient whose projection onto [`stretch_mode`] is exactly
/// `g`, in atomic units.
///
/// Projection is `g_k = sum_i L_ik g_i`, so putting `g/(2a)` on each of the
/// two moving coordinates with opposite signs gives `a*(g/2a) - a*(-g/2a) = g`.
fn gradient_with_projection(g: f64) -> Vec<f64> {
    let m = MASS_AMU * AMU_TO_ELECTRON_MASS;
    let a = 1.0 / (2.0 * m).sqrt();
    let component = g / (2.0 * a);
    vec![0.0, 0.0, component, 0.0, 0.0, -component]
}

struct Case {
    ground_modes: Array2<f64>,
    excited_modes: Array2<f64>,
    ground_frequencies: Vec<f64>,
    excited_frequencies: Vec<f64>,
    vibrations: Vec<usize>,
    masses: Vec<f64>,
    excited_gradient: Vec<f64>,
    ground_gradient: Vec<f64>,
    excited_projection: f64,
    ground_projection: f64,
}

/// A transition whose two surfaces have chosen frequencies and chosen
/// projected gradients, so every reorganisation energy is known in advance.
fn case(
    ground_frequency: f64,
    excited_frequency: f64,
    excited_gradient_projection: f64,
    ground_gradient_projection: f64,
) -> Case {
    Case {
        ground_modes: stretch_mode(),
        excited_modes: stretch_mode(),
        ground_frequencies: vec![ground_frequency],
        excited_frequencies: vec![excited_frequency],
        vibrations: vec![0],
        masses: vec![MASS_AMU, MASS_AMU],
        excited_gradient: gradient_with_projection(excited_gradient_projection),
        ground_gradient: gradient_with_projection(ground_gradient_projection),
        excited_projection: excited_gradient_projection,
        ground_projection: ground_gradient_projection,
    }
}

/// The reorganisation energy a single mode of frequency `w` and projected
/// gradient `g` carries, `lambda = g^2 / (2 w^2)` in atomic units.
///
/// Used to build vertical energies that are *consistent* with the gradients,
/// which matters: an arbitrary pair of vertical energies can put the 0-0 line
/// below zero, and the band is then meaningless through no fault of the code.
fn reorganisation(frequency_cm1: f64, projected_gradient: f64) -> f64 {
    let omega = frequency_cm1 * CM1_TO_AU;
    projected_gradient * projected_gradient / (2.0 * omega * omega)
}

impl Case {
    /// Vertical energies derived from this case's own gradients, so the four
    /// energies are mutually consistent by construction.
    fn consistent_input(&self, adiabatic: f64) -> SpectrumInput<'_> {
        let excited_lambda = reorganisation(self.ground_frequencies[0], self.excited_projection);
        let ground_lambda = reorganisation(self.excited_frequencies[0], self.ground_projection);
        self.input(
            adiabatic + excited_lambda,
            adiabatic - ground_lambda,
            adiabatic,
        )
    }

    fn input(
        &self,
        vertical_absorption: f64,
        vertical_emission: f64,
        adiabatic: f64,
    ) -> SpectrumInput<'_> {
        SpectrumInput {
            ground_modes: &self.ground_modes,
            ground_frequencies_cm1: &self.ground_frequencies,
            ground_vibrations: &self.vibrations,
            excited_modes: &self.excited_modes,
            excited_frequencies_cm1: &self.excited_frequencies,
            excited_vibrations: &self.vibrations,
            excited_gradient_at_ground: &self.excited_gradient,
            ground_gradient_at_excited: &self.ground_gradient,
            masses_amu: &self.masses,
            vertical_absorption,
            vertical_emission,
            adiabatic_energy: adiabatic,
            ground_zero_point: None,
            excited_zero_point: None,
        }
    }
}

/// The reorganisation energies come from the right gradient and the right
/// modes.
///
/// A single mode with frequency `w` and projected gradient `g` has
/// `delta = -g / w^{3/2}`, `S = delta^2/2` and `lambda = S w = g^2 / (2 w^2)`
/// in atomic units. Giving the two sides different frequencies *and* different
/// gradients means swapping the pairings changes the answer, so this test
/// fixes the pairing rather than merely the arithmetic.
#[test]
fn the_two_reorganisation_energies_use_their_own_surfaces() {
    const GROUND_FREQ: f64 = 1500.0;
    const EXCITED_FREQ: f64 = 1100.0;
    const EXCITED_G: f64 = 6.0e-4;
    const GROUND_G: f64 = 4.5e-4;

    let c = case(GROUND_FREQ, EXCITED_FREQ, EXCITED_G, GROUND_G);
    let spectra = vibronic_spectra(
        &c.consistent_input(0.26),
        BandOptions {
            resolution_cm1: 20.0,
            maximum_quanta: 10,
        },
    )
    .unwrap();

    // Absorption relaxes on the EXCITED surface, so it uses the excited
    // gradient with the GROUND modes -- the frequency is the ground one,
    // because that is the surface the modes came from.
    let expected_excited = EXCITED_G * EXCITED_G / (2.0 * (GROUND_FREQ * CM1_TO_AU).powi(2));
    // Emission relaxes on the GROUND surface: ground gradient, excited modes.
    let expected_ground = GROUND_G * GROUND_G / (2.0 * (EXCITED_FREQ * CM1_TO_AU).powi(2));

    println!(
        "excited lambda {:.6e} (expected {:.6e}), ground lambda {:.6e} (expected {:.6e})",
        spectra.excited_reorganisation,
        expected_excited,
        spectra.ground_reorganisation,
        expected_ground
    );
    assert!(
        (spectra.excited_reorganisation - expected_excited).abs() / expected_excited < 1e-6,
        "excited reorganisation {} vs {expected_excited}",
        spectra.excited_reorganisation
    );
    assert!(
        (spectra.ground_reorganisation - expected_ground).abs() / expected_ground < 1e-6,
        "ground reorganisation {} vs {expected_ground}",
        spectra.ground_reorganisation
    );
    assert!(
        (spectra.excited_reorganisation - spectra.ground_reorganisation).abs() > 1e-12,
        "the test is only meaningful if the two sides differ"
    );
}

/// Equal surfaces give equal reorganisation energies and a perfect mirror
/// image.
///
/// This is the condition the single-surface model assumes, and the one under
/// which `Stokes = 2 lambda` holds. Checking it here ties the two models
/// together: the general assembly must reduce to the simple one exactly when
/// its assumption is satisfied.
#[test]
fn identical_surfaces_are_perfect_mirror_images() {
    const FREQ: f64 = 1200.0;
    const G: f64 = 5.5e-4;
    let c = case(FREQ, FREQ, G, G);
    let lambda = reorganisation(FREQ, G);
    let adiabatic = 0.25;
    let spectra = vibronic_spectra(&c.consistent_input(adiabatic), BandOptions::default()).unwrap();

    assert!(
        spectra.mirror_symmetry() < 1e-12,
        "identical surfaces must mirror exactly, got {}",
        spectra.mirror_symmetry()
    );
    // The Stokes shift, which came from the supplied vertical energies, must
    // equal the sum of the two reorganisation energies, which came from the
    // gradients. The two routes are independent.
    println!(
        "Stokes {:.8e}, sum of reorganisations {:.8e}, 2 lambda {:.8e}",
        spectra.stokes_shift,
        spectra.reorganisation_sum(),
        2.0 * lambda
    );
    assert!(
        (spectra.stokes_shift - spectra.reorganisation_sum()).abs() / spectra.stokes_shift < 1e-9,
        "the Stokes shift should equal the sum of the reorganisation energies"
    );
    assert!(
        (spectra.reorganisation_sum() - 2.0 * lambda).abs() / (2.0 * lambda) < 1e-9,
        "for equal surfaces the sum is exactly 2 lambda"
    );
}

/// A stiffer excited surface breaks the mirror image, and the measure says so.
#[test]
fn differing_curvature_breaks_the_mirror_image() {
    let symmetric = case(1200.0, 1200.0, 5.5e-4, 5.5e-4);
    let asymmetric = case(1200.0, 600.0, 5.5e-4, 5.5e-4);
    let options = BandOptions::default();

    let a = vibronic_spectra(&symmetric.consistent_input(0.25), options).unwrap();
    let b = vibronic_spectra(&asymmetric.consistent_input(0.25), options).unwrap();

    println!(
        "mirror symmetry: equal surfaces {:.3}, halved excited frequency {:.3}",
        a.mirror_symmetry(),
        b.mirror_symmetry()
    );
    assert!(a.mirror_symmetry() < 1e-12);
    // Halving the excited frequency quadruples that side's reorganisation
    // energy, so the asymmetry is large and unmistakable.
    assert!(
        b.mirror_symmetry() > 0.5,
        "a fourfold difference in reorganisation energy should show clearly, got {}",
        b.mirror_symmetry()
    );
}

/// The 0-0 energy is the adiabatic energy plus the zero-point difference, and
/// is withheld rather than guessed when the zero-point energies are missing.
#[test]
fn the_zero_zero_energy_needs_both_zero_point_energies() {
    let c = case(1400.0, 1000.0, 5.0e-4, 5.0e-4);
    let mut input = c.consistent_input(0.26);
    assert!(
        vibronic_spectra(&input, BandOptions::default())
            .unwrap()
            .zero_zero_energy
            .is_none(),
        "without zero-point energies the 0-0 energy must not be invented"
    );

    // Excitation lowers the zero-point energy here, as it usually does.
    input.ground_zero_point = Some(0.0100);
    input.excited_zero_point = Some(0.0085);
    let spectra = vibronic_spectra(&input, BandOptions::default()).unwrap();
    let expected = 0.26 + 0.0085 - 0.0100;
    let found = spectra.zero_zero_energy.unwrap();
    for band in [&spectra.absorption, &spectra.emission] {
        assert!((band.profile[0].0 - expected).abs() < 1e-14);
        assert_eq!(band.zero_zero_energy, found);
    }
    assert_eq!(spectra.emission.vertical_energy, input.vertical_emission);
    assert_eq!(spectra.absorption.vertical_energy, input.vertical_absorption);
    assert!(
        (found - expected).abs() < 1e-15,
        "0-0 energy {found}, expected {expected}"
    );
    assert!(
        found < spectra.adiabatic_energy,
        "a lower excited-state zero-point energy must put the 0-0 band below the adiabatic energy"
    );
}

/// The emission band lies below the absorption band, and both are normalised.
#[test]
fn emission_lies_below_absorption() {
    let c = case(1300.0, 1150.0, 6.0e-4, 5.0e-4);
    let spectra = vibronic_spectra(&c.consistent_input(0.28), BandOptions::default()).unwrap();

    let absorption_mean = spectra.absorption.mean_energy();
    let emission_mean = spectra.emission.mean_energy();
    println!("absorption mean {absorption_mean:.6}, emission mean {emission_mean:.6}");
    assert!(
        emission_mean < absorption_mean,
        "emission must be red-shifted relative to absorption"
    );
    // Each band carries its own vertical energy as its first moment.
    assert!((absorption_mean - spectra.vertical_absorption).abs() < 1e-6);
    assert!((emission_mean - spectra.vertical_emission).abs() < 1e-6);

    for band in [&spectra.absorption, &spectra.emission] {
        let total: f64 = band.profile.iter().map(|(_, i)| i).sum();
        assert!((total - 1.0).abs() < 1e-9, "band not normalised: {total}");
    }
}

/// Energies in an impossible order are refused rather than producing a
/// negative Stokes shift or a band below zero.
#[test]
fn inconsistent_energies_are_refused() {
    let c = case(1200.0, 1200.0, 5.0e-4, 5.0e-4);
    // Vertical absorption below the adiabatic energy.
    assert!(vibronic_spectra(&c.input(0.20, 0.18, 0.25), BandOptions::default()).is_err());
    // Adiabatic below the vertical emission.
    assert!(vibronic_spectra(&c.input(0.30, 0.28, 0.25), BandOptions::default()).is_err());
    // A negative emission energy.
    assert!(vibronic_spectra(&c.input(0.30, -0.01, 0.20), BandOptions::default()).is_err());
}

/// The report names every quantity and its unit, so a reader cannot mistake a
/// vertical energy for a 0-0 energy.
#[test]
fn the_report_distinguishes_the_four_energies() {
    let c = case(1400.0, 1200.0, 5.5e-4, 4.5e-4);
    let mut input = c.consistent_input(0.28);
    input.ground_zero_point = Some(0.011);
    input.excited_zero_point = Some(0.0095);
    let spectra = vibronic_spectra(&input, BandOptions::default()).unwrap();
    let text = format_spectra(&spectra);
    println!("{text}");

    for expected in [
        "Vertical absorption",
        "Vertical emission",
        "Adiabatic",
        "0-0 energy",
        "Stokes shift",
        "Reorganisation",
        "Mirror symmetry",
    ] {
        assert!(text.contains(expected), "the report should mention {expected}");
    }
    assert!(
        text.contains("eV"),
        "energies must carry their unit in the report"
    );
}
