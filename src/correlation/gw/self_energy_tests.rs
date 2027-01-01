//! The self-energy is a sum of simple terms, so the risk is not the algebra
//! but the bookkeeping: which index of `rho` is the orbital and which is the
//! summed-over one, which sign the virtual denominator carries, and whether
//! the derivative is really the derivative of the value.
//!
//! Each test isolates one of those. The single-pole test in particular plants
//! a decoy in the transposed position, so a `rho(i,p,m)` read cannot pass.

use ndarray::Array3;

use super::excitation_density::excitation_density;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::screening::{direct_rpa_screening, ScreeningOptions};
use super::self_energy::{
    FrequencyDependentSelfEnergy, SpectralSelfEnergy, DEFAULT_BROADENING,
};
use super::test_fixtures::{
    all_electron_window, orbital_energies, packed_eris_scaled, reference, OCCUPIED,
};

const WEAK: f64 = 0.02;

/// A realistic `(Om, rho)` pair, built the way the driver will build it.
fn spectral_data(window: &OrbitalWindow) -> (Vec<f64>, Array3<f64>) {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let screening = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        window,
        0,
        &ScreeningOptions::default(),
    )
    .unwrap();
    let density = excitation_density(&integrals, window, &screening.x_plus_y, 0).unwrap();
    (screening.excitations, density)
}

/// One pole, one orbital pair, one closed-form answer.
///
/// `rho(p,i,m)` is set to `r` and its transpose `rho(i,p,m)` to a decoy large
/// enough that reading the wrong one cannot round to the right answer.
#[test]
fn a_single_pole_reproduces_the_closed_form_self_energy() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let orbitals = window.active_orbital_count();

    let excitations = vec![0.35, 0.90];
    let mut density = Array3::<f64>::zeros((orbitals, orbitals, excitations.len()));
    let p = 3usize; // a virtual orbital
    let i = 1usize; // an occupied one
    let amplitude = 0.27;
    density[(p, i, 0)] = amplitude;
    density[(i, p, 0)] = 17.0; // decoy: only a transposed read would see it

    let broadening = 0.05;
    let self_energy =
        SpectralSelfEnergy::new(&energies, &window, &excitations, &density, broadening).unwrap();

    let frequency = 0.12;
    let gap = frequency - energies[i] + excitations[0];
    let expected =
        2.0 * amplitude * amplitude * gap / (gap * gap + broadening * broadening);
    let found = self_energy.correlation(p, frequency);
    assert!(
        (found - expected).abs() < 1.0e-12,
        "the one-pole self-energy is {found} but the closed form gives {expected}"
    );
}

/// The virtual branch carries `-Om`, the occupied branch `+Om`.
///
/// Flipping that sign is invisible in any single evaluation but moves every
/// unoccupied quasiparticle energy, so it gets its own test.
#[test]
fn the_virtual_branch_subtracts_the_excitation_energy() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let orbitals = window.active_orbital_count();

    let excitations = vec![0.35];
    let mut density = Array3::<f64>::zeros((orbitals, orbitals, 1));
    let p = 0usize; // an occupied orbital
    let a = OCCUPIED + 2; // a virtual one, in local indices
    let amplitude = 0.31;
    density[(p, a, 0)] = amplitude;

    let broadening = 0.05;
    let self_energy =
        SpectralSelfEnergy::new(&energies, &window, &excitations, &density, broadening).unwrap();

    let frequency = -0.4;
    let gap = frequency - energies[a] - excitations[0];
    let expected =
        2.0 * amplitude * amplitude * gap / (gap * gap + broadening * broadening);
    let found = self_energy.correlation(p, frequency);
    assert!(
        (found - expected).abs() < 1.0e-12,
        "the virtual branch gives {found}, expected {expected}; a sign flip on Om would give {}",
        {
            let flipped = frequency - energies[a] + excitations[0];
            2.0 * amplitude * amplitude * flipped
                / (flipped * flipped + broadening * broadening)
        }
    );
}

/// The analytic derivative against a central difference of the value.
#[test]
fn the_derivative_is_the_derivative_of_the_self_energy() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let (excitations, density) = spectral_data(&window);
    let broadening = 0.1;
    let self_energy =
        SpectralSelfEnergy::new(&energies, &window, &excitations, &density, broadening).unwrap();

    let step = 1.0e-5;
    for orbital in 0..window.active_orbital_count() {
        let frequency = energies[orbital];
        let analytic = self_energy.correlation_derivative(orbital, frequency);
        let numeric = (self_energy.correlation(orbital, frequency + step)
            - self_energy.correlation(orbital, frequency - step))
            / (2.0 * step);
        assert!(
            (analytic - numeric).abs() < 1.0e-6,
            "orbital {orbital}: analytic dSig/dw is {analytic} but the finite difference gives \
             {numeric}"
        );
    }
}

/// The bulk routine must agree with the pointwise one it is supposed to
/// summarise -- they are separate loops and could drift apart.
#[test]
fn the_diagonal_evaluates_the_self_energy_at_each_orbital_energy() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let (excitations, density) = spectral_data(&window);
    let self_energy =
        SpectralSelfEnergy::new(&energies, &window, &excitations, &density, 0.1).unwrap();
    let diagonal = self_energy.diagonal().unwrap();

    assert_eq!(diagonal.correlation.len(), window.active_orbital_count());
    for orbital in 0..window.active_orbital_count() {
        let pointwise = self_energy.correlation(orbital, energies[orbital]);
        assert!(
            (diagonal.correlation[orbital] - pointwise).abs() < 1.0e-12,
            "orbital {orbital}: the diagonal holds {} but a pointwise evaluation gives {pointwise}",
            diagonal.correlation[orbital]
        );
        let derivative = self_energy.correlation_derivative(orbital, energies[orbital]);
        let expected = 1.0 / (1.0 - derivative);
        assert!(
            (diagonal.renormalisation[orbital] - expected).abs() < 1.0e-12,
            "orbital {orbital}: Z is {} but 1/(1-dSig/dw) is {expected}",
            diagonal.renormalisation[orbital]
        );
    }
}

#[test]
fn a_vanishing_excitation_density_leaves_the_orbital_energies_untouched() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let orbitals = window.active_orbital_count();
    let excitations = vec![0.4, 0.7, 1.1];
    let density = Array3::<f64>::zeros((orbitals, orbitals, excitations.len()));
    let self_energy = SpectralSelfEnergy::new(
        &energies,
        &window,
        &excitations,
        &density,
        DEFAULT_BROADENING,
    )
    .unwrap();
    let diagonal = self_energy.diagonal().unwrap();

    for orbital in 0..orbitals {
        assert!(diagonal.correlation[orbital].abs() < 1.0e-14);
        assert!((diagonal.renormalisation[orbital] - 1.0).abs() < 1.0e-14);
    }
    assert!(diagonal.galitskii_migdal.abs() < 1.0e-14);
}

/// A negative correlation energy and renormalisation weights in `(0,1]`.
///
/// Both are properties of a physical GW calculation rather than of this
/// implementation, so they catch a wrong overall sign that every internal
/// consistency check would happily agree with.
///
/// Evaluated **unbroadened**: the bound on `Z` is a property of the exact
/// self-energy, and a finite `eta` breaks it near a pole. See
/// [`finite_broadening_can_lift_the_renormalisation_weight_above_one`].
#[test]
fn the_correlation_energy_is_negative_and_the_weights_are_physical() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let (excitations, density) = spectral_data(&window);
    let self_energy = SpectralSelfEnergy::new(
        &energies,
        &window,
        &excitations,
        &density,
        DEFAULT_BROADENING,
    )
    .unwrap();
    let diagonal = self_energy.diagonal().unwrap();

    assert!(
        diagonal.galitskii_migdal < 0.0,
        "the Galitskii-Migdal correlation energy came out as {}, which is not negative",
        diagonal.galitskii_migdal
    );
    for (orbital, weight) in diagonal.renormalisation.iter().enumerate() {
        assert!(
            *weight > 0.0 && *weight <= 1.0 + 1.0e-12,
            "orbital {orbital} has renormalisation weight {weight}, outside (0,1]"
        );
    }
}

/// A pole exactly at the evaluation frequency must be reported, not returned.
#[test]
fn a_pole_at_the_evaluation_frequency_is_reported_rather_than_silently_infinite() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let orbitals = window.active_orbital_count();

    // Choose Om so that eps = eps_p - eps_i + Om vanishes exactly for p = 0.
    let excitations = vec![0.0];
    let mut density = Array3::<f64>::zeros((orbitals, orbitals, 1));
    density[(0, 0, 0)] = 0.5;

    let self_energy = SpectralSelfEnergy::new(
        &energies,
        &window,
        &excitations,
        &density,
        DEFAULT_BROADENING,
    )
    .unwrap();
    let message = self_energy
        .diagonal()
        .err()
        .expect("a pole at the evaluation frequency must be refused")
        .to_string();
    assert!(
        message.contains("broadening"),
        "the refusal should point at the broadening, got: {message}"
    );
}

#[test]
fn a_density_that_does_not_match_the_window_is_refused() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let excitations = vec![0.4];
    let density = Array3::<f64>::zeros((window.active_orbital_count() + 1, 2, 1));
    let message = SpectralSelfEnergy::new(&energies, &window, &excitations, &density, 0.0)
        .err()
        .expect("a mis-shaped excitation density must be refused")
        .to_string();
    assert!(
        message.contains("excitation density") || message.contains("rho"),
        "the refusal should name what disagrees, got: {message}"
    );
}

/// The broadening artefact in `Z`, recorded so nobody "fixes" it by clamping.
///
/// `dSig_c/dw` carries `-(eps^2 - eta^2)`, so within `eta` of a pole a term
/// pushes the derivative *positive* and `Z = 1/(1 - dSig_c/dw)` leaves its
/// physical range `(0,1]`. Which way it leaves depends on the residue:
///
/// * a weak pole gives `0 < dSig_c/dw < 1` and `Z > 1`;
/// * a strong one gives `dSig_c/dw > 1` and `Z < 0`.
///
/// Both are artefacts of the Lorentzian regularisation rather than spectral
/// weights. The right response is a smaller broadening, not a clamp that would
/// hide the same near-degeneracy in the quasiparticle energy itself.
#[test]
fn finite_broadening_pushes_the_renormalisation_weight_out_of_its_physical_range() {
    let window = all_electron_window();
    let energies = orbital_energies();
    let orbitals = window.active_orbital_count();
    let broadening = 0.2;

    // One pole placed so that eps vanishes exactly at the evaluation
    // frequency: the worst case for the regularisation.
    let excitations = vec![energies[1] - energies[0]];

    // A weak residue lifts Z above one.
    let mut weak = Array3::<f64>::zeros((orbitals, orbitals, 1));
    weak[(0, 1, 0)] = 0.05;
    let self_energy =
        SpectralSelfEnergy::new(&energies, &window, &excitations, &weak, broadening).unwrap();
    let derivative = self_energy.correlation_derivative(0, energies[0]);
    let weight = 1.0 / (1.0 - derivative);
    assert!(
        derivative > 0.0 && derivative < 1.0,
        "a weak pole inside the broadening should give 0 < dSig/dw < 1, got {derivative}"
    );
    assert!(
        weight > 1.0,
        "which lifts Z above one; got {weight}"
    );

    // A strong residue drives it negative instead.
    let mut strong = Array3::<f64>::zeros((orbitals, orbitals, 1));
    strong[(0, 1, 0)] = 0.4;
    let self_energy =
        SpectralSelfEnergy::new(&energies, &window, &excitations, &strong, broadening).unwrap();
    let derivative = self_energy.correlation_derivative(0, energies[0]);
    assert!(
        derivative > 1.0,
        "a strong pole should push dSig/dw past one, got {derivative}"
    );
    assert!(
        1.0 / (1.0 - derivative) < 0.0,
        "which makes Z negative, not merely large"
    );

    // Unbroadened, the same configuration is a genuine pole and is reported
    // rather than regularised into a plausible-looking number.
    let exact = SpectralSelfEnergy::new(
        &energies,
        &window,
        &excitations,
        &strong,
        DEFAULT_BROADENING,
    )
    .unwrap();
    assert!(
        exact.diagonal().is_err(),
        "with no broadening the pole must be refused"
    );
}
