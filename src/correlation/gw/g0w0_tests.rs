//! The driver owns no physics, so these tests check the two things it *can*
//! get wrong: the order and identity of what it hands between stages, and the
//! refusals that stop a Kohn-Sham reference being treated as Hartree-Fock.

use super::g0w0::{restricted_g0w0, ExchangeCorrelationShift, G0W0Options};
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::quasiparticle::{
    no_static_shift, solve_quasiparticle_equation, QuasiparticleOptions, QuasiparticleSolver,
};
use super::reference::GwReference;
use super::screening::{direct_rpa_screening, ScreeningOptions};
use super::self_energy::{SpectralSelfEnergy, DEFAULT_BROADENING};
use super::test_fixtures::{
    all_electron_window, coefficients, orbital_energies, packed_eris_scaled, reference, AOS,
    OCCUPIED,
};

const WEAK: f64 = 0.02;

fn options() -> G0W0Options {
    G0W0Options {
        retain_excitation_densities: false,
        screening: ScreeningOptions::default(),
        broadening: DEFAULT_BROADENING,
        regularisation: Default::default(),
        quasiparticle: QuasiparticleOptions {
            solver: QuasiparticleSolver::Newton,
            ..QuasiparticleOptions::default()
        },
    }
}

/// Every stage, run by hand in the same order, must give the same answer.
///
/// This is what catches a driver that hands the wrong spin channel, the wrong
/// window, or the mean-field energies of one stage to another.
#[test]
fn the_driver_reproduces_the_stages_run_by_hand() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();
    let options = options();

    let driven = restricted_g0w0(
        &integrals,
        &reference,
        &window,
        &ExchangeCorrelationShift::NotNeeded,
        &options,
    )
    .unwrap();

    let energies = orbital_energies();
    let screening =
        direct_rpa_screening(&integrals, &energies, &window, 0, &options.screening).unwrap();
    let density =
        super::excitation_density::excitation_density(&integrals, &window, &screening.x_plus_y, 0)
            .unwrap();
    let spectral = SpectralSelfEnergy::new(
        &energies,
        &window,
        &screening.excitations,
        &density,
        options.broadening,
    )
    .unwrap();
    let by_hand = solve_quasiparticle_equation(
        &spectral,
        &no_static_shift(window.active_orbital_count()),
        &options.quasiparticle,
    )
    .unwrap();

    assert!(
        (driven.rpa_correlation_energy - screening.correlation_energy).abs() < 1.0e-14,
        "the driver reports a different RPA correlation energy from the screening it ran"
    );
    for orbital in 0..window.active_orbital_count() {
        assert!(
            (driven.quasiparticle.energies[orbital] - by_hand.energies[orbital]).abs() < 1.0e-12,
            "orbital {orbital}: the driver gave {} and the hand-run chain {}",
            driven.quasiparticle.energies[orbital],
            by_hand.energies[orbital]
        );
    }
}

/// The multi-electronvolt trap, refused rather than reported.
#[test]
fn a_kohn_sham_reference_without_the_exchange_correlation_shift_is_refused() {
    let eris = packed_eris_scaled(WEAK);
    let kohn_sham = GwReference::restricted(
        coefficients(),
        orbital_energies(),
        OCCUPIED,
        true,
        0.25,
    );
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &kohn_sham, [window.clone(), window.clone()]).unwrap();

    let message = restricted_g0w0(
        &integrals,
        &kohn_sham,
        &window,
        &ExchangeCorrelationShift::NotNeeded,
        &options(),
    )
    .err()
    .expect("a Kohn-Sham reference without Sig_x - v_xc must be refused")
    .to_string();
    assert!(
        message.contains("v_xc"),
        "the refusal should name the missing correction, got: {message}"
    );
}

/// With the shift supplied, a Kohn-Sham reference runs and the shift lands
/// **renormalised**.
///
/// Perturbing `w = eps + shift + Sig_c(w)` gives `dw/dshift = 1/(1 -
/// dSig_c/dw) = Z`, so a shift of `delta` moves the quasiparticle energy by
/// `Z delta`, not by `delta`. That is worth testing rather than asserting in
/// prose: it ties the reported `Z` to the energies the same solve produced, so
/// a `Z` computed at the wrong frequency would show up here.
#[test]
fn the_exchange_correlation_shift_moves_the_quasiparticle_energies_by_itself() {
    let eris = packed_eris_scaled(WEAK);
    let kohn_sham = GwReference::restricted(
        coefficients(),
        orbital_energies(),
        OCCUPIED,
        true,
        0.25,
    );
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &kohn_sham, [window.clone(), window.clone()]).unwrap();
    let orbitals = window.active_orbital_count();

    let unshifted = restricted_g0w0(
        &integrals,
        &kohn_sham,
        &window,
        &ExchangeCorrelationShift::PerOrbital(vec![0.0; orbitals]),
        &options(),
    )
    .unwrap();

    // Genuinely small. `Sig_c` is strongly curved for the orbitals with a low
    // `Z` -- on this fixture the response at `delta = 1e-2` is still 0.88
    // against a `Z` of 0.59, and only settles by `1e-5`. Testing the
    // derivative therefore means measuring it, not assuming a finite
    // difference is one.
    const DELTA: f64 = 1.0e-5;
    let shift: Vec<f64> = vec![DELTA; orbitals];
    let shifted = restricted_g0w0(
        &integrals,
        &kohn_sham,
        &window,
        &ExchangeCorrelationShift::PerOrbital(shift.clone()),
        &options(),
    )
    .unwrap();

    // The self-energy itself is untouched; only the inhomogeneity of the
    // quasiparticle equation moved.
    for orbital in 0..orbitals {
        let moved =
            shifted.quasiparticle.energies[orbital] - unshifted.quasiparticle.energies[orbital];
        let weight = shifted.quasiparticle.renormalisation[orbital];
        assert!(
            moved > 0.0,
            "orbital {orbital}: a positive shift should raise the quasiparticle energy, moved \
             by {moved}"
        );
        let predicted = weight * shift[orbital];
        assert!(
            (moved - predicted).abs() < 0.01 * predicted,
            "orbital {orbital}: the energy moved by {moved}, but Z = {weight} against a shift \
             of {} predicts {predicted}",
            shift[orbital]
        );
        assert!(
            moved < shift[orbital],
            "orbital {orbital}: with Z = {weight} below one the shift must arrive damped, but \
             {moved} is not less than {}",
            shift[orbital]
        );
    }
    assert!(
        (unshifted.rpa_correlation_energy - shifted.rpa_correlation_energy).abs() < 1.0e-14,
        "the shift must not touch the screening"
    );
}

#[test]
fn an_unrestricted_reference_is_refused_by_the_restricted_driver() {
    let eris = packed_eris_scaled(WEAK);
    let unrestricted = GwReference::unrestricted(
        [coefficients(), coefficients()],
        [orbital_energies(), orbital_energies()],
        [OCCUPIED, OCCUPIED - 1],
        false,
        1.0,
    );
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &unrestricted, [window.clone(), window.clone()])
            .unwrap();

    let message = restricted_g0w0(
        &integrals,
        &unrestricted,
        &window,
        &ExchangeCorrelationShift::NotNeeded,
        &options(),
    )
    .err()
    .expect("the restricted driver must refuse an open-shell reference")
    .to_string();
    assert!(
        message.contains("closed-shell") || message.contains("unrestricted"),
        "the refusal should say which driver is wanted, got: {message}"
    );
}

/// The frontier orbitals must be read from the right side of the gap, and the
/// window must move them when it freezes.
#[test]
fn the_frontier_orbitals_follow_the_active_window() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();

    let full = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [full.clone(), full.clone()]).unwrap();
    let all_electron = restricted_g0w0(
        &integrals,
        &reference,
        &full,
        &ExchangeCorrelationShift::NotNeeded,
        &options(),
    )
    .unwrap();
    assert!(
        all_electron.homo() < all_electron.lumo(),
        "the HOMO at {} is not below the LUMO at {}",
        all_electron.homo(),
        all_electron.lumo()
    );
    assert!(all_electron.gap() > 0.0);
    assert!((all_electron.ionisation_potential() + all_electron.homo()).abs() < 1.0e-14);
    assert!((all_electron.electron_affinity() + all_electron.lumo()).abs() < 1.0e-14);

    // Freezing a core orbital must not change which orbital is the HOMO: the
    // frontier is at the top of the occupied block, not the bottom.
    let frozen = OrbitalWindow::new(1, 1, OCCUPIED, AOS).unwrap();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [frozen.clone(), frozen.clone()]).unwrap();
    let with_frozen = restricted_g0w0(
        &integrals,
        &reference,
        &frozen,
        &ExchangeCorrelationShift::NotNeeded,
        &options(),
    )
    .unwrap();
    assert!(with_frozen.homo() < with_frozen.lumo());
    // One active occupied, so the HOMO is the only one.
    assert_eq!(with_frozen.window.active_occupied_count(), 1);
}

#[test]
fn a_shift_that_does_not_cover_the_active_window_is_refused() {
    let eris = packed_eris_scaled(WEAK);
    let reference = reference();
    let window = all_electron_window();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &reference, [window.clone(), window.clone()]).unwrap();

    let message = restricted_g0w0(
        &integrals,
        &reference,
        &window,
        &ExchangeCorrelationShift::PerOrbital(vec![0.0; 2]),
        &options(),
    )
    .err()
    .expect("a shift covering the wrong number of orbitals must be refused")
    .to_string();
    assert!(
        message.contains("active window"),
        "the refusal should say what disagrees, got: {message}"
    );
}
