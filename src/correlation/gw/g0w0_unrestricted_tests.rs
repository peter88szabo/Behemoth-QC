//! The open-shell driver, validated through its closed-shell limit.
//!
//! # Why that limit is a complete test
//!
//! Running a closed-shell determinant through the unrestricted path is not a
//! trivial identity. The two calculations differ in nearly every intermediate:
//! the screening has twice as many excitations, the coupling carries a
//! different factor, and the self-energy sums over `nSt` poles rather than
//! `nS`. They agree only because those differences cancel exactly, and the
//! cancellation is worth stating because it is what the tests below rely on.
//!
//! With identical spin channels the `nSt` excitations split into two families:
//!
//! * the `(aa + bb)` combination, whose transition vector has equal components
//!   in both channels. Its excitation density is `sqrt(2)` times the
//!   restricted one, so `rho^2` is twice as large -- which exactly offsets the
//!   self-energy's factor of one against the restricted factor of two.
//! * the `(aa - bb)` combination, whose two contributions to `rho` cancel
//!   identically for a closed shell, contributing nothing.
//!
//! So `Sig_c^alpha` comes out equal to the restricted `Sig_c`, term by term,
//! and every quasiparticle energy and renormalisation factor must agree to
//! machine precision -- not approximately. Since the restricted path is
//! validated against QuAcK to its full printed precision, this chains the
//! open-shell path to that validation.

use super::g0w0::{restricted_g0w0, ExchangeCorrelationShift, G0W0Options};
use super::g0w0_unrestricted::unrestricted_g0w0;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::quasiparticle::{QuasiparticleOptions, QuasiparticleSolver};
use super::reference::GwReference;
use super::screening::ScreeningOptions;
use super::test_fixtures::{
    all_electron_window, beta_coefficients, coefficients, orbital_energies, packed_eris_scaled,
    reference, unrestricted_reference, unrestricted_windows, AOS, OCCUPIED,
};

const WEAK: f64 = 0.02;

/// Orbital energies with **no accidental degeneracies**.
///
/// The shared fixture uses a uniform ladder, whose particle-hole gaps repeat:
/// `0.4, 0.8, 0.8, 1.2, 1.2, 1.6, 1.6, 2.0`. Degenerate gaps make the RPA
/// eigenvectors arbitrary within each degenerate block, and the closed-shell
/// identity tested here is an identity between *vectors*, not just
/// eigenvalues. Comparing the two paths on a degenerate spectrum therefore
/// compares two arbitrary choices of basis and agrees only to the accuracy
/// with which the degeneracy is resolved.
///
/// These energies are irregular enough that every gap is distinct, so the
/// identity can be tested at the precision it actually holds to.
fn distinct_energies() -> Vec<f64> {
    vec![-0.93, -0.37, 0.11, 0.58, 1.19, 1.87]
}

fn options() -> G0W0Options {
    G0W0Options {
        retain_excitation_densities: false,
        screening: ScreeningOptions::default(),
        quasiparticle: QuasiparticleOptions {
            solver: QuasiparticleSolver::Newton,
            ..QuasiparticleOptions::default()
        },
        ..G0W0Options::default()
    }
}

/// The same closed-shell determinant, written as an open-shell one.
fn closed_shell_as_unrestricted() -> GwReference {
    GwReference::unrestricted(
        [coefficients(), coefficients()],
        [distinct_energies(), distinct_energies()],
        [OCCUPIED, OCCUPIED],
        false,
        1.0,
    )
}

fn closed_shell_as_restricted() -> GwReference {
    GwReference::restricted(coefficients(), distinct_energies(), OCCUPIED, false, 1.0)
}

#[test]
fn a_closed_shell_reference_through_the_open_shell_path_reproduces_the_restricted_answer() {
    let eris = packed_eris_scaled(WEAK);
    let window = all_electron_window();
    let windows = [all_electron_window(), all_electron_window()];
    let options = options();

    let restricted_reference = closed_shell_as_restricted();
    let restricted_integrals =
        FourCentreGwIntegrals::new(&eris, &restricted_reference, windows.clone()).unwrap();
    let restricted = restricted_g0w0(
        &restricted_integrals,
        &restricted_reference,
        &window,
        &ExchangeCorrelationShift::NotNeeded,
        &options,
    )
    .unwrap();

    let open_reference = closed_shell_as_unrestricted();
    let open_integrals =
        FourCentreGwIntegrals::new(&eris, &open_reference, windows.clone()).unwrap();
    let open = unrestricted_g0w0(
        &open_integrals,
        &open_reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options,
    )
    .unwrap();

    // The screening is twice the size but describes the same physics.
    assert_eq!(open.excitations.len(), 2 * restricted.excitations.len());
    assert!(
        (open.rpa_correlation_energy - restricted.rpa_correlation_energy).abs() < 1.0e-10,
        "RPA correlation energy: {} against {}",
        open.rpa_correlation_energy,
        restricted.rpa_correlation_energy
    );
    assert!(
        (open.galitskii_migdal_energy - restricted.galitskii_migdal_energy).abs() < 1.0e-10,
        "Galitskii-Migdal energy: {} against {}",
        open.galitskii_migdal_energy,
        restricted.galitskii_migdal_energy
    );

    for spin in 0..2 {
        for orbital in 0..window.active_orbital_count() {
            let ours = open.quasiparticle[spin].energies[orbital];
            let theirs = restricted.quasiparticle.energies[orbital];
            assert!(
                (ours - theirs).abs() < 1.0e-10,
                "spin {spin} orbital {orbital}: open shell gives {ours:.12}, restricted \
                 {theirs:.12}"
            );
            let our_weight = open.quasiparticle[spin].renormalisation[orbital];
            let their_weight = restricted.quasiparticle.renormalisation[orbital];
            assert!(
                (our_weight - their_weight).abs() < 1.0e-10,
                "spin {spin} orbital {orbital}: Z is {our_weight} against {their_weight}"
            );
            let our_sigma = open.self_energy[spin].correlation[orbital];
            let their_sigma = restricted.self_energy.correlation[orbital];
            assert!(
                (our_sigma - their_sigma).abs() < 1.0e-10,
                "spin {spin} orbital {orbital}: Sig_c is {our_sigma} against {their_sigma}"
            );
        }
    }

    assert!((open.homo() - restricted.homo()).abs() < 1.0e-10);
    assert!((open.lumo() - restricted.lumo()).abs() < 1.0e-10);
    assert!((open.gap() - restricted.gap()).abs() < 1.0e-10);
}

/// The same, through the MolGW-style scan, which the open-shell path reuses
/// unchanged.
#[test]
fn the_spectral_scan_also_agrees_in_the_closed_shell_limit() {
    let eris = packed_eris_scaled(WEAK);
    let window = all_electron_window();
    let windows = [all_electron_window(), all_electron_window()];
    let options = G0W0Options {
        retain_excitation_densities: false,
        quasiparticle: QuasiparticleOptions {
            solver: QuasiparticleSolver::SpectralScan,
            ..QuasiparticleOptions::default()
        },
        ..G0W0Options::default()
    };

    let restricted_reference = closed_shell_as_restricted();
    let restricted_integrals =
        FourCentreGwIntegrals::new(&eris, &restricted_reference, windows.clone()).unwrap();
    let restricted = restricted_g0w0(
        &restricted_integrals,
        &restricted_reference,
        &window,
        &ExchangeCorrelationShift::NotNeeded,
        &options,
    )
    .unwrap();

    let open_reference = closed_shell_as_unrestricted();
    let open_integrals =
        FourCentreGwIntegrals::new(&eris, &open_reference, windows.clone()).unwrap();
    let open = unrestricted_g0w0(
        &open_integrals,
        &open_reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options,
    )
    .unwrap();

    for orbital in 0..window.active_orbital_count() {
        assert!(
            (open.quasiparticle[0].energies[orbital]
                - restricted.quasiparticle.energies[orbital])
                .abs()
                < 1.0e-9,
            "orbital {orbital}: {} against {}",
            open.quasiparticle[0].energies[orbital],
            restricted.quasiparticle.energies[orbital]
        );
    }
}

/// A genuinely open-shell system runs, and its channels differ.
#[test]
fn an_open_shell_reference_gives_two_different_spin_spectra() {
    let eris = packed_eris_scaled(WEAK);
    let reference = unrestricted_reference();
    let windows = unrestricted_windows();
    let integrals = FourCentreGwIntegrals::new(&eris, &reference, windows.clone()).unwrap();

    let result = unrestricted_g0w0(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options(),
    )
    .unwrap();

    let largest = result.quasiparticle[0]
        .energies
        .iter()
        .zip(&result.quasiparticle[1].energies)
        .map(|(alpha, beta)| (alpha - beta).abs())
        .fold(0.0f64, f64::max);
    assert!(
        largest > 1.0e-3,
        "the two channels differ by at most {largest:.3e}, so this is not an open-shell test"
    );
    assert!(result.rpa_correlation_energy < 0.0);
    assert!(result.galitskii_migdal_energy < 0.0);
    assert!(AOS > 0);
    let _ = beta_coefficients();
}

/// The frontier orbitals must be taken from whichever channel holds them.
///
/// For a doublet the HOMO and LUMO generally sit in different channels, and
/// reading both from one gives a gap wrong by an exchange splitting.
#[test]
fn the_frontier_orbitals_are_taken_across_both_channels() {
    let eris = packed_eris_scaled(WEAK);
    let reference = unrestricted_reference();
    let windows = unrestricted_windows();
    let integrals = FourCentreGwIntegrals::new(&eris, &reference, windows.clone()).unwrap();
    let result = unrestricted_g0w0(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options(),
    )
    .unwrap();

    let (homo_spin, homo) = result.highest_occupied();
    let (lumo_spin, lumo) = result.lowest_unoccupied();
    assert!(homo < lumo, "HOMO {homo} is not below LUMO {lumo}");

    // Every occupied quasiparticle energy of either channel must be at or
    // below the HOMO, and every virtual at or above the LUMO.
    for spin in 0..2 {
        let occupied = windows[spin].active_occupied_count();
        for orbital in 0..occupied {
            assert!(
                result.quasiparticle[spin].energies[orbital] <= homo + 1.0e-12,
                "spin {spin} orbital {orbital} lies above the reported HOMO"
            );
        }
        for orbital in occupied..windows[spin].active_orbital_count() {
            assert!(
                result.quasiparticle[spin].energies[orbital] >= lumo - 1.0e-12,
                "spin {spin} orbital {orbital} lies below the reported LUMO"
            );
        }
    }
    assert!(homo_spin < 2 && lumo_spin < 2);
    assert!((result.ionisation_potential() + homo).abs() < 1.0e-14);
    assert!((result.electron_affinity() + lumo).abs() < 1.0e-14);
}

#[test]
fn a_closed_shell_reference_is_refused_by_the_unrestricted_driver() {
    let eris = packed_eris_scaled(WEAK);
    let restricted = reference();
    let windows = [all_electron_window(), all_electron_window()];
    let integrals = FourCentreGwIntegrals::new(&eris, &restricted, windows.clone()).unwrap();
    let message = unrestricted_g0w0(
        &integrals,
        &restricted,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options(),
    )
    .err()
    .expect("a restricted reference belongs in the restricted driver")
    .to_string();
    assert!(
        message.contains("open-shell") || message.contains("closed-shell"),
        "the refusal should say which driver is wanted, got: {message}"
    );
}

#[test]
fn a_single_channel_correction_is_refused_for_an_open_shell_reference() {
    let eris = packed_eris_scaled(WEAK);
    let reference = unrestricted_reference();
    let windows = unrestricted_windows();
    let integrals = FourCentreGwIntegrals::new(&eris, &reference, windows.clone()).unwrap();
    let message = unrestricted_g0w0(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::PerOrbital(vec![0.0; AOS]),
        &options(),
    )
    .err()
    .expect("a single-channel correction must be refused")
    .to_string();
    assert!(
        message.contains("each spin channel"),
        "the refusal should say why, got: {message}"
    );
}

#[test]
fn an_open_shell_kohn_sham_reference_without_a_correction_is_refused() {
    let eris = packed_eris_scaled(WEAK);
    let kohn_sham = GwReference::unrestricted(
        [coefficients(), beta_coefficients()],
        [orbital_energies(), orbital_energies()],
        [OCCUPIED, OCCUPIED - 1],
        true,
        0.25,
    );
    let windows = unrestricted_windows();
    let integrals = FourCentreGwIntegrals::new(&eris, &kohn_sham, windows.clone()).unwrap();
    let message = unrestricted_g0w0(
        &integrals,
        &kohn_sham,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options(),
    )
    .err()
    .expect("a Kohn-Sham reference without Sig_x - v_xc must be refused")
    .to_string();
    assert!(message.contains("v_xc"), "got: {message}");
}

#[test]
fn a_window_whose_occupation_disagrees_with_the_reference_is_refused() {
    let eris = packed_eris_scaled(WEAK);
    let reference = unrestricted_reference();
    // The beta channel of the fixture has OCCUPIED-1 electrons, not OCCUPIED.
    let windows = [
        all_electron_window(),
        OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap(),
    ];
    let integrals = FourCentreGwIntegrals::new(&eris, &reference, windows.clone()).unwrap();
    let message = unrestricted_g0w0(
        &integrals,
        &reference,
        &windows,
        &ExchangeCorrelationShift::NotNeeded,
        &options(),
    )
    .err()
    .expect("a window that disagrees with the reference occupation must be refused")
    .to_string();
    assert!(
        message.contains("occupied"),
        "the refusal should name the disagreement, got: {message}"
    );
}
