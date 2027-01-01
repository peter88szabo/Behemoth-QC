//! The open-shell screening, checked mainly through its closed-shell limit.
//!
//! An unrestricted calculation on a closed-shell determinant must agree with
//! the restricted one. It is the strongest test available here because the
//! restricted path is itself validated against QuAcK to full printed
//! precision, so agreement chains the open-shell builder to that validation
//! without needing an open-shell reference calculation.
//!
//! The agreement is *not* excitation-by-excitation -- see the module
//! documentation of `screening_unrestricted` -- and getting that wrong would
//! make the test either vacuous or impossible to satisfy. The unrestricted
//! spectrum is the restricted one **plus the bare orbital-energy gaps**, while
//! the correlation energies coincide exactly.

use super::integrals_four_centre::FourCentreGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::screening::{ResponseKernel, direct_rpa_screening, pair_index, particle_hole_energies, ScreeningOptions};
use super::screening_unrestricted::{
    unrestricted_direct_rpa_matrices, unrestricted_direct_rpa_screening,
    unrestricted_particle_hole_energies,
};
use super::test_fixtures::{
    all_electron_window, full_mo_tensor_scaled, orbital_energies, packed_eris_scaled, reference,
    unrestricted_reference, unrestricted_windows, AOS, OCCUPIED,
};

const WEAK: f64 = 0.02;

fn closed_shell_windows() -> [OrbitalWindow; 2] {
    [all_electron_window(), all_electron_window()]
}

fn closed_shell_energies() -> [Vec<f64>; 2] {
    [orbital_energies(), orbital_energies()]
}

/// `A - B` must be the gaps of both channels, and nothing else.
#[test]
fn a_minus_b_is_exactly_the_particle_hole_gaps_of_both_spins() {
    let eris = packed_eris_scaled(WEAK);
    let reference = unrestricted_reference();
    let windows = unrestricted_windows();
    let integrals = FourCentreGwIntegrals::new(&eris, &reference, windows.clone()).unwrap();
    let energies = [
        reference.orbital_energies[0].clone(),
        reference.orbital_energies[1].clone(),
    ];

    let (a, b) = unrestricted_direct_rpa_matrices(&integrals, &energies, &windows).unwrap();
    let gaps = unrestricted_particle_hole_energies(&energies, &windows).unwrap();
    assert_eq!(a.dim(), (gaps.len(), gaps.len()));

    for row in 0..gaps.len() {
        for column in 0..gaps.len() {
            let expected = if row == column { gaps[row] } else { 0.0 };
            let difference = a[(row, column)] - b[(row, column)];
            assert!(
                (difference - expected).abs() < 1.0e-12,
                "(A-B) at ({row},{column}) is {difference}, expected {expected}"
            );
        }
    }
}

/// One times the Coulomb integral in every spin class, not two.
///
/// The restricted builder carries a factor of two because it sums over spin
/// implicitly. Carrying it here as well would double-count, and would show up
/// only as excitations that are too high -- not as any structural failure.
#[test]
fn every_spin_block_carries_one_times_the_coulomb_integral() {
    let eris = packed_eris_scaled(WEAK);
    let restricted = reference();
    let windows = closed_shell_windows();
    let integrals = FourCentreGwIntegrals::new(&eris, &restricted, windows.clone()).unwrap();
    let energies = closed_shell_energies();

    let (a, b) = unrestricted_direct_rpa_matrices(&integrals, &energies, &windows).unwrap();
    let full = full_mo_tensor_scaled(WEAK);
    let gaps = unrestricted_particle_hole_energies(&energies, &windows).unwrap();
    let alpha_pairs = windows[0].particle_hole_dimension();

    for bra in 0..2 {
        for ket in 0..2 {
            for i in 0..windows[bra].active_occupied_count() {
                for va in 0..windows[bra].active_virtual_count() {
                    let row = bra * alpha_pairs + pair_index(&windows[bra], i, va);
                    for j in 0..windows[ket].active_occupied_count() {
                        for vb in 0..windows[ket].active_virtual_count() {
                            let column = ket * alpha_pairs + pair_index(&windows[ket], j, vb);
                            // Closed shell, so every spin class is the same
                            // integral.
                            let coulomb = full[(i, OCCUPIED + va, j, OCCUPIED + vb)];
                            let diagonal = if row == column { gaps[row] } else { 0.0 };
                            assert!(
                                (a[(row, column)] - (diagonal + coulomb)).abs() < 1.0e-12,
                                "A at ({row},{column}) is {} but gap + (ia|jb) is {}",
                                a[(row, column)],
                                diagonal + coulomb
                            );
                            assert!(
                                (b[(row, column)] - coulomb).abs() < 1.0e-12,
                                "B at ({row},{column}) is {} but (ia|jb) is {coulomb}",
                                b[(row, column)]
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The closed-shell limit: restricted excitations together with the bare gaps.
#[test]
fn a_closed_shell_reference_gives_the_restricted_spectrum_plus_the_bare_gaps() {
    let eris = packed_eris_scaled(WEAK);
    let restricted = reference();
    let window = all_electron_window();
    let windows = closed_shell_windows();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &restricted, windows.clone()).unwrap();
    let options = ScreeningOptions::default();

    let closed = direct_rpa_screening(
        &integrals,
        &orbital_energies(),
        &window,
        0,
        &options,
    )
    .unwrap();
    let open = unrestricted_direct_rpa_screening(
        &integrals,
        &closed_shell_energies(),
        &windows,
        &options,
    )
    .unwrap();

    assert_eq!(open.excitations.len(), 2 * closed.excitations.len());
    assert_eq!(open.alpha_pairs, window.particle_hole_dimension());
    assert_eq!(open.beta_pairs(), window.particle_hole_dimension());

    let mut expected = closed.excitations.clone();
    expected.extend(particle_hole_energies(&orbital_energies(), &window).unwrap());
    expected.sort_by(|left, right| left.partial_cmp(right).unwrap());

    for (index, (found, wanted)) in open.excitations.iter().zip(&expected).enumerate() {
        assert!(
            (found - wanted).abs() < 1.0e-9,
            "excitation {index}: open shell gives {found}, expected {wanted}"
        );
    }
}

/// And the correlation energy is identical, not merely similar.
///
/// The extra `sum(gap)` in `sum(Om)` is cancelled by the same `sum(gap)` in
/// `tr A`. Any error in the coupling factor, the spin offsets or the diagonal
/// breaks the cancellation.
#[test]
fn a_closed_shell_reference_gives_the_restricted_correlation_energy_exactly() {
    let eris = packed_eris_scaled(WEAK);
    let restricted = reference();
    let window = all_electron_window();
    let windows = closed_shell_windows();
    let integrals =
        FourCentreGwIntegrals::new(&eris, &restricted, windows.clone()).unwrap();

    for tamm_dancoff in [false, true] {
        let options = ScreeningOptions {
            tamm_dancoff,
            kernel: ResponseKernel::Direct,
        };
        let closed =
            direct_rpa_screening(&integrals, &orbital_energies(), &window, 0, &options).unwrap();
        let open = unrestricted_direct_rpa_screening(
            &integrals,
            &closed_shell_energies(),
            &windows,
            &options,
        )
        .unwrap();
        assert!(
            (open.correlation_energy - closed.correlation_energy).abs() < 1.0e-10,
            "tamm_dancoff = {tamm_dancoff}: open shell gives {}, restricted {}",
            open.correlation_energy,
            closed.correlation_energy
        );
    }
}

/// A genuinely open-shell reference must not accidentally look closed-shell.
#[test]
fn an_open_shell_reference_has_unequal_spin_blocks() {
    let eris = packed_eris_scaled(WEAK);
    let reference = unrestricted_reference();
    let windows = unrestricted_windows();
    let integrals = FourCentreGwIntegrals::new(&eris, &reference, windows.clone()).unwrap();
    let energies = [
        reference.orbital_energies[0].clone(),
        reference.orbital_energies[1].clone(),
    ];
    let screening = unrestricted_direct_rpa_screening(
        &integrals,
        &energies,
        &windows,
        &ScreeningOptions::default(),
    )
    .unwrap();

    // 2 occupied x 4 virtual for alpha, 1 x 5 for beta.
    assert_eq!(screening.alpha_pairs, 8);
    assert_eq!(screening.beta_pairs(), 5);
    assert_eq!(screening.total_pairs(), 13);
    assert_eq!(screening.x_plus_y.dim(), (13, 13));
    assert!(screening.correlation_energy < 0.0);
    assert!(AOS > 0);
}

#[test]
fn an_inverted_gap_in_either_channel_is_refused() {
    let windows = closed_shell_windows();
    for spin in 0..2 {
        let mut energies = closed_shell_energies();
        energies[spin][OCCUPIED] = energies[spin][0] - 0.1;
        let message = unrestricted_particle_hole_energies(&energies, &windows)
            .err()
            .expect("an inverted gap must be refused")
            .to_string();
        assert!(
            message.contains(&format!("spin channel {spin}")),
            "the refusal should name the channel, got: {message}"
        );
    }
}
