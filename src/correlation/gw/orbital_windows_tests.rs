//! The pair type's whole job is to keep two truncations of *one* reference
//! from drifting apart, so that is what these check.

use super::orbital_window::OrbitalWindow;
use super::orbital_windows::GwOrbitalWindows;

/// Ten orbitals, three occupied: room to freeze at both ends.
fn window(frozen_core: usize, frozen_virtual: usize) -> OrbitalWindow {
    OrbitalWindow::new(frozen_core, frozen_virtual, 3, 10).unwrap()
}

#[test]
fn a_shared_window_reports_itself_as_shared() {
    let windows = GwOrbitalWindows::shared(window(0, 0));
    assert!(windows.is_shared());
    assert_eq!(windows.green(), windows.screening());
}

/// The point of the split: truncating W must not touch G.
#[test]
fn truncating_the_screening_leaves_the_greens_function_whole() {
    let green = window(0, 0);
    let screening = window(0, 4);
    let windows = GwOrbitalWindows::new(green, screening).unwrap();

    assert!(!windows.is_shared());
    assert_eq!(
        windows.green().active_orbital_count(),
        10,
        "every orbital must still receive a quasiparticle energy"
    );
    assert_eq!(windows.screening().active_orbital_count(), 6);
    assert_eq!(
        windows.screening().particle_hole_dimension(),
        3 * 3,
        "freezing four of seven virtuals leaves three"
    );
    assert_eq!(
        windows.green().particle_hole_dimension(),
        3 * 7,
        "the G window's own pair count is untouched"
    );
}

/// `rho` is `n_G^2 * nS_W`, so the two windows scale it differently. This
/// pins the asymmetry that motivates having two knobs at all.
#[test]
fn the_two_windows_scale_the_excitation_densities_differently() {
    let full = GwOrbitalWindows::shared(window(0, 0));
    let elements = |w: &GwOrbitalWindows| {
        w.green().active_orbital_count().pow(2) * w.screening().particle_hole_dimension()
    };
    let baseline = elements(&full);

    let narrow_w = GwOrbitalWindows::new(window(0, 0), window(0, 4)).unwrap();
    let narrow_g = GwOrbitalWindows::new(window(0, 4), window(0, 0)).unwrap();

    // W enters linearly: 9 pairs against 21 is a factor 3/7.
    assert_eq!(elements(&narrow_w) * 7, baseline * 3);
    // G enters quadratically: 36 orbitals-squared against 100.
    assert_eq!(elements(&narrow_g) * 100, baseline * 36);
}

#[test]
fn windows_over_different_references_are_rejected() {
    let green = OrbitalWindow::new(0, 0, 3, 10).unwrap();

    let other_size = OrbitalWindow::new(0, 0, 3, 12).unwrap();
    assert!(
        GwOrbitalWindows::new(green.clone(), other_size).is_err(),
        "two windows spanning different orbital counts are not one reference"
    );

    let other_occupation = OrbitalWindow::new(0, 0, 4, 10).unwrap();
    assert!(
        GwOrbitalWindows::new(green, other_occupation).is_err(),
        "two windows disagreeing on the electron count are not one reference"
    );
}
