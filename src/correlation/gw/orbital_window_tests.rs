//! The active orbital window, and what it excludes.

use super::orbital_window::OrbitalWindow;

/// All-electron is the default and excludes nothing.
#[test]
fn an_all_electron_window_keeps_every_orbital() {
    let window = OrbitalWindow::all_electron(5, 20).unwrap();
    assert_eq!(window.active_occupied(), 0..5);
    assert_eq!(window.active_virtual(), 5..20);
    assert_eq!(window.active_orbitals(), 0..20);
    assert_eq!(window.particle_hole_dimension(), 5 * 15);
    assert!(window.is_all_electron());
}

/// `nC` removes orbitals from the bottom, `nR` from the top.
///
/// The two act on different ends and on different spaces, which is the easiest
/// thing to get backwards. `nC` shrinks the occupied space only; `nR` shrinks
/// the virtual space only; both shrink the orbital range that carries a
/// quasiparticle energy.
#[test]
fn frozen_core_and_frozen_virtuals_cut_opposite_ends() {
    let window = OrbitalWindow::new(2, 3, 5, 20).unwrap();
    assert_eq!(window.active_occupied(), 2..5, "nC removes the lowest two");
    assert_eq!(window.active_virtual(), 5..17, "nR removes the highest three");
    assert_eq!(window.active_orbitals(), 2..17);
    assert_eq!(window.frozen_core(), 2);
    assert_eq!(window.frozen_virtual(), 3);
    assert!(!window.is_all_electron());
}

/// The screening dimension follows the window, and this is the lever on cost.
///
/// `nS` sizes the RPA problem, `rho`, and every memory estimate in the plan.
/// Both windows cut it, in proportion to the *fraction* of their space they
/// remove -- freezing two of five occupied orbitals here costs more of `nS`
/// than freezing five of fifteen virtuals, because 40% beats 33%. What makes
/// `nR` the more useful lever in practice is headroom, not per-orbital weight:
/// a real basis has a handful of core orbitals and hundreds of virtuals.
#[test]
fn the_particle_hole_dimension_follows_the_window() {
    let all = OrbitalWindow::all_electron(5, 20).unwrap();
    let frozen_core = OrbitalWindow::new(2, 0, 5, 20).unwrap();
    let frozen_virtual = OrbitalWindow::new(0, 5, 5, 20).unwrap();

    assert_eq!(all.particle_hole_dimension(), 75);
    assert_eq!(frozen_core.particle_hole_dimension(), 45, "3 occupied x 15 virtual");
    assert_eq!(frozen_virtual.particle_hole_dimension(), 50, "5 occupied x 10 virtual");
    // Both shrink it; neither is universally the larger cut.
    assert!(frozen_core.particle_hole_dimension() < all.particle_hole_dimension());
    assert!(frozen_virtual.particle_hole_dimension() < all.particle_hole_dimension());
}

/// A window that leaves no occupied or no virtual orbitals is refused.
#[test]
fn a_window_that_empties_a_space_is_refused() {
    let no_occupied = OrbitalWindow::new(5, 0, 5, 20).expect_err("freezing every occupied");
    assert!(
        no_occupied.to_string().contains("occupied"),
        "message should name the empty space: {no_occupied}"
    );
    let no_virtual = OrbitalWindow::new(0, 15, 5, 20).expect_err("freezing every virtual");
    assert!(
        no_virtual.to_string().contains("virtual"),
        "message should name the empty space: {no_virtual}"
    );
}

/// Frozen orbitals still exist; they are simply not correlated.
///
/// Downstream consumers -- BSE above all -- expect a full-length orbital-energy
/// vector, so the window reports where the active block sits inside it rather
/// than renumbering.
#[test]
fn the_window_maps_active_indices_onto_the_full_orbital_list() {
    let window = OrbitalWindow::new(2, 3, 5, 20).unwrap();
    assert_eq!(window.total_orbitals(), 20);
    assert_eq!(window.active_orbital_count(), 15);
    assert_eq!(window.active_occupied_count(), 3);
    assert_eq!(window.active_virtual_count(), 12);
}
