//! Printing orbital energies around the gap rather than all of them.
//!
//! # Why not print every orbital
//!
//! An SCF on a modest basis has a few hundred orbitals and a production one has
//! thousands. Listing them all pushes everything a reader actually wants --
//! the total energy, the gap, the correlation energies, an excitation spectrum
//! -- hundreds of lines apart, and nobody reads rows 200 to 2000.
//!
//! The orbitals that matter are the ones near the gap: they set the
//! ionisation potential and electron affinity, they are what a response
//! calculation builds its particle-hole space from, and they are where any
//! post-Hartree-Fock method spends its attention. Ten either side covers that
//! for routine inspections.
//!
//! Nothing is lost: the orbital energies remain on the result struct, and a
//! caller that genuinely needs all of them can still walk it.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Default number of orbitals either side of the gap to show.
pub const DEFAULT_FRONTIER_WINDOW: usize = 10;

/// The window actually in force, settable from the input file.
static FRONTIER_WINDOW: AtomicUsize = AtomicUsize::new(DEFAULT_FRONTIER_WINDOW);

/// How many orbitals either side of the gap to show.
///
pub fn frontier_window() -> usize {
    FRONTIER_WINDOW.load(Ordering::Relaxed)
}

/// Sets the window, from `frontier_orbitals` in the input file.
///
/// Zero is accepted and means "print every orbital", which is the old
/// behaviour and is occasionally what someone debugging a reference wants.
pub fn set_frontier_window(orbitals: usize) {
    FRONTIER_WINDOW.store(
        if orbitals == 0 { usize::MAX } else { orbitals },
        Ordering::Relaxed,
    );
}

/// `HOMO`, `HOMO-1`, `LUMO`, `LUMO+2`, ... for a zero-based orbital index.
pub fn frontier_label(orbital: usize, occupied: usize) -> String {
    if occupied == 0 {
        return format!("orb{}", orbital + 1);
    }
    let homo = occupied - 1;
    if orbital < occupied {
        match homo - orbital {
            0 => "HOMO".to_string(),
            offset => format!("HOMO-{offset}"),
        }
    } else {
        match orbital - occupied {
            0 => "LUMO".to_string(),
            offset => format!("LUMO+{offset}"),
        }
    }
}

/// The closed-shell frontier table, as a string.
///
/// `occupancy` is the occupation printed for an occupied orbital: two for a
/// closed shell, one for a single spin channel of an open-shell reference.
pub fn frontier_orbital_table(
    orbital_energies: &[f64],
    occupied: usize,
    occupancy: usize,
) -> String {
    let mut out = String::new();
    let total = orbital_energies.len();
    let window = frontier_window();
    let first = occupied.saturating_sub(window);
    let last = occupied.saturating_add(window).min(total);

    let _ = writeln!(out, "Orbital energies (frontier window)");
    let _ = writeln!(
        out,
        "----------------------------------------------------------------"
    );
    let _ = writeln!(
        out,
        "{:>5}  {:>11}  {:>12}  {:>20}",
        "MO", "Label", "Occupation", "Energy (Hartree)"
    );
    let _ = writeln!(
        out,
        "----------------------------------------------------------------"
    );
    if first > 0 {
        let _ = writeln!(out, "  ... {first} lower orbitals not shown");
    }
    for orbital in first..last {
        let occupation = if orbital < occupied { occupancy } else { 0 };
        let _ = writeln!(
            out,
            "{:5}  {:>11}  {:12}  {:20.10}",
            orbital + 1,
            frontier_label(orbital, occupied),
            occupation,
            orbital_energies[orbital]
        );
    }
    if last < total {
        let _ = writeln!(out, "  ... {} higher orbitals not shown", total - last);
    }
    let _ = writeln!(
        out,
        "----------------------------------------------------------------"
    );

    // The gap is the one derived number worth stating outright: it is what a
    // reader scans this table for, and computing it by eye from two rows is
    // exactly the sort of thing that gets misread.
    if occupied > 0 && occupied < total {
        let gap = orbital_energies[occupied] - orbital_energies[occupied - 1];
        let _ = writeln!(
            out,
            "  HOMO-LUMO gap {:>18.10} Hartree   {:>12.6} eV",
            gap,
            gap * 27.211_386_245_988
        );
    }
    out
}
