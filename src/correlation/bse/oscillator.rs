//! Transition dipole moments and oscillator strengths for BSE.
//!
//! # One routine, two spin cases, one factor of `sqrt(2)`
//!
//! The transition dipole of a Tamm-Dancoff state is a contraction of its
//! amplitudes with the occupied-virtual dipole integrals:
//!
//! ```text
//! mu_m = c * sum_jb d_jb X_(m,jb)        f_m = (2/3) Om_m |mu_m|^2
//! ```
//!
//! The only difference between a closed-shell and an open-shell calculation is
//! `c`, and it is worth stating because the two conventions look arbitrary
//! side by side:
//!
//! | reference | `c` | why |
//! |---|---|---|
//! | restricted singlet | `sqrt(2)` | one spatial amplitude stands for the normalised combination of the two spin excitations `i_alpha -> a_alpha` and `i_beta -> a_beta` |
//! | unrestricted | `1` | the two spin channels are already separate entries of `X`, so the sum over them is explicit |
//!
//! Using `sqrt(2)` in an open-shell calculation double counts the spin sum and
//! inflates every oscillator strength by exactly two. Nothing in the numbers
//! looks wrong afterwards -- the spectrum keeps its shape -- which is why the
//! factor is a named argument here rather than a constant folded into the
//! contraction.
//!
//! # Triplets are dark
//!
//! A restricted triplet excitation has zero transition dipole from a singlet
//! ground state: the electric dipole operator does not change spin. The
//! contraction below would return a spurious non-zero value if handed triplet
//! amplitudes with the singlet factor, so callers pass `TRIPLET_FACTOR`, which
//! is zero, and get the vanishing strengths the physics requires.

use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2};

use crate::correlation::gw::OrbitalWindow;

/// The spin factor of a closed-shell singlet excitation.
pub const SINGLET_FACTOR: f64 = std::f64::consts::SQRT_2;

/// The spin factor of an open-shell (spin-conserved) excitation.
pub const UNRESTRICTED_FACTOR: f64 = 1.0;

/// The spin factor of a closed-shell triplet excitation: it is dark.
pub const TRIPLET_FACTOR: f64 = 0.0;

/// Transition dipoles and oscillator strengths, both in atomic units.
#[derive(Clone, Debug, Default)]
pub struct TransitionProperties {
    /// `[x, y, z]` per state.
    pub dipoles: Vec<[f64; 3]>,
    /// `(2/3) Om |mu|^2` per state.
    pub oscillator_strengths: Vec<f64>,
}

/// Contracts amplitudes with configuration dipoles.
///
/// `amplitudes` is `(states, pairs)`, matching `BseTdaSolution`;
/// `configuration_dipoles` is `(pairs, 3)`, built by
/// [`configuration_dipoles`] or its unrestricted twin.
pub fn transition_properties(
    excitations: &[f64],
    amplitudes: &Array2<f64>,
    configuration_dipoles: &Array2<f64>,
    spin_factor: f64,
) -> Result<TransitionProperties> {
    let states = amplitudes.nrows();
    let pairs = amplitudes.ncols();
    ensure!(
        excitations.len() == states,
        "{} excitation energies against {states} amplitude rows",
        excitations.len()
    );
    ensure!(
        configuration_dipoles.dim() == (pairs, 3),
        "the configuration dipoles are {:?} but the amplitudes span {pairs} pairs",
        configuration_dipoles.dim()
    );

    let mut dipoles = vec![[0.0_f64; 3]; states];
    let mut oscillator_strengths = vec![0.0_f64; states];
    for state in 0..states {
        for pair in 0..pairs {
            let amplitude = amplitudes[(state, pair)];
            for axis in 0..3 {
                dipoles[state][axis] += amplitude * configuration_dipoles[(pair, axis)];
            }
        }
        for axis in 0..3 {
            dipoles[state][axis] *= spin_factor;
        }
        let square: f64 = dipoles[state].iter().map(|value| value * value).sum();
        oscillator_strengths[state] = (2.0 / 3.0) * excitations[state] * square;
    }
    Ok(TransitionProperties {
        dipoles,
        oscillator_strengths,
    })
}

/// Flattens occupied-virtual dipole blocks into the composite pair order.
///
/// `mo_dipoles` are `(n_occ_total, n_virt_total)` over the *reference's* whole
/// orbital set, one per Cartesian axis; `window` selects the active block. The
/// two need not agree in size: a frozen core or frozen virtuals make the
/// window narrower, and taking the wrong corner of the dipole matrix is the
/// error this indexing exists to prevent.
pub fn configuration_dipoles(
    mo_dipoles: &[Array2<f64>; 3],
    window: &OrbitalWindow,
) -> Result<Array2<f64>> {
    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();
    let pairs = window.particle_hole_dimension();
    let core = window.frozen_core();

    let mut dipoles = Array2::<f64>::zeros((pairs, 3));
    for (axis, block) in mo_dipoles.iter().enumerate() {
        ensure!(
            block.nrows() >= core + occupied && block.ncols() >= virtuals,
            "the axis-{axis} dipole block is {:?}, too small for a window of {occupied} \
             occupied (after {core} frozen) and {virtuals} virtual orbitals",
            block.dim()
        );
        for i in 0..occupied {
            for a in 0..virtuals {
                dipoles[(i * virtuals + a, axis)] = block[(core + i, a)];
            }
        }
    }
    Ok(dipoles)
}

/// The open-shell counterpart: the alpha block stacked above the beta one.
///
/// The ordering must match the particle-hole composite index the unrestricted
/// screening uses -- all alpha pairs, then all beta pairs -- because the BSE
/// amplitudes are indexed in it.
pub fn unrestricted_configuration_dipoles(
    mo_dipoles: [&[Array2<f64>; 3]; 2],
    windows: [&OrbitalWindow; 2],
) -> Result<Array2<f64>> {
    let alpha = configuration_dipoles(mo_dipoles[0], windows[0])?;
    let beta = configuration_dipoles(mo_dipoles[1], windows[1])?;
    let total = alpha.nrows() + beta.nrows();

    let mut dipoles = Array2::<f64>::zeros((total, 3));
    dipoles
        .slice_mut(ndarray::s![0..alpha.nrows(), ..])
        .assign(&alpha);
    dipoles
        .slice_mut(ndarray::s![alpha.nrows().., ..])
        .assign(&beta);
    Ok(dipoles)
}

/// Borrowed view helper for callers holding owned dipole blocks.
pub fn dipole_view(block: &Array2<f64>) -> ArrayView2<'_, f64> {
    block.view()
}
