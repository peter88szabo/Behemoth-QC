//! Small analytic systems shared by the GW unit tests.
//!
//! Every test in this module family needs the same three things: packed AO
//! integrals with the real eight-fold symmetry, a coefficient matrix with no
//! accidental structure, and a reference built from them. Keeping one copy
//! means a test that starts passing for the wrong reason does so visibly,
//! rather than because its private fixture drifted.

use ndarray::{Array2, Array4};

use super::orbital_window::OrbitalWindow;
use super::reference::GwReference;
use crate::integrals::ao_to_mo::transform_ao_eri_block;
use crate::molecule_integrals::PackedAoEri;

pub(super) const AOS: usize = 6;
pub(super) const OCCUPIED: usize = 2;

/// A deterministic, non-orthogonal coefficient matrix.
///
/// Deliberately not orthogonal and not sparse: a matrix with structure can
/// make a transposed index accidentally agree.
pub(super) fn coefficients() -> Array2<f64> {
    let mut c = Array2::<f64>::zeros((AOS, AOS));
    for mu in 0..AOS {
        for p in 0..AOS {
            c[(mu, p)] = ((1 + 7 * mu + 3 * p) % 11) as f64 / 7.0 - 0.6;
        }
    }
    c
}

/// Packed AO integrals with the real eight-fold symmetry, scaled.
///
/// `scale` exists because the two test families want opposite things. The
/// integral tests need strong coupling so that two index orders give visibly
/// different numbers; the screening tests need weak coupling so that the RPA
/// problem stays positive definite and the physical orderings they assert on
/// actually hold.
pub(super) fn packed_eris_scaled(scale: f64) -> PackedAoEri {
    let mut raw = Array4::<f64>::zeros((AOS, AOS, AOS, AOS));
    for mu in 0..AOS {
        for nu in 0..AOS {
            for lambda in 0..AOS {
                for sigma in 0..AOS {
                    raw[(mu, nu, lambda, sigma)] =
                        scale * (1 + mu + 2 * nu + 3 * lambda + 5 * sigma) as f64 / 37.0;
                }
            }
        }
    }
    PackedAoEri::from_tensor(&raw)
}

pub(super) fn packed_eris() -> PackedAoEri {
    packed_eris_scaled(1.0)
}

/// Orbital energies with a clear, positive particle-hole gap throughout.
pub(super) fn orbital_energies() -> Vec<f64> {
    (0..AOS).map(|p| -0.5 + 0.4 * p as f64).collect()
}

/// A second, genuinely different coefficient matrix for the beta channel.
///
/// Different enough that a block built from the wrong spin cannot agree by
/// accident, which is what the mixed-spin tests turn on.
pub(super) fn beta_coefficients() -> Array2<f64> {
    let mut c = Array2::<f64>::zeros((AOS, AOS));
    for mu in 0..AOS {
        for p in 0..AOS {
            c[(mu, p)] = ((4 + 5 * mu + 8 * p) % 13) as f64 / 9.0 - 0.7;
        }
    }
    c
}

/// Beta orbital energies, shifted and with one fewer electron: a doublet.
pub(super) fn beta_orbital_energies() -> Vec<f64> {
    (0..AOS).map(|p| -0.45 + 0.42 * p as f64).collect()
}

/// An open-shell reference with independent spin channels.
pub(super) fn unrestricted_reference() -> GwReference {
    GwReference::unrestricted(
        [coefficients(), beta_coefficients()],
        [orbital_energies(), beta_orbital_energies()],
        [OCCUPIED, OCCUPIED - 1],
        false,
        1.0,
    )
}

/// Windows for the two spin channels of [`unrestricted_reference`].
pub(super) fn unrestricted_windows() -> [OrbitalWindow; 2] {
    [
        OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap(),
        OrbitalWindow::all_electron(OCCUPIED - 1, AOS).unwrap(),
    ]
}

pub(super) fn reference() -> GwReference {
    GwReference::restricted(coefficients(), orbital_energies(), OCCUPIED, false, 1.0)
}

pub(super) fn all_electron_window() -> OrbitalWindow {
    OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap()
}

/// The oracle: `(pq|rs)` over every orbital, from one unambiguous call.
pub(super) fn full_mo_tensor_scaled(scale: f64) -> Array4<f64> {
    transform_ao_eri_block(
        &packed_eris_scaled(scale),
        &coefficients(),
        0..AOS,
        0..AOS,
        0..AOS,
        0..AOS,
    )
    .unwrap()
}

pub(super) fn full_mo_tensor() -> Array4<f64> {
    full_mo_tensor_scaled(1.0)
}
