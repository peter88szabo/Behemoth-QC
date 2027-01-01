//! Two-centre kinetic-energy integral, obtained from overlaps alone.
//!
//! Following Fernandez Rico, Lopez and Ramirez, *J. Comput. Chem.* **9**, 790
//! (1988), Eq. (7), the kinetic-energy operator acting on a Slater function
//! returns a short combination of Slater functions with shifted principal
//! quantum number. No new integral kernel is needed.
//!
//! # Derivation
//!
//! For `chi = r^(n-1) exp(-zeta r) Z_l^m`, the Laplacian separates as
//! `nabla^2 (f Y) = [f'' + (2/r) f' - l(l+1)/r^2 f] Y`. With
//! `f = r^(n-1) exp(-zeta r)`,
//!
//! ```text
//! f'  = (n-1) r^(n-2) e^(-zeta r) - zeta r^(n-1) e^(-zeta r)
//! f'' = (n-1)(n-2) r^(n-3) e^(-zeta r) - 2 zeta (n-1) r^(n-2) e^(-zeta r)
//!       + zeta^2 r^(n-1) e^(-zeta r)
//! ```
//!
//! so
//!
//! ```text
//! f'' + (2/r) f' - l(l+1) f / r^2
//!   = [n(n-1) - l(l+1)] r^(n-3) e^(-zeta r)
//!     - 2 zeta n           r^(n-2) e^(-zeta r)
//!     + zeta^2             r^(n-1) e^(-zeta r)
//! ```
//!
//! and with `T = -(1/2) nabla^2`,
//!
//! ```text
//! T chi_n = (1/2)[l(l+1) - n(n-1)] chi_(n-2)
//!         + zeta n                 chi_(n-1)
//!         - (zeta^2 / 2)           chi_n
//! ```
//!
//! which is Rico's Eq. (7). The three shifted functions share `l`, `m` and
//! `zeta`; only `n` moves.
//!
//! # Why the singular term is safe
//!
//! `chi_(n-2)` carries `r^(n-3)`, which for a minimal shell would be a negative
//! power. It never contributes, because its prefactor vanishes exactly there:
//! for the lowest shell of each symmetry, `n = l + 1`, and
//!
//! ```text
//! (1/2)[l(l+1) - n(n-1)] = (1/2)[l(l+1) - (l+1)l] = 0
//! ```
//!
//! More generally the elliptic construction in [`super::overlap`] needs
//! `n - 2 >= l`, i.e. `n >= l + 2`, and that is precisely the condition under
//! which the prefactor is non-zero. The two conditions coincide, so the term is
//! either well defined or exactly zero — never a silent truncation.
//!
//! # Normalisation
//!
//! The reduction is an identity between **unnormalised** functions, because
//! `N_n(zeta)` differs for each shifted `n`. The shifted overlaps are therefore
//! evaluated unnormalised and the normalisation of the two *original*
//! primitives is applied once at the end.

use super::convention::AxisConvention;
use super::overlap::{
    overlap_two_centre_unnormalized, overlap_two_centre_unnormalized_derivative,
};
use super::primitive::{radial_normalisation, SlaterPrimitive};

/// Kinetic-energy integral `<a| -(1/2) nabla^2 |b>` between two normalised
/// Slater primitives, in hartree.
///
/// The operator acts on the **second** primitive `b`, which is the usual
/// convention for a one-electron operator matrix element; the result is
/// symmetric for a Hermitian basis pair, and the accompanying test checks that.
///
/// `separation` is the internuclear distance in bohr.
pub fn kinetic_two_centre(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> f64 {
    let reduced = kinetic_two_centre_unnormalized(a, b, separation, convention);
    radial_normalisation(a.n, a.zeta) * radial_normalisation(b.n, b.zeta) * reduced
}

/// The same reduction, left unnormalised.
///
/// Exposed because a contracted Slater shell normalises once over the whole
/// contraction rather than per primitive.
pub fn kinetic_two_centre_unnormalized(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> f64 {
    if a.m != b.m {
        return 0.0;
    }

    let n = b.n;
    let l = b.l;
    let zeta = b.zeta;

    // Coefficient of chi_(n-2): (1/2)[l(l+1) - n(n-1)].
    let second_shift_coefficient = 0.5 * ((l * (l + 1)) as f64 - (n * (n - 1)) as f64);
    // Coefficient of chi_(n-1): zeta * n.
    let first_shift_coefficient = zeta * n as f64;
    // Coefficient of chi_n: -(zeta^2)/2.
    let no_shift_coefficient = -0.5 * zeta * zeta;

    let mut total = 0.0;

    if second_shift_coefficient != 0.0 {
        let shifted = b.with_shifted_n(-2);
        total += second_shift_coefficient
            * overlap_two_centre_unnormalized(a, &shifted, separation, convention);
    }

    let shifted = b.with_shifted_n(-1);
    total +=
        first_shift_coefficient * overlap_two_centre_unnormalized(a, &shifted, separation, convention);

    total += no_shift_coefficient * overlap_two_centre_unnormalized(a, b, separation, convention);

    total
}

/// `d/dR` of [`kinetic_two_centre`], analytic.
///
/// Every coefficient in Rico's Eq. (7) — `(1/2)[l(l+1) - n(n-1)]`, `zeta n` and
/// `-zeta^2/2` — is independent of the separation, so the derivative is the same
/// combination of the *derivatives* of the three shifted overlaps. No part of
/// the reduction has to be redone.
pub fn kinetic_two_centre_derivative(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> f64 {
    if a.m != b.m {
        return 0.0;
    }

    let n = b.n;
    let l = b.l;
    let zeta = b.zeta;

    let second_shift_coefficient = 0.5 * ((l * (l + 1)) as f64 - (n * (n - 1)) as f64);
    let first_shift_coefficient = zeta * n as f64;
    let no_shift_coefficient = -0.5 * zeta * zeta;

    let mut total = 0.0;
    if second_shift_coefficient != 0.0 {
        let shifted = b.with_shifted_n(-2);
        total += second_shift_coefficient
            * overlap_two_centre_unnormalized_derivative(a, &shifted, separation, convention);
    }
    let shifted = b.with_shifted_n(-1);
    total += first_shift_coefficient
        * overlap_two_centre_unnormalized_derivative(a, &shifted, separation, convention);
    total += no_shift_coefficient
        * overlap_two_centre_unnormalized_derivative(a, b, separation, convention);

    radial_normalisation(a.n, a.zeta) * radial_normalisation(b.n, b.zeta) * total
}
