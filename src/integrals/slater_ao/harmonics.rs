//! Real spherical harmonics and Slater orbitals evaluated at a Cartesian point.
//!
//! The two-centre kernel in [`super::overlap`] never needs to *evaluate* an
//! orbital — it works entirely in elliptic coordinates. Two things do:
//! [`super::rotation`], which projects global-frame harmonics onto
//! diatomic-frame ones, and [`super::three_centre`], which integrates on a
//! numerical grid. Both live here.
//!
//! # Convention
//!
//! Identical to [`super::primitive`]: real harmonics normalised to unity on the
//! sphere, associated Legendre functions carrying **no** Condon-Shortley phase.
//!
//! ```text
//! Z_l^0  =            sqrt((2l+1)/(4 pi))                        P_l^0(cos theta)
//! Z_l^m  = sqrt(2) *  sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!) P_l^m(cos theta) cos(m phi)   m > 0
//! Z_l^-m = sqrt(2) *  sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!) P_l^m(cos theta) sin(m phi)   m > 0
//! ```
//!
//! # Avoiding the polar axis
//!
//! Evaluating `cos(m phi)` as such divides by `sqrt(x^2 + y^2)`, which is zero
//! on the `z` axis — exactly where many grid points sit. Instead the identity
//!
//! ```text
//! sin^m(theta) * cos(m phi) = Re[(x + i y)^m] / r^m
//! sin^m(theta) * sin(m phi) = Im[(x + i y)^m] / r^m
//! ```
//!
//! is used, and `Re/Im[(x + i y)^m]` are plain polynomials built by a two-term
//! recursion. Since `P_l^m` carries exactly the factor `sin^m(theta)`, the
//! `sin^m` cancels and nothing ever divides by the cylindrical radius. The only
//! remaining special case is `r = 0`, handled explicitly.

use super::primitive::{factorial, SlaterPrimitive};
use super::tables::{harmonic_normalisation_cached, legendre_coefficients_cached};

/// Radius below which a point counts as sitting on the centre.
const ORIGIN_TOLERANCE: f64 = 1.0e-14;

/// Normalisation `sqrt((2l+1)/(4 pi) * (l-|m|)!/(l+|m|)!)`, with the extra
/// `sqrt(2)` for `m != 0` folded in.
///
/// This is the defining computation; [`super::tables`] tabulates it so the hot
/// path does not repeat two factorial lookups and a square root per evaluation.
pub(crate) fn harmonic_normalisation_uncached(l: i32, m: i32) -> f64 {
    let abs_m = m.abs();
    let base = ((2 * l + 1) as f64 / (4.0 * std::f64::consts::PI))
        * factorial(l - abs_m).expect("angular index within factorial table")
        / factorial(l + abs_m).expect("angular index within factorial table");
    let two = if abs_m == 0 { 1.0 } else { 2.0 };
    (two * base).sqrt()
}

/// `Re[(x + i y)^m]` and `Im[(x + i y)^m]` by the two-term recursion
/// `(C, S) <- (C x - S y, S x + C y)`.
///
/// Both are polynomials, so this is finite and exact everywhere, including on
/// the `z` axis where `x = y = 0`.
fn cylindrical_powers(x: f64, y: f64, m: i32) -> (f64, f64) {
    let mut cosine_part = 1.0;
    let mut sine_part = 0.0;
    for _ in 0..m {
        let next_cosine = cosine_part * x - sine_part * y;
        let next_sine = sine_part * x + cosine_part * y;
        cosine_part = next_cosine;
        sine_part = next_sine;
    }
    (cosine_part, sine_part)
}

/// Real spherical harmonic `Z_l^m` at the Cartesian offset `point`.
///
/// `point` is the position **relative to the centre the harmonic sits on**.
/// The value is dimensionless; the harmonic depends only on the direction.
///
/// At the origin this returns the `l = 0` value and zero for `l > 0`, which is
/// the correct limit of `r^l Z_l^m / r^l` and keeps grid points that land
/// exactly on a nucleus from producing `NaN`.
pub fn real_spherical_harmonic(l: i32, m: i32, point: [f64; 3]) -> f64 {
    let [x, y, z] = point;
    let radius = (x * x + y * y + z * z).sqrt();
    if radius < ORIGIN_TOLERANCE {
        return if l == 0 {
            harmonic_normalisation_cached(0, 0)
        } else {
            0.0
        };
    }
    let abs_m = m.abs();
    let coefficients = legendre_coefficients_cached(l, abs_m);
    if coefficients.is_empty() {
        return 0.0;
    }

    // Legendre polynomial part, stripped of its sin^|m|(theta) factor:
    //     sum_k c_k (z/r)^(l - |m| - 2k)
    let cosine_theta = z / radius;
    let mut legendre = 0.0;
    for (k, &coefficient) in coefficients.iter().enumerate() {
        let power = l - abs_m - 2 * k as i32;
        legendre += coefficient * cosine_theta.powi(power);
    }

    // The sin^|m|(theta) that P_l^m carries cancels against the r^|m| below.
    let (cosine_part, sine_part) = cylindrical_powers(x, y, abs_m);
    let azimuthal = if m >= 0 { cosine_part } else { sine_part };
    let scale = if abs_m == 0 {
        1.0
    } else {
        radius.powi(-abs_m)
    };

    harmonic_normalisation_cached(l, m) * legendre * azimuthal * scale
}

/// A normalised Slater primitive evaluated at a Cartesian offset from its own
/// centre.
///
/// ```text
/// chi(r) = N_n(zeta) r^(n-1) exp(-zeta r) Z_l^m(r_hat)
/// ```
pub fn evaluate_primitive(primitive: &SlaterPrimitive, offset: [f64; 3]) -> f64 {
    let [x, y, z] = offset;
    let radius = (x * x + y * y + z * z).sqrt();
    // r^(n-1) is singular at the origin for n = 0, which the operator
    // reductions can produce. Grid weights vanish fast enough there that the
    // integral is still finite, but the pointwise value is not, so clamp.
    if radius < ORIGIN_TOLERANCE && primitive.n < 1 {
        return 0.0;
    }
    let radial = super::primitive::radial_normalisation(primitive.n, primitive.zeta)
        * radius.powi(primitive.n - 1)
        * (-primitive.zeta * radius).exp();
    radial * real_spherical_harmonic(primitive.l, primitive.m, offset)
}
