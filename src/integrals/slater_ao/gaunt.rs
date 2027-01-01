//! Real-harmonic Gaunt coefficients, in this module's signed-`m` indexing.
//!
//! The product of two real spherical harmonics on the same centre expands onto
//! a finite set of harmonics,
//!
//! ```text
//! Z_{l1}^{m1} Z_{l2}^{m2} = sum_{L,M} G(l1 m1; l2 m2; L M) Z_L^M
//! G(l1 m1; l2 m2; L M) = integral Z_{l1}^{m1} Z_{l2}^{m2} Z_L^M dOmega
//! ```
//!
//! and that expansion is what turns a multipole operator into a sum of
//! overlaps in [`super::multipole`].
//!
//! # This is a thin adapter, not a second implementation
//!
//! Behemoth already computes these coefficients in
//! [`crate::integrals::nao_engine::gaunt`], by exact Lebedev quadrature of the
//! triple product. That table is reused here unchanged. The only thing this
//! module adds is the index translation:
//!
//! * `nao_engine` indexes a harmonic by its *component index* in Behemoth's
//!   Gaussian shell order, where `l = 1` is the historical `px, py, pz`, i.e.
//!   `m = +1, -1, 0` — **not** ascending `m`;
//! * this module indexes by signed `m` from `-l` to `+l` throughout.
//!
//! [`crate::integrals::nao_engine::conventions::spherical_component_index`]
//! is the documented bijection between the two, and is the whole of the
//! translation.
//!
//! # Why the conventions can be bridged at all
//!
//! Because they are the same convention. Both use real spherical harmonics
//! normalised to unity on the sphere, with associated Legendre functions
//! carrying **no** Condon-Shortley phase, `cos(|m| phi)` for `m > 0` and
//! `sin(|m| phi)` for `m < 0`. Given how much of this module is devoted to
//! convention traps, that is asserted rather than assumed: the test module
//! checks this module's own harmonics against `nao_engine`'s solid harmonics,
//! and checks the delegated coefficients against an independent spherical
//! quadrature written directly in terms of
//! [`super::harmonics::real_spherical_harmonic`]. Both agree to round-off
//! (1.7e-16 and 5.8e-16 over 2025 couplings respectively).

use crate::integrals::nao_engine::conventions::spherical_component_index;
use crate::integrals::nao_engine::gaunt::real_gaunt as nao_real_gaunt;

/// Coefficients below this magnitude are selection-rule zeros.
const NEGLIGIBLE: f64 = 1.0e-12;

/// `G(l1 m1; l2 m2; L M) = integral Z_{l1}^{m1} Z_{l2}^{m2} Z_L^M dOmega`.
///
/// Delegates to Behemoth's existing table; see the module documentation.
pub fn real_gaunt(l1: i32, m1: i32, l2: i32, m2: i32, big_l: i32, big_m: i32) -> f64 {
    if l1 < 0 || l2 < 0 || big_l < 0 {
        return 0.0;
    }
    if m1.abs() > l1 || m2.abs() > l2 || big_m.abs() > big_l {
        return 0.0;
    }
    // Cheap analytic screens before touching the table: the integrand is odd
    // under inversion unless l1 + l2 + L is even, and the three momenta must
    // satisfy the triangle rule.
    if (l1 + l2 + big_l) % 2 != 0 {
        return 0.0;
    }
    if big_l > l1 + l2 || big_l < (l1 - l2).abs() {
        return 0.0;
    }

    let value = nao_real_gaunt(
        l1 as usize,
        spherical_component_index(l1 as usize, m1 as isize),
        l2 as usize,
        spherical_component_index(l2 as usize, m2 as isize),
        big_l as usize,
        spherical_component_index(big_l as usize, big_m as isize),
    );
    if value.abs() < NEGLIGIBLE {
        0.0
    } else {
        value
    }
}

/// Every `(l, m)` channel carried by `Z_{l1}^{m1} Z_L^M`, with its coefficient.
///
/// Returns `(l, m, coefficient)` for all non-negligible couplings, which is the
/// form [`super::multipole`] consumes. The `l` range is the triangle rule and
/// the step of two is the parity selection.
pub fn product_channels(l1: i32, m1: i32, big_l: i32, big_m: i32) -> Vec<(i32, i32, f64)> {
    let mut channels = Vec::new();
    let lowest = (l1 - big_l).abs();
    let highest = l1 + big_l;
    let mut l = lowest;
    while l <= highest {
        for m in -l..=l {
            let coefficient = real_gaunt(l1, m1, big_l, big_m, l, m);
            if coefficient != 0.0 {
                channels.push((l, m, coefficient));
            }
        }
        // Parity forbids every other l.
        l += 2;
    }
    channels
}

/// Independent quadrature of the same coefficient, used only to validate the
/// delegation above.
///
/// Written directly in terms of this module's own
/// [`super::harmonics::real_spherical_harmonic`], so it shares no code — and
/// therefore no convention — with `nao_engine`. `r^l Z_l^m` is a homogeneous
/// polynomial, so the integrand is a spherical polynomial of degree
/// `l1 + l2 + L` and the product rule below evaluates it exactly.
#[cfg(test)]
pub(crate) fn real_gaunt_by_quadrature(
    l1: i32,
    m1: i32,
    l2: i32,
    m2: i32,
    big_l: i32,
    big_m: i32,
) -> f64 {
    use super::harmonics::real_spherical_harmonic;
    use super::tables::gauss_legendre_cached;

    let degree = (l1 + l2 + big_l) as usize;
    // Gauss-Legendre with n nodes is exact through degree 2n-1; the uniform phi
    // rule annihilates exp(i k phi) exactly for |k| < n_phi. One spare each.
    let theta_nodes = degree / 2 + 2;
    let phi_nodes = degree + 2;
    let mut total = 0.0;
    let phi_weight = 2.0 * std::f64::consts::PI / phi_nodes as f64;

    for (unit_node, unit_weight) in gauss_legendre_cached(theta_nodes) {
        // Map (0,1) back onto [-1,1].
        let cosine_theta = 2.0 * unit_node - 1.0;
        let weight_theta = 2.0 * unit_weight;
        let sine_theta = (1.0 - cosine_theta * cosine_theta).max(0.0).sqrt();
        for phi_index in 0..phi_nodes {
            let phi = 2.0 * std::f64::consts::PI * phi_index as f64 / phi_nodes as f64;
            let direction = [
                sine_theta * phi.cos(),
                sine_theta * phi.sin(),
                cosine_theta,
            ];
            total += weight_theta
                * phi_weight
                * real_spherical_harmonic(l1, m1, direction)
                * real_spherical_harmonic(l2, m2, direction)
                * real_spherical_harmonic(big_l, big_m, direction);
        }
    }
    total
}
