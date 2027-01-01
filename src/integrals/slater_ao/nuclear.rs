//! Two-centre nuclear-attraction integrals, obtained from overlaps alone.
//!
//! For a nucleus sitting **on one of the two orbital centres**, the attraction
//! operator is diagonal in the elliptic construction: `1/r` simply lowers the
//! radial power of the function centred on that same nucleus. Fernandez Rico,
//! Lopez and Ramirez, *J. Comput. Chem.* **9**, 790 (1988) record this as their
//! Eqs. (5) and (6):
//!
//! ```text
//! <N L M| -Z_A / r_A |N' L' M'>  =  -Z_A <(N-1) L M | N' L' M'>
//! <N L M| -Z_B / r_B |N' L' M'>  =  -Z_B < N L M | (N'-1) L' M'>
//! ```
//!
//! because `(1/r) r^(n-1) = r^(n-2) = r^((n-1)-1)`.
//!
//! # Scope
//!
//! These are the **two-centre** nuclear attractions, where the attracting
//! nucleus coincides with one of the two orbital centres. They are exactly what
//! a diatomic-frame one-electron Hamiltonian needs, and — together with
//! [`super::kinetic`] — they close the one-electron problem for a two-centre
//! model Hamiltonian at no extra integral cost.
//!
//! The genuine **three-centre** case, where the nucleus is on neither centre,
//! does not reduce to an overlap and needs its own treatment; it is not
//! implemented here. Nothing in this module silently approximates it — the
//! functions simply take the nucleus to be on the named centre.
//!
//! # Why no singular-power guard is needed
//!
//! The shift is by one, so the elliptic construction needs `n - 1 >= l`, i.e.
//! `n >= l + 1`, which every physical Slater primitive satisfies by definition.
//! Unlike the kinetic-energy reduction there is no borderline term.

use super::convention::AxisConvention;
use super::overlap::{
    overlap_two_centre_unnormalized, overlap_two_centre_unnormalized_derivative,
};
use super::primitive::{radial_normalisation, SlaterPrimitive};

/// `<a| -Z / r_A |b>` with the attracting nucleus of charge `Z` on centre A.
///
/// `nuclear_charge` is `Z` as a positive number; the attractive sign is applied
/// here, so the returned value is negative for a positive charge and a positive
/// overlap. `separation` is the internuclear distance in bohr; the result is in
/// hartree.
pub fn nuclear_attraction_on_centre_a(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    nuclear_charge: f64,
    convention: AxisConvention,
) -> f64 {
    let lowered = a.with_shifted_n(-1);
    let reduced = overlap_two_centre_unnormalized(&lowered, b, separation, convention);
    -nuclear_charge
        * radial_normalisation(a.n, a.zeta)
        * radial_normalisation(b.n, b.zeta)
        * reduced
}

/// `<a| -Z / r_B |b>` with the attracting nucleus of charge `Z` on centre B.
///
/// Sign and units as in [`nuclear_attraction_on_centre_a`].
pub fn nuclear_attraction_on_centre_b(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    nuclear_charge: f64,
    convention: AxisConvention,
) -> f64 {
    let lowered = b.with_shifted_n(-1);
    let reduced = overlap_two_centre_unnormalized(a, &lowered, separation, convention);
    -nuclear_charge
        * radial_normalisation(a.n, a.zeta)
        * radial_normalisation(b.n, b.zeta)
        * reduced
}

/// Total attraction from both nuclei of a diatomic pair.
///
/// Convenience for the common case of building a one-electron Hamiltonian for
/// a two-centre model: adds [`nuclear_attraction_on_centre_a`] and
/// [`nuclear_attraction_on_centre_b`].
pub fn nuclear_attraction_diatomic(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    charge_on_a: f64,
    charge_on_b: f64,
    convention: AxisConvention,
) -> f64 {
    nuclear_attraction_on_centre_a(a, b, separation, charge_on_a, convention)
        + nuclear_attraction_on_centre_b(a, b, separation, charge_on_b, convention)
}

/// `d/dR` of [`nuclear_attraction_on_centre_a`], analytic.
///
/// The reduction is a single shifted overlap times a constant, so the
/// derivative is that same constant times the overlap derivative.
pub fn nuclear_attraction_on_centre_a_derivative(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    nuclear_charge: f64,
    convention: AxisConvention,
) -> f64 {
    let lowered = a.with_shifted_n(-1);
    -nuclear_charge
        * radial_normalisation(a.n, a.zeta)
        * radial_normalisation(b.n, b.zeta)
        * overlap_two_centre_unnormalized_derivative(&lowered, b, separation, convention)
}

/// `d/dR` of [`nuclear_attraction_on_centre_b`], analytic.
///
/// Note this is the derivative with respect to the internuclear separation at
/// fixed operator assignment: the nucleus stays on centre B as B moves.
pub fn nuclear_attraction_on_centre_b_derivative(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    nuclear_charge: f64,
    convention: AxisConvention,
) -> f64 {
    let lowered = b.with_shifted_n(-1);
    -nuclear_charge
        * radial_normalisation(a.n, a.zeta)
        * radial_normalisation(b.n, b.zeta)
        * overlap_two_centre_unnormalized_derivative(a, &lowered, separation, convention)
}
