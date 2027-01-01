//! Real regular solid harmonics and their Cartesian gradients.
//!
//! The engine evaluates `curly_R_lm(x) = r^l * Y_lm(x_hat)` rather than
//! `Y_lm` itself. That form is a homogeneous polynomial in the Cartesian
//! components, so it has no polar-axis singularity, needs no `1/r`, and stays
//! finite and exact at the origin. Combined with the origin form
//! `phi = f(r) * curly_R_lm(r_A)`, where `f = u / r^(l+1)`, it removes the
//! whole class of `u/r`-at-the-origin failures.
//!
//! Each harmonic is expanded once into a sparse list of Cartesian monomials.
//! Value and gradient are then a short loop over that list, which makes the
//! gradient exact by construction instead of a second independent derivation.
//!
//! # Construction
//!
//! With `w = z / r` and no Condon-Shortley phase in the associated Legendre
//! function,
//!
//! ```text
//! Y_l0     = N_l0 P_l(w)
//! Y_l|m|   = sqrt(2) N_lm A_l^m(w) (1-w^2)^(|m|/2) cos(|m| phi)   (m > 0)
//! Y_l-|m|  = sqrt(2) N_lm A_l^m(w) (1-w^2)^(|m|/2) sin(|m| phi)   (m < 0)
//! ```
//!
//! where `A_l^m = d^m P_l / dw^m` and
//! `N_lm = sqrt((2l+1)/(4 pi) * (l-m)!/(l+m)!)`.
//!
//! Multiplying by `r^l` makes every piece polynomial:
//!
//! ```text
//! r^|m| (1-w^2)^(|m|/2) cos(|m| phi) = Re[(x + i y)^|m|]
//! r^|m| (1-w^2)^(|m|/2) sin(|m| phi) = Im[(x + i y)^|m|]
//! r^(l-|m|) w^(l-|m|-2k)             = z^(l-|m|-2k) (x^2+y^2+z^2)^k
//! ```

use std::sync::OnceLock;

use super::conventions::{
    spherical_component_count, spherical_component_m, MAX_COUPLING_ANGULAR_MOMENTUM,
};
#[cfg(test)]
use super::conventions::MAX_PRODUCT_ANGULAR_MOMENTUM;

/// One Cartesian monomial `coefficient * x^a * y^b * z^c`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Monomial {
    pub coefficient: f64,
    pub x_power: u8,
    pub y_power: u8,
    pub z_power: u8,
}

/// Sparse Cartesian expansion of one real regular solid harmonic.
#[derive(Clone, Debug, Default)]
pub struct SolidHarmonic {
    pub angular_momentum: usize,
    pub m: isize,
    pub terms: Vec<Monomial>,
}

impl SolidHarmonic {
    /// Value of the harmonic at a Cartesian displacement from its center.
    pub fn value(&self, displacement: [f64; 3]) -> f64 {
        let [x, y, z] = displacement;
        let mut total = 0.0;
        for term in &self.terms {
            total += term.coefficient
                * powi_u8(x, term.x_power)
                * powi_u8(y, term.y_power)
                * powi_u8(z, term.z_power);
        }
        total
    }

    /// Value and Cartesian gradient at a displacement.
    ///
    /// Differentiating the stored monomials keeps the gradient consistent with
    /// the value by construction, including at the origin and on the axes.
    pub fn value_and_gradient(&self, displacement: [f64; 3]) -> (f64, [f64; 3]) {
        let [x, y, z] = displacement;
        let mut value = 0.0;
        let mut gradient = [0.0; 3];
        for term in &self.terms {
            let px = powi_u8(x, term.x_power);
            let py = powi_u8(y, term.y_power);
            let pz = powi_u8(z, term.z_power);
            value += term.coefficient * px * py * pz;

            if term.x_power > 0 {
                gradient[0] += term.coefficient
                    * f64::from(term.x_power)
                    * powi_u8(x, term.x_power - 1)
                    * py
                    * pz;
            }
            if term.y_power > 0 {
                gradient[1] += term.coefficient
                    * f64::from(term.y_power)
                    * px
                    * powi_u8(y, term.y_power - 1)
                    * pz;
            }
            if term.z_power > 0 {
                gradient[2] += term.coefficient
                    * f64::from(term.z_power)
                    * px
                    * py
                    * powi_u8(z, term.z_power - 1);
            }
        }
        (value, gradient)
    }

    /// Value, gradient, and Hessian at a displacement.
    ///
    /// The Hessian is returned packed as `[xx, yy, zz, xy, xz, yz]`. As with
    /// the gradient, differentiating the stored monomials keeps every order
    /// mutually consistent and free of polar-axis special cases.
    pub fn value_gradient_and_hessian(&self, displacement: [f64; 3]) -> (f64, [f64; 3], [f64; 6]) {
        let [x, y, z] = displacement;
        let mut value = 0.0;
        let mut gradient = [0.0; 3];
        let mut hessian = [0.0; 6];
        for term in &self.terms {
            let (ex, ey, ez) = (term.x_power, term.y_power, term.z_power);
            let px = powi_u8(x, ex);
            let py = powi_u8(y, ey);
            let pz = powi_u8(z, ez);
            value += term.coefficient * px * py * pz;

            // First derivatives lower one exponent and bring it down.
            let dx = if ex > 0 {
                f64::from(ex) * powi_u8(x, ex - 1)
            } else {
                0.0
            };
            let dy = if ey > 0 {
                f64::from(ey) * powi_u8(y, ey - 1)
            } else {
                0.0
            };
            let dz = if ez > 0 {
                f64::from(ez) * powi_u8(z, ez - 1)
            } else {
                0.0
            };
            gradient[0] += term.coefficient * dx * py * pz;
            gradient[1] += term.coefficient * px * dy * pz;
            gradient[2] += term.coefficient * px * py * dz;

            let dxx = if ex > 1 {
                f64::from(ex) * f64::from(ex - 1) * powi_u8(x, ex - 2)
            } else {
                0.0
            };
            let dyy = if ey > 1 {
                f64::from(ey) * f64::from(ey - 1) * powi_u8(y, ey - 2)
            } else {
                0.0
            };
            let dzz = if ez > 1 {
                f64::from(ez) * f64::from(ez - 1) * powi_u8(z, ez - 2)
            } else {
                0.0
            };
            hessian[0] += term.coefficient * dxx * py * pz;
            hessian[1] += term.coefficient * px * dyy * pz;
            hessian[2] += term.coefficient * px * py * dzz;
            hessian[3] += term.coefficient * dx * dy * pz;
            hessian[4] += term.coefficient * dx * py * dz;
            hessian[5] += term.coefficient * px * dy * dz;
        }
        (value, gradient, hessian)
    }
}

#[inline]
fn powi_u8(base: f64, exponent: u8) -> f64 {
    match exponent {
        0 => 1.0,
        1 => base,
        2 => base * base,
        _ => base.powi(i32::from(exponent)),
    }
}

/// All real solid harmonics of one shell, in Behemoth's component order.
pub fn shell(angular_momentum: usize) -> &'static [SolidHarmonic] {
    // High angular channels are needed only for enriched auxiliary metrics.
    // Do not construct those polynomials in ordinary low-l calculations.
    static TABLE: [OnceLock<Vec<SolidHarmonic>>; MAX_COUPLING_ANGULAR_MOMENTUM + 1] =
        [const { OnceLock::new() }; MAX_COUPLING_ANGULAR_MOMENTUM + 1];
    TABLE[angular_momentum].get_or_init(|| {
        (0..spherical_component_count(angular_momentum))
            .map(|c| build(angular_momentum, spherical_component_m(angular_momentum, c)))
            .collect()
    })
}

/// One real solid harmonic selected by shell and component index.
pub fn component(angular_momentum: usize, component_index: usize) -> &'static SolidHarmonic {
    &shell(angular_momentum)[component_index]
}

/// Expands one real regular solid harmonic into Cartesian monomials.
fn build(angular_momentum: usize, m: isize) -> SolidHarmonic {
    let absolute_m = m.unsigned_abs();
    let normalization = normalization_constant(angular_momentum, absolute_m);

    // Azimuthal factor: Re or Im of (x + i y)^|m|, itself a monomial list.
    let azimuthal = azimuthal_polynomial(absolute_m, m < 0);

    // Polar factor: r^(l-|m|) * d^|m| P_l / dw^|m| evaluated at w = z/r,
    // expanded as z^p * (x^2+y^2+z^2)^k.
    let polar = polar_polynomial(angular_momentum, absolute_m);

    let mut terms: Vec<Monomial> = Vec::new();
    for azimuthal_term in &azimuthal {
        for polar_term in &polar {
            push_term(
                &mut terms,
                Monomial {
                    coefficient: normalization
                        * azimuthal_term.coefficient
                        * polar_term.coefficient,
                    x_power: azimuthal_term.x_power + polar_term.x_power,
                    y_power: azimuthal_term.y_power + polar_term.y_power,
                    z_power: azimuthal_term.z_power + polar_term.z_power,
                },
            );
        }
    }
    terms.retain(|term| term.coefficient.abs() > 1.0e-14);
    terms.sort_by(|left, right| {
        (left.x_power, left.y_power, left.z_power).cmp(&(
            right.x_power,
            right.y_power,
            right.z_power,
        ))
    });

    SolidHarmonic {
        angular_momentum,
        m,
        terms,
    }
}

/// `sqrt(2 - delta_m0) * sqrt((2l+1)/(4 pi) * (l-m)!/(l+m)!)`.
fn normalization_constant(angular_momentum: usize, absolute_m: usize) -> f64 {
    let mut ratio = 1.0;
    // (l - m)! / (l + m)! computed as a product to avoid large factorials.
    for k in (angular_momentum - absolute_m + 1)..=(angular_momentum + absolute_m) {
        ratio /= k as f64;
    }
    let base = ((2 * angular_momentum + 1) as f64 / (4.0 * std::f64::consts::PI) * ratio).sqrt();
    if absolute_m == 0 {
        base
    } else {
        base * std::f64::consts::SQRT_2
    }
}

/// Monomials of `Re[(x + i y)^m]`, or `Im[...]` when `imaginary_part` is set.
fn azimuthal_polynomial(absolute_m: usize, imaginary_part: bool) -> Vec<Monomial> {
    // (x + i y)^m = sum_j C(m, j) x^(m-j) (i y)^j
    let mut terms = Vec::new();
    for j in 0..=absolute_m {
        let wanted = if imaginary_part { 1 } else { 0 };
        if j % 2 != wanted {
            continue;
        }
        let sign = if (j / 2) % 2 == 0 { 1.0 } else { -1.0 };
        terms.push(Monomial {
            coefficient: sign * binomial(absolute_m, j),
            x_power: (absolute_m - j) as u8,
            y_power: j as u8,
            z_power: 0,
        });
    }
    terms
}

/// Monomials of `r^(l-m) * (d^m P_l / dw^m)(z / r)`.
fn polar_polynomial(angular_momentum: usize, absolute_m: usize) -> Vec<Monomial> {
    let mut terms: Vec<Monomial> = Vec::new();
    let half = angular_momentum / 2;
    for k in 0..=half {
        let power = angular_momentum as isize - 2 * k as isize - absolute_m as isize;
        if power < 0 {
            continue;
        }
        // Legendre coefficient of w^(l-2k) in P_l, then differentiate m times.
        let legendre = if k % 2 == 0 { 1.0 } else { -1.0 }
            * binomial(angular_momentum, k)
            * binomial(2 * angular_momentum - 2 * k, angular_momentum)
            / 2f64.powi(angular_momentum as i32);
        let mut derivative = legendre;
        for step in 0..absolute_m {
            derivative *= (angular_momentum - 2 * k - step) as f64;
        }
        if derivative == 0.0 {
            continue;
        }
        // z^power * (x^2 + y^2 + z^2)^k
        for radial_term in radius_squared_power(k) {
            push_term(
                &mut terms,
                Monomial {
                    coefficient: derivative * radial_term.coefficient,
                    x_power: radial_term.x_power,
                    y_power: radial_term.y_power,
                    z_power: radial_term.z_power + power as u8,
                },
            );
        }
    }
    terms
}

/// Multinomial expansion of `(x^2 + y^2 + z^2)^k`.
fn radius_squared_power(k: usize) -> Vec<Monomial> {
    let mut terms = Vec::new();
    for i in 0..=k {
        for j in 0..=(k - i) {
            let l = k - i - j;
            let coefficient = multinomial(k, i, j, l);
            terms.push(Monomial {
                coefficient,
                x_power: (2 * i) as u8,
                y_power: (2 * j) as u8,
                z_power: (2 * l) as u8,
            });
        }
    }
    terms
}

fn push_term(terms: &mut Vec<Monomial>, candidate: Monomial) {
    if let Some(existing) = terms.iter_mut().find(|term| {
        term.x_power == candidate.x_power
            && term.y_power == candidate.y_power
            && term.z_power == candidate.z_power
    }) {
        existing.coefficient += candidate.coefficient;
    } else {
        terms.push(candidate);
    }
}

fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let mut value = 1.0;
    for step in 0..k {
        value = value * (n - step) as f64 / (step + 1) as f64;
    }
    value
}

fn multinomial(total: usize, i: usize, j: usize, k: usize) -> f64 {
    debug_assert_eq!(i + j + k, total);
    binomial(total, i) * binomial(total - i, j)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::{LebedevGrid, LebedevWeightNormalization};

    /// Angular quadrature exact enough for products of two harmonics.
    fn angular_rule(angular_momentum: usize) -> LebedevGrid {
        LebedevGrid::for_exactness(
            2 * angular_momentum + 2,
            LebedevWeightNormalization::SolidAngle,
        )
        .expect("supported Lebedev rule")
    }

    #[test]
    fn s_harmonic_is_the_constant_sphere_normalization() {
        let harmonic = component(0, 0);
        let expected = (4.0 * std::f64::consts::PI).sqrt().recip();
        assert!((harmonic.value([0.3, -0.7, 1.1]) - expected).abs() < 1.0e-14);
    }

    #[test]
    fn p_components_are_the_expected_cartesian_axes() {
        // Behemoth's p order is px, py, pz with the common normalization.
        let scale = (3.0 / (4.0 * std::f64::consts::PI)).sqrt();
        let point = [0.37, -0.51, 0.83];
        for (index, axis) in [0usize, 1, 2].into_iter().enumerate() {
            let value = component(1, index).value(point);
            assert!(
                (value - scale * point[axis]).abs() < 1.0e-14,
                "p component {index} does not follow axis {axis}"
            );
        }
    }

    #[test]
    fn harmonics_are_orthonormal_on_the_unit_sphere() {
        for angular_momentum in 0..=4 {
            let grid = angular_rule(angular_momentum);
            let count = spherical_component_count(angular_momentum);
            for left in 0..count {
                for right in 0..count {
                    let mut integral = 0.0;
                    for point in grid.points() {
                        let direction = point.direction;
                        integral += point.weight
                            * component(angular_momentum, left).value(direction)
                            * component(angular_momentum, right).value(direction);
                    }
                    let expected = if left == right { 1.0 } else { 0.0 };
                    assert!(
                        (integral - expected).abs() < 1.0e-10,
                        "l={angular_momentum} <{left}|{right}> = {integral}"
                    );
                }
            }
        }
    }

    #[test]
    fn harmonics_of_different_shells_are_orthogonal() {
        let grid = angular_rule(6);
        for left_l in 0..=3usize {
            for right_l in (left_l + 1)..=3usize {
                for left in 0..spherical_component_count(left_l) {
                    for right in 0..spherical_component_count(right_l) {
                        let mut integral = 0.0;
                        for point in grid.points() {
                            let direction = point.direction;
                            integral += point.weight
                                * component(left_l, left).value(direction)
                                * component(right_l, right).value(direction);
                        }
                        assert!(
                            integral.abs() < 1.0e-10,
                            "l={left_l},{left} vs l={right_l},{right} = {integral}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn harmonics_are_homogeneous_of_degree_l() {
        let point = [0.41, -0.62, 0.29];
        let scale = 2.7;
        let scaled = [point[0] * scale, point[1] * scale, point[2] * scale];
        for angular_momentum in 0..=MAX_PRODUCT_ANGULAR_MOMENTUM {
            for index in 0..spherical_component_count(angular_momentum) {
                let harmonic = component(angular_momentum, index);
                let expected = harmonic.value(point) * scale.powi(angular_momentum as i32);
                let actual = harmonic.value(scaled);
                assert!(
                    (actual - expected).abs() < 1.0e-9 * expected.abs().max(1.0),
                    "l={angular_momentum} m={} not homogeneous",
                    harmonic.m
                );
            }
        }
    }

    #[test]
    fn gradients_match_central_finite_differences() {
        let step = 1.0e-5;
        for angular_momentum in 0..=MAX_PRODUCT_ANGULAR_MOMENTUM {
            for index in 0..spherical_component_count(angular_momentum) {
                let harmonic = component(angular_momentum, index);
                for point in [
                    [0.31, -0.47, 0.68],
                    [1.4, 0.02, -0.9],
                    [0.0, 0.0, 0.55],   // polar axis
                    [0.6, 0.0, 0.0],    // equatorial axis
                    [1.0e-3, 0.0, 0.0], // near the origin
                ] {
                    let (_, analytic) = harmonic.value_and_gradient(point);
                    for axis in 0..3 {
                        let mut plus = point;
                        let mut minus = point;
                        plus[axis] += step;
                        minus[axis] -= step;
                        let numeric = (harmonic.value(plus) - harmonic.value(minus)) / (2.0 * step);
                        assert!(
                            (analytic[axis] - numeric).abs() < 1.0e-6 * numeric.abs().max(1.0),
                            "l={angular_momentum} m={} axis={axis}: {} vs {numeric}",
                            harmonic.m,
                            analytic[axis]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_harmonic_is_a_single_homogeneous_degree() {
        for angular_momentum in 0..=MAX_PRODUCT_ANGULAR_MOMENTUM {
            for index in 0..spherical_component_count(angular_momentum) {
                let harmonic = component(angular_momentum, index);
                assert!(!harmonic.terms.is_empty());
                for term in &harmonic.terms {
                    let degree = usize::from(term.x_power)
                        + usize::from(term.y_power)
                        + usize::from(term.z_power);
                    assert_eq!(
                        degree, angular_momentum,
                        "inhomogeneous term in l={angular_momentum}"
                    );
                }
            }
        }
    }

    #[test]
    fn solid_harmonic_hessians_match_finite_differences() {
        // Monomial differentiation is exact, so any mismatch here is an index
        // or packing error rather than an accuracy question.
        let step = 1.0e-5;
        let probes = [
            [0.37, -0.21, 0.63],
            [1.1, 0.4, -0.9],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, -0.3],
        ];
        let pairs = [(0usize, 0usize), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
        let mut worst: f64 = 0.0;
        for l in 0..=4usize {
            for harmonic in shell(l) {
                for point in probes {
                    let (_, _, hessian) = harmonic.value_gradient_and_hessian(point);
                    for (slot, &(i, j)) in pairs.iter().enumerate() {
                        let mut plus = point;
                        plus[j] += step;
                        let mut minus = point;
                        minus[j] -= step;
                        let numeric = (harmonic.value_and_gradient(plus).1[i]
                            - harmonic.value_and_gradient(minus).1[i])
                            / (2.0 * step);
                        worst = worst.max((numeric - hessian[slot]).abs());
                    }
                }
            }
        }
        assert!(
            worst < 1.0e-6,
            "worst solid-harmonic Hessian error {worst:.3e}"
        );
    }

    #[test]
    fn solid_harmonics_are_harmonic() {
        // A regular solid harmonic satisfies Laplace's equation exactly, which
        // the trace of the Hessian must therefore reproduce to round-off.
        let probes = [[0.37, -0.21, 0.63], [1.4, 0.9, -0.5], [0.1, 0.2, 0.3]];
        let mut worst: f64 = 0.0;
        for l in 0..=6usize {
            for harmonic in shell(l) {
                for point in probes {
                    let (_, _, hessian) = harmonic.value_gradient_and_hessian(point);
                    let laplacian = hessian[0] + hessian[1] + hessian[2];
                    worst = worst.max(laplacian.abs());
                }
            }
        }
        assert!(worst < 1.0e-10, "largest Laplacian {worst:.3e}");
    }
}
