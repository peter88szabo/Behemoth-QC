//! Two-centre overlap integral over Slater-type orbitals.
//!
//! This is the one integral kernel in the module. Kinetic energy and
//! nuclear attraction are built from it by shifting principal quantum numbers
//! (see [`super::kinetic`] and [`super::nuclear`]), so every numerical property
//! established here propagates to all three operators.
//!
//! # Derivation
//!
//! Place A at the origin and B at `+R z`, and use prolate spheroidal
//! coordinates with the nuclei at the foci:
//!
//! ```text
//! xi  = (r_A + r_B)/R in [1, inf)      r_A = (R/2)(xi + eta)
//! eta = (r_A - r_B)/R in [-1, 1]       r_B = (R/2)(xi - eta)
//! dV  = (R/2)^3 (xi + eta)(xi - eta) dxi deta dphi
//! ```
//!
//! In the lined-up frame (see [`super::convention`])
//!
//! ```text
//! cos(theta_A) = (1 + xi eta)/(xi + eta)
//! cos(theta_B) = (1 - xi eta)/(xi - eta)
//! ```
//!
//! and on both centres
//!
//! ```text
//! 1 - cos^2(theta) = (xi^2 - 1)(1 - eta^2) / (xi +- eta)^2
//! ```
//!
//! Writing `P_l^m(x) = (1 - x^2)^(m/2) sum_k c_k x^(l - m - 2k)`, the radial and
//! angular factors on centre A collapse to
//!
//! ```text
//! r_A^(nA-1) P_lA^m(cos theta_A)
//!   = (R/2)^(nA-1) [(xi^2-1)(1-eta^2)]^(m/2)
//!     * sum_kA c_kA (1 + xi eta)^pA (xi + eta)^(nA - 1 - lA + 2 kA)
//!   with pA = lA - m - 2 kA
//! ```
//!
//! and identically on B with `(1 - xi eta)`, `(xi - eta)`. The two half-powers
//! of the transverse factor combine into the integer power `m`, and the volume
//! element contributes one more power of `(xi + eta)` and `(xi - eta)` each.
//! The exponential separates exactly:
//!
//! ```text
//! exp(-zetaA r_A - zetaB r_B) = exp(-alpha xi - beta eta)
//! alpha = (R/2)(zetaA + zetaB),  beta = (R/2)(zetaA - zetaB)
//! ```
//!
//! What remains is a polynomial in `xi` and `eta` integrated against the
//! auxiliary functions of [`super::auxiliary`]:
//!
//! ```text
//! S = C_ang (R/2)^(nA + nB + 1)
//!     * sum_kA sum_kB c_kA c_kB * contraction of
//!         (xi^2-1)^m (1-eta^2)^m
//!         (1 + xi eta)^pA (1 - xi eta)^pB
//!         (xi + eta)^aA (xi - eta)^aB
//!       with A_i(alpha) B_j(beta)
//!
//! aA = nA - lA + 2 kA,   aB = nB - lB + 2 kB
//! ```
//!
//! # Selection rule
//!
//! About a shared `z` axis the `phi` integration kills every pair with
//! different signed `m`, including a cosine-type paired with a sine-type of the
//! same `|m|`. The integral returns exactly zero in that case without doing any
//! work.

use super::auxiliary::AuxiliaryTables;
use super::convention::AxisConvention;
use super::polynomial::{
    cross_product_power, shifted_sum_power, transverse_factor, BivariatePolynomial,
};
use super::primitive::{
    angular_prefactor, legendre_polynomial_coefficients, radial_normalisation, SlaterPrimitive,
};

/// Separation below which the two centres are treated as coincident.
///
/// The elliptic construction is singular at `R = 0` (the foci merge), so the
/// one-centre limit is handled by its own closed form in
/// [`overlap_one_centre_unnormalized`].
const COINCIDENT_CENTRE_TOLERANCE: f64 = 1.0e-12;

/// Overlap between two Slater primitives, **without** radial normalisation.
///
/// The angular factors are the normalised real spherical harmonics; only the
/// radial factors `N_n(zeta)` are omitted. This is the quantity the operator
/// reductions need, because they call it with shifted principal quantum numbers
/// for which `N_n` is not the right constant (and may not even be defined).
///
/// `separation` is the internuclear distance in bohr.
///
/// Returns exactly zero when a shifted principal quantum number would demand a
/// negative power of `(xi +- eta)`. That situation only arises for terms whose
/// prefactor in the reduction formulas vanishes identically, so discarding them
/// is exact rather than an approximation; see [`super::kinetic`].
pub fn overlap_two_centre_unnormalized(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> f64 {
    if a.m != b.m {
        return 0.0;
    }
    if separation.abs() < COINCIDENT_CENTRE_TOLERANCE {
        return overlap_one_centre_unnormalized(a, b);
    }
    let Some(integrand) = build_elliptic_integrand(a, b) else {
        return 0.0;
    };
    let tables = AuxiliaryTables::new(
        separation,
        a.zeta,
        b.zeta,
        integrand.polynomial.xi_degree().max(integrand.polynomial.eta_degree()),
    );
    let elliptic = integrand.polynomial.contract(&tables.a, &tables.b);
    integrand.scale(separation) * elliptic * convention.phase_from_kernel(b.l, a.m.abs())
}

/// The elliptic-coordinate integrand and its `R`-independent prefactor.
///
/// Extracted so the value and the radial derivative share one construction.
/// Rebuilding the polynomial for the derivative would be both wasteful and a
/// second place for the powers to drift out of step.
struct EllipticIntegrand {
    /// Integrand polynomial in `xi` and `eta`.
    polynomial: BivariatePolynomial,
    /// Angular prefactor, independent of the separation.
    angular: f64,
    /// Exponent of `(R/2)` in the prefactor: `n_a + n_b + 1`.
    radial_power: i32,
}

impl EllipticIntegrand {
    /// Full prefactor at a given separation.
    fn scale(&self, separation: f64) -> f64 {
        self.angular * (0.5 * separation).powi(self.radial_power)
    }
}

/// Builds the elliptic integrand for a primitive pair.
///
/// Returns `None` when the pair contributes nothing — a vanishing Legendre
/// expansion, or a shifted principal quantum number that would demand a
/// negative power of `(xi +- eta)`. The latter only arises for terms whose
/// prefactor in the operator reductions vanishes identically.
fn build_elliptic_integrand(a: &SlaterPrimitive, b: &SlaterPrimitive) -> Option<EllipticIntegrand> {
    let m = a.m.abs();
    let legendre_a = legendre_polynomial_coefficients(a.l, m);
    let legendre_b = legendre_polynomial_coefficients(b.l, m);
    if legendre_a.is_empty() || legendre_b.is_empty() {
        return None;
    }

    // The transverse factor is shared by every (kA, kB) term, so build it once.
    let transverse = transverse_factor(m as usize);

    let mut widest_xi = 0usize;
    let mut widest_eta = 0usize;
    let mut terms: Vec<(f64, BivariatePolynomial)> =
        Vec::with_capacity(legendre_a.len() * legendre_b.len());

    for (k_a, &coefficient_a) in legendre_a.iter().enumerate() {
        let k_a = k_a as i32;
        let cross_power_a = a.l - m - 2 * k_a; // pA
        let radial_power_a = a.n - a.l + 2 * k_a; // aA, volume element included
        if radial_power_a < 0 {
            continue;
        }
        for (k_b, &coefficient_b) in legendre_b.iter().enumerate() {
            let k_b = k_b as i32;
            let cross_power_b = b.l - m - 2 * k_b; // pB
            let radial_power_b = b.n - b.l + 2 * k_b; // aB
            if radial_power_b < 0 {
                continue;
            }
            let weight = coefficient_a * coefficient_b;
            if weight == 0.0 {
                continue;
            }

            // (1 + xi eta)^pA (1 - xi eta)^pB (xi + eta)^aA (xi - eta)^aB
            let mut polynomial = cross_product_power(cross_power_a as usize, 1.0);
            polynomial = polynomial.multiply(&cross_product_power(cross_power_b as usize, -1.0));
            polynomial = polynomial.multiply(&shifted_sum_power(radial_power_a as usize, 1.0));
            polynomial = polynomial.multiply(&shifted_sum_power(radial_power_b as usize, -1.0));
            polynomial = polynomial.multiply(&transverse);

            widest_xi = widest_xi.max(polynomial.xi_degree());
            widest_eta = widest_eta.max(polynomial.eta_degree());
            terms.push((weight, polynomial));
        }
    }

    if terms.is_empty() {
        return None;
    }

    let mut accumulated = BivariatePolynomial::zeros(widest_xi, widest_eta);
    for (weight, polynomial) in &terms {
        accumulated.add_scaled(polynomial, *weight);
    }

    Some(EllipticIntegrand {
        polynomial: accumulated,
        angular: angular_prefactor(a.l, b.l, m),
        radial_power: a.n + b.n + 1,
    })
}

/// `d/dR` of [`overlap_two_centre_unnormalized`], analytic.
///
/// Both elliptic parameters are linear in the separation,
///
/// ```text
/// alpha = (R/2)(zeta_a + zeta_b)      d alpha / dR = (zeta_a + zeta_b)/2
/// beta  = (R/2)(zeta_a - zeta_b)      d beta  / dR = (zeta_a - zeta_b)/2
/// ```
///
/// and the auxiliary functions differentiate into themselves:
///
/// ```text
/// dA_k/dalpha = -A_(k+1)        dB_k/dbeta = -B_(k+1)
/// ```
///
/// so the derivative is the *same* integrand polynomial contracted three times
/// against tables offset by zero or one:
///
/// ```text
/// dS/dR = C (R/2)^p [ (p/R) <A,B> - ((za+zb)/2) <A+1,B> - ((za-zb)/2) <A,B+1> ]
/// ```
///
/// with `p = n_a + n_b + 1`. No new special functions and no finite differences.
pub fn overlap_two_centre_unnormalized_derivative(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> f64 {
    if a.m != b.m {
        return 0.0;
    }
    assert!(
        separation.abs() >= COINCIDENT_CENTRE_TOLERANCE,
        "the radial derivative is undefined at zero separation"
    );
    let Some(integrand) = build_elliptic_integrand(a, b) else {
        return 0.0;
    };
    // One extra order so the shifted contractions stay in range.
    let order = integrand
        .polynomial
        .xi_degree()
        .max(integrand.polynomial.eta_degree())
        + 1;
    let tables = AuxiliaryTables::new(separation, a.zeta, b.zeta, order);

    let plain = integrand.polynomial.contract(&tables.a, &tables.b);
    let shifted_xi = integrand
        .polynomial
        .contract_shifted(&tables.a, &tables.b, 1, 0);
    let shifted_eta = integrand
        .polynomial
        .contract_shifted(&tables.a, &tables.b, 0, 1);

    let bracket = integrand.radial_power as f64 / separation * plain
        - 0.5 * (a.zeta + b.zeta) * shifted_xi
        - 0.5 * (a.zeta - b.zeta) * shifted_eta;

    integrand.scale(separation) * bracket * convention.phase_from_kernel(b.l, a.m.abs())
}

/// `d/dR` of [`overlap_two_centre`], for **normalised** primitives.
pub fn overlap_two_centre_derivative(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> f64 {
    radial_normalisation(a.n, a.zeta)
        * radial_normalisation(b.n, b.zeta)
        * overlap_two_centre_unnormalized_derivative(a, b, separation, convention)
}

/// Overlap between two **normalised** Slater primitives.
///
/// This is the quantity that belongs in an overlap matrix. The default
/// convention is [`AxisConvention::CommonFrame`], which is the symmetric one;
/// pass [`AxisConvention::LinedUp`] only when comparing against published
/// tables.
pub fn overlap_two_centre(
    a: &SlaterPrimitive,
    b: &SlaterPrimitive,
    separation: f64,
    convention: AxisConvention,
) -> f64 {
    let normalisation = radial_normalisation(a.n, a.zeta) * radial_normalisation(b.n, b.zeta);
    normalisation * overlap_two_centre_unnormalized(a, b, separation, convention)
}

/// One-centre limit, used when the two primitives sit on the same nucleus.
///
/// Both frames coincide at zero separation apart from the `(-1)^(l_B + m)`
/// bookkeeping, which is why this returns the plain radial integral: the
/// angular factors are orthonormal, so
///
/// ```text
/// S = delta(lA, lB) delta(mA, mB) * integral_0^inf r^(nA + nB) exp(-(zetaA + zetaB) r) dr
///   = delta ... * (nA + nB)! / (zetaA + zetaB)^(nA + nB + 1)
/// ```
///
/// Unnormalised, to match [`overlap_two_centre_unnormalized`].
fn overlap_one_centre_unnormalized(a: &SlaterPrimitive, b: &SlaterPrimitive) -> f64 {
    if a.l != b.l || a.m != b.m {
        return 0.0;
    }
    let total_power = a.n + b.n;
    match super::primitive::factorial(total_power) {
        Some(value) => value / (a.zeta + b.zeta).powi(total_power + 1),
        // Beyond the factorial table the caller has left the supported range.
        None => f64::NAN,
    }
}
