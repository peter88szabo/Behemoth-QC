// numerics/erf.rs
//! Fast erf(x) via Abramowitz–Stegun 7.1.26 (double precision).
//! Max abs error ~ 1.5e-7, which is typically sufficient for Boys F_m(T) + recurrences.

// A&S 7.1.26. Keep all derivative orders on the same polynomial.
const A1: f64 = 0.254_829_592;
const A2: f64 = -0.284_496_736;
const A3: f64 = 1.421_413_741;
const A4: f64 = -1.453_152_027;
const A5: f64 = 1.061_405_429;
const P: f64 = 0.327_591_1;

#[inline(always)]
pub fn erf(x: f64) -> f64 {
    // Handle edge cases up front
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return x.signum();
    }

    // Save sign, use |x|
    let sign = x.signum();
    let ax = x.abs();

    // Horner form; this is the classic “t-polynomial” with exp(-x^2)
    let t = 1.0 / (1.0 + P * ax);
    let poly = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;

    // 1 - poly * e^{-x^2}
    let y = 1.0 - poly * (-ax * ax).exp();
    sign * y
}

/// Exact derivative of this module's own `erf` approximation, not the
/// mathematically exact `2/sqrt(pi) exp(-x^2)`.
///
/// Every analytic-gradient consumer of `erf` in this codebase (the EEQ
/// Coulomb matrix, and both the EEQ and DFT-D4 coordination numbers) needs
/// its gradient to be *exactly* consistent with whatever `erf` itself
/// actually returns, not with the true error function -- otherwise a
/// finite-difference check against `erf`'s own ~1.5e-7 polynomial
/// approximation would show a spurious, unfixable mismatch. Differentiating
/// the Horner form directly (`t = 1/(1+P|x|)`, `poly(t)` a degree-5
/// polynomial in `t`, `erf = sign(x)(1 - poly(t) e^{-x^2})`) keeps this
/// function the literal derivative of the same rational/exponential
/// expression `erf` evaluates, so the two agree to machine precision under
/// finite differencing (see the test below).
#[inline(always)]
pub fn erf_derivative(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }

    let ax = x.abs();
    let t = 1.0 / (1.0 + P * ax);
    let poly = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;
    // d(poly)/d(ax) = -P t^2 * d(poly)/dt, since dt/d(ax) = -P t^2.
    let poly_dt = ((((5.0 * A5) * t + 4.0 * A4) * t + 3.0 * A3) * t + 2.0 * A2) * t + A1;
    let poly_dax = -P * t * t * poly_dt;
    // erf'(x) = d/dx[sign(x)(1 - poly e^{-x^2})], and since d|x|/dx = sign(x)
    // cancels against the outer sign(x), this is even in x -- no explicit
    // sign factor survives.
    (-ax * ax).exp() * (2.0 * ax * poly - poly_dax)
}

/// Second derivative of the implemented polynomial on the selected
/// branch. If a=|x|, t=(1+P a)^(-1) and p=p(t), then the derivative of
/// exp(-a²)(2 a p - p') is exp(-a²)[(2-4a²)p+4a p'-p'']. The result is
/// odd. The one-sided value at zero follows the sign used by erf itself.
pub(crate) fn erf_second_derivative(x: f64) -> f64 {
    if !x.is_finite() || x.abs() > 30. {
        return 0.;
    }
    let a = x.abs();
    let t = 1. / (1. + P * a);
    let p = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;
    let dp = (((5. * A5 * t + 4. * A4) * t + 3. * A3) * t + 2. * A2) * t + A1;
    let ddp = ((20. * A5 * t + 12. * A4) * t + 6. * A3) * t + 2. * A2;
    let pt = -P * t * t * dp;
    let ptt = P * P * t * t * t * (2. * dp + t * ddp);
    x.signum() * (-a * a).exp() * ((2. - 4. * a * a) * p + 4. * a * pt - ptt)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both signs and the decaying tail matter for the independent
    /// coordination and Coulomb contributions to the D4 charge response.
    #[test]
    fn curvature_matches_erf_derivative() {
        for x in [-5., -1., -0.01, 0.03, 0.6, 2., 4.] {
            let h = 1e-5;
            let fd = (erf_derivative(x + h) - erf_derivative(x - h)) / (2. * h);
            assert!((erf_second_derivative(x) - fd).abs() < 4e-10);
        }
    }

    #[test]
    fn erf_derivative_matches_finite_difference_of_erf_itself() {
        // x = 0 is excluded: `erf`'s `sign * y` split makes `erf(h)` and
        // `erf(-h)` not *exactly* antisymmetric (`poly(1)` is only equal to
        // 1 to about 1e-9, not exactly), so a centered difference right at
        // the symmetric point divides that ~1e-9 residual by `2h` and is
        // ill-conditioned there regardless of whether the analytic formula
        // is correct -- covered separately below by comparing against the
        // true erf'(0) instead of a finite difference.
        let h = 1.0e-6;
        for x in [-3.0, -1.2, -0.3, -1.0e-3, 1.0e-3, 0.3, 1.2, 3.0] {
            let numeric = (erf(x + h) - erf(x - h)) / (2.0 * h);
            let analytic = erf_derivative(x);
            assert!(
                (analytic - numeric).abs() < 1.0e-8,
                "x={x} analytic={analytic} numeric={numeric}"
            );
        }
    }

    #[test]
    fn erf_derivative_at_zero_matches_the_true_two_over_sqrt_pi() {
        let true_value = 2.0 / std::f64::consts::PI.sqrt();
        assert!(
            (erf_derivative(0.0) - true_value).abs() < 1.0e-4,
            "erf_derivative(0)={}, true 2/sqrt(pi)={true_value}",
            erf_derivative(0.0)
        );
    }

    #[test]
    fn erf_derivative_is_even_and_positive() {
        for x in [0.1, 0.5, 1.0, 2.0] {
            assert!(erf_derivative(x) > 0.0);
            assert!((erf_derivative(x) - erf_derivative(-x)).abs() < 1.0e-14);
        }
    }
}
