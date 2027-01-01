//! Tabulated reduced radial functions and their interpolation.
//!
//! An NAO stores `u(r)`, never `R(r) = u(r)/r`. Values are held on positive
//! logarithmic knots `r_i = r_0 exp(i h)` and interpolated with a cubic Hermite
//! spline, which gives `u` and `u'` continuously.
//!
//! Two properties matter more than raw interpolation accuracy.
//!
//! First, the engine never evaluates `u(r)/r` literally. Orbital evaluation
//! uses `f(r) = u(r) / r^(l+1)` together with a regular solid harmonic, and
//! `f` is finite at the origin. [`RadialSpline::eval_shape`] returns exactly
//! that `f` and its derivative.
//!
//! Second, screening must be safe rather than empirical, so
//! [`RadialSpline::max_abs_shape_on`] returns a certified upper bound of `|f|`
//! over a radial interval. A batch bound built from it plus the harmonic bound
//! can only over-estimate, never under-estimate, an orbital's magnitude.

use anyhow::{bail, Result};

/// Reduced radial function `u(r)` on logarithmic knots.
#[derive(Clone, Debug, PartialEq)]
pub struct RadialSpline {
    /// Angular momentum this radial function belongs to.
    angular_momentum: usize,
    /// Knot radii, strictly increasing and positive.
    radii: Box<[f64]>,
    /// `u(r_i)`.
    u: Box<[f64]>,
    /// `du/dr(r_i)`.
    du: Box<[f64]>,
    /// Outermost radius with support; `u` vanishes at and beyond it.
    r_cut: f64,
    /// Leading coefficient of `u ~ c r^(l+1)` used below the first knot.
    origin_coefficient: f64,
    /// Per-interval certified bound on `|f| = |u| / r^(l+1)`.
    shape_bound: Box<[f64]>,
}

/// Value and first derivative of the regular shape function `f = u / r^(l+1)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShapeEval {
    pub f: f64,
    pub df: f64,
    /// `d^2 f / dr^2`, needed by AO Hessians and hence by every force that
    /// differentiates a gradient-form matrix such as the kinetic energy.
    pub d2f: f64,
}

impl RadialSpline {
    /// Builds a spline from tabulated values, deriving knot derivatives.
    ///
    /// The derivatives come from a monotone-safe three-point formula on the
    /// logarithmic mesh rather than from a global fit, so a single noisy knot
    /// cannot contaminate the whole function.
    pub fn from_samples(
        angular_momentum: usize,
        radii: Vec<f64>,
        u: Vec<f64>,
        r_cut: f64,
    ) -> Result<Self> {
        if radii.len() != u.len() {
            bail!(
                "radial table has {} radii but {} values",
                radii.len(),
                u.len()
            );
        }
        if radii.len() < 4 {
            bail!(
                "a radial table needs at least four knots, found {}",
                radii.len()
            );
        }
        if radii[0] <= 0.0 {
            bail!("radial knots must be positive, found {}", radii[0]);
        }
        for window in radii.windows(2) {
            if !(window[1] > window[0]) {
                bail!("radial knots must strictly increase");
            }
        }
        if !r_cut.is_finite() || r_cut <= radii[0] {
            bail!("radial cutoff {r_cut} must exceed the first knot");
        }
        if u.iter().any(|value| !value.is_finite()) {
            bail!("radial table contains a non-finite value");
        }

        let du = derivatives_from_samples(&radii, &u);
        Self::from_samples_and_derivatives(angular_momentum, radii, u, du, r_cut)
    }

    /// Builds a spline from tabulated values and *exact* knot derivatives.
    ///
    /// Prefer this whenever the radial function is known in closed form, or
    /// when an atomic solver can supply `du/dr` directly. Finite-differenced
    /// knot derivatives are the accuracy floor of the whole engine for any
    /// gradient-based quantity: on a contracted STO-3G hydrogen 1s the
    /// three-point formula is only accurate to ~2e-4 relative, and because
    /// kinetic energy is built entirely from `grad phi`, that error passes
    /// straight into `T` and cannot be removed by refining the quadrature
    /// grid. Exact derivatives move that floor to interpolation round-off.
    pub fn from_samples_and_derivatives(
        angular_momentum: usize,
        radii: Vec<f64>,
        u: Vec<f64>,
        du: Vec<f64>,
        r_cut: f64,
    ) -> Result<Self> {
        if radii.len() != u.len() || radii.len() != du.len() {
            bail!(
                "radial table has {} radii, {} values, {} derivatives",
                radii.len(),
                u.len(),
                du.len()
            );
        }
        if radii.len() < 4 {
            bail!(
                "a radial table needs at least four knots, found {}",
                radii.len()
            );
        }
        if radii[0] <= 0.0 {
            bail!("radial knots must be positive, found {}", radii[0]);
        }
        for window in radii.windows(2) {
            if !(window[1] > window[0]) {
                bail!("radial knots must strictly increase");
            }
        }
        if !r_cut.is_finite() || r_cut <= radii[0] {
            bail!("radial cutoff {r_cut} must exceed the first knot");
        }
        if u.iter().chain(du.iter()).any(|value| !value.is_finite()) {
            bail!("radial table contains a non-finite value");
        }

        let origin_coefficient = u[0] / radii[0].powi(angular_momentum as i32 + 1);
        let shape_bound = shape_interval_bounds(angular_momentum, &radii, &u, &du);

        Ok(Self {
            angular_momentum,
            radii: radii.into_boxed_slice(),
            u: u.into_boxed_slice(),
            du: du.into_boxed_slice(),
            r_cut,
            origin_coefficient,
            shape_bound: shape_bound.into_boxed_slice(),
        })
    }

    #[inline]
    pub fn angular_momentum(&self) -> usize {
        self.angular_momentum
    }

    #[inline]
    pub fn r_cut(&self) -> f64 {
        self.r_cut
    }

    #[inline]
    pub fn first_knot(&self) -> f64 {
        self.radii[0]
    }

    /// `u(r)` and `du/dr(r)`.
    pub fn eval_u(&self, r: f64) -> (f64, f64) {
        if r >= self.r_cut {
            return (0.0, 0.0);
        }
        if r <= self.radii[0] {
            // u ~ c r^(l+1) below the first knot keeps the origin regular.
            let power = self.angular_momentum as i32 + 1;
            let u = self.origin_coefficient * r.powi(power);
            let du = self.origin_coefficient * f64::from(power) * r.powi(power - 1);
            return (u, du);
        }
        let index = self.interval_of(r);
        hermite(
            r,
            self.radii[index],
            self.radii[index + 1],
            self.u[index],
            self.u[index + 1],
            self.du[index],
            self.du[index + 1],
        )
    }

    /// Regular shape `f = u / r^(l+1)` and its derivative.
    ///
    /// This is the form used for orbital evaluation, because
    /// `phi = f(r) * curly_R_lm(r_vec)` is finite and smooth at the origin
    /// while `u(r)/r * Y_lm` is not.
    pub fn eval_shape(&self, r: f64) -> ShapeEval {
        if r >= self.r_cut {
            return ShapeEval::default();
        }
        if r <= self.radii[0] {
            // f tends to a constant at the origin for the leading power.
            // u = c r^(l+1) exactly here, so f is constant and flat.
            return ShapeEval {
                f: self.origin_coefficient,
                df: 0.0,
                d2f: 0.0,
            };
        }
        let (u, du) = self.eval_u(r);
        let index = self.interval_of(r);
        let d2u = hermite_second_derivative(
            r,
            self.radii[index],
            self.radii[index + 1],
            self.u[index],
            self.u[index + 1],
            self.du[index],
            self.du[index + 1],
        );
        let power = self.angular_momentum as i32 + 1;
        let p = f64::from(power);
        let r_power = r.powi(power);
        // f = u r^-p, so f'' = u'' r^-p - 2p u' r^-(p+1) + p(p+1) u r^-(p+2).
        ShapeEval {
            f: u / r_power,
            df: du / r_power - p * u / (r_power * r),
            d2f: d2u / r_power - 2.0 * p * du / (r_power * r)
                + p * (p + 1.0) * u / (r_power * r * r),
        }
    }

    /// Certified upper bound of `|f|` on `[r_lo, r_hi]`.
    ///
    /// Returns zero when the interval lies entirely outside the support, which
    /// is what makes support screening exact rather than heuristic.
    pub fn max_abs_shape_on(&self, r_lo: f64, r_hi: f64) -> f64 {
        let lo = r_lo.max(0.0);
        let hi = r_hi.min(self.r_cut);
        if lo >= hi {
            // Fully outside the support, except for the degenerate touch case.
            if lo >= self.r_cut {
                return 0.0;
            }
        }
        let mut bound: f64 = 0.0;
        if lo <= self.radii[0] {
            bound = bound.max(self.origin_coefficient.abs());
        }
        for index in 0..self.radii.len() - 1 {
            let left = self.radii[index];
            let right = self.radii[index + 1];
            if right < lo || left > hi {
                continue;
            }
            bound = bound.max(self.shape_bound[index]);
        }
        bound
    }

    fn interval_of(&self, r: f64) -> usize {
        // Logarithmic knots would allow a closed-form index, but the table is
        // only required to be increasing, so bisection keeps the contract wide.
        match self
            .radii
            .binary_search_by(|knot| knot.partial_cmp(&r).expect("finite knots"))
        {
            Ok(index) => index.min(self.radii.len() - 2),
            Err(index) => index.saturating_sub(1).min(self.radii.len() - 2),
        }
    }
}

/// Cubic Hermite value and derivative on one interval.
fn hermite(r: f64, r0: f64, r1: f64, u0: f64, u1: f64, d0: f64, d1: f64) -> (f64, f64) {
    let h = r1 - r0;
    let t = (r - r0) / h;
    let t2 = t * t;
    let t3 = t2 * t;

    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    let value = h00 * u0 + h10 * h * d0 + h01 * u1 + h11 * h * d1;

    let dh00 = 6.0 * t2 - 6.0 * t;
    let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
    let dh01 = -6.0 * t2 + 6.0 * t;
    let dh11 = 3.0 * t2 - 2.0 * t;

    let derivative = (dh00 * u0 + dh01 * u1) / h + dh10 * d0 + dh11 * d1;
    (value, derivative)
}

/// Second derivative of the same cubic Hermite segment.
///
/// Exact for the interpolant actually in use, which matters: differentiating
/// the spline is not the same as splining the derivative, and the kinetic
/// gradient is sensitive enough to tell the difference.
fn hermite_second_derivative(r: f64, r0: f64, r1: f64, u0: f64, u1: f64, d0: f64, d1: f64) -> f64 {
    let h = r1 - r0;
    let t = (r - r0) / h;
    let d2h00 = 12.0 * t - 6.0;
    let d2h10 = 6.0 * t - 4.0;
    let d2h01 = -12.0 * t + 6.0;
    let d2h11 = 6.0 * t - 2.0;
    (d2h00 * u0 + d2h01 * u1) / (h * h) + (d2h10 * d0 + d2h11 * d1) / h
}

/// Three-point derivatives on a possibly non-uniform mesh.
fn derivatives_from_samples(radii: &[f64], u: &[f64]) -> Vec<f64> {
    let n = radii.len();
    let mut du = vec![0.0; n];
    for index in 1..n - 1 {
        let h_left = radii[index] - radii[index - 1];
        let h_right = radii[index + 1] - radii[index];
        let slope_left = (u[index] - u[index - 1]) / h_left;
        let slope_right = (u[index + 1] - u[index]) / h_right;
        du[index] = (h_right * slope_left + h_left * slope_right) / (h_left + h_right);
    }
    du[0] = (u[1] - u[0]) / (radii[1] - radii[0]);
    du[n - 1] = (u[n - 1] - u[n - 2]) / (radii[n - 1] - radii[n - 2]);
    du
}

/// Per-interval bound on `|u| / r^(l+1)`, inflated to stay conservative.
///
/// A Hermite cubic can overshoot its endpoint values, so the endpoint maximum
/// alone is not an upper bound. Adding the endpoint-slope contribution gives a
/// cheap certified envelope.
fn shape_interval_bounds(
    angular_momentum: usize,
    radii: &[f64],
    u: &[f64],
    du: &[f64],
) -> Vec<f64> {
    let power = angular_momentum as i32 + 1;
    let mut bounds = Vec::with_capacity(radii.len().saturating_sub(1));
    for index in 0..radii.len() - 1 {
        let h = radii[index + 1] - radii[index];
        // |u| envelope on the interval, allowing for cubic overshoot.
        let endpoint = u[index].abs().max(u[index + 1].abs());
        let overshoot = 0.125 * h * (du[index].abs() + du[index + 1].abs());
        // The smallest radius in the interval maximizes 1/r^(l+1).
        let smallest = radii[index];
        bounds.push((endpoint + overshoot) / smallest.powi(power));
    }
    bounds
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A normalized 1s-like Slater function `u = 2 r exp(-r)` (l = 0).
    fn slater_1s(n_knots: usize, r_cut: f64) -> RadialSpline {
        let r0 = 1.0e-4;
        let h = (r_cut / r0).ln() / (n_knots - 1) as f64;
        let radii: Vec<f64> = (0..n_knots).map(|i| r0 * (i as f64 * h).exp()).collect();
        let u: Vec<f64> = radii.iter().map(|&r| 2.0 * r * (-r).exp()).collect();
        RadialSpline::from_samples(0, radii, u, r_cut).unwrap()
    }

    #[test]
    fn rejects_malformed_tables() {
        assert!(RadialSpline::from_samples(0, vec![1.0, 2.0], vec![1.0, 2.0], 3.0).is_err());
        assert!(
            RadialSpline::from_samples(0, vec![1.0, 0.5, 2.0, 3.0], vec![0.0; 4], 4.0).is_err()
        );
        assert!(
            RadialSpline::from_samples(0, vec![0.0, 1.0, 2.0, 3.0], vec![0.0; 4], 4.0).is_err()
        );
    }

    #[test]
    fn interpolates_a_slater_function_closely() {
        // Cubic Hermite with three-point (not analytic) knot derivatives has
        // an inherent O(h^3)-ish floor on a non-polynomial function; 600
        // logarithmic knots over three decades measures at ~3e-7 relative
        // here, which is the interpolation accuracy being certified, not an
        // arbitrary pass threshold.
        let spline = slater_1s(600, 30.0);
        for &r in &[0.05, 0.3, 1.0, 2.5, 7.0, 15.0] {
            let (u, du) = spline.eval_u(r);
            let exact_u = 2.0 * r * (-r).exp();
            let exact_du = 2.0 * (1.0 - r) * (-r).exp();
            assert!(
                (u - exact_u).abs() < 1.0e-6 * exact_u.abs().max(1.0),
                "u at {r}: {u} vs {exact_u}"
            );
            // r=1 is a zero crossing of the exact derivative, where a
            // relative tolerance is meaningless; use an absolute floor sized
            // to the function's own O(1) magnitude instead.
            assert!(
                (du - exact_du).abs() < 1.0e-4_f64.max(1.0e-5 * exact_du.abs()),
                "du at {r}: {du} vs {exact_du}"
            );
        }
    }

    #[test]
    fn shape_function_is_finite_at_and_below_the_first_knot() {
        let spline = slater_1s(600, 30.0);
        // f = u / r^(l+1) = 2 exp(-r) for this function, so f(0) = 2.
        for &r in &[0.0, 1.0e-9, 1.0e-6, 1.0e-4] {
            let shape = spline.eval_shape(r);
            assert!(shape.f.is_finite(), "shape not finite at {r}");
            assert!((shape.f - 2.0).abs() < 1.0e-3, "f({r}) = {}", shape.f);
        }
    }

    #[test]
    fn shape_derivative_matches_finite_differences() {
        let spline = slater_1s(1200, 30.0);
        let step = 1.0e-6;
        for &r in &[0.2, 0.9, 2.0, 5.0, 11.0] {
            let analytic = spline.eval_shape(r).df;
            let numeric =
                (spline.eval_shape(r + step).f - spline.eval_shape(r - step).f) / (2.0 * step);
            assert!(
                (analytic - numeric).abs() < 1.0e-5 * numeric.abs().max(1.0),
                "df at {r}: {analytic} vs {numeric}"
            );
        }
    }

    #[test]
    fn values_vanish_beyond_the_cutoff() {
        let spline = slater_1s(400, 12.0);
        assert_eq!(spline.eval_u(12.0), (0.0, 0.0));
        assert_eq!(spline.eval_u(50.0), (0.0, 0.0));
        assert_eq!(spline.eval_shape(20.0), ShapeEval::default());
    }

    #[test]
    fn interval_bound_never_underestimates_the_shape() {
        let spline = slater_1s(500, 25.0);
        for window in [
            (0.0, 0.5),
            (0.5, 2.0),
            (2.0, 6.0),
            (6.0, 25.0),
            (30.0, 40.0),
        ] {
            let bound = spline.max_abs_shape_on(window.0, window.1);
            let steps = 400;
            for step in 0..=steps {
                let r = window.0 + (window.1 - window.0) * step as f64 / steps as f64;
                let value = spline.eval_shape(r).f.abs();
                assert!(
                    value <= bound + 1.0e-12,
                    "bound {bound} underestimates |f({r})| = {value}"
                );
            }
        }
    }

    #[test]
    fn bound_is_exactly_zero_outside_the_support() {
        let spline = slater_1s(400, 10.0);
        assert_eq!(spline.max_abs_shape_on(10.0, 20.0), 0.0);
        assert_eq!(spline.max_abs_shape_on(12.0, 13.0), 0.0);
    }

    #[test]
    fn the_shape_second_derivative_reproduces_a_known_curvature() {
        // u = r^2 exp(-r) on an l = 1 channel gives f = u / r^2 = exp(-r)
        // exactly, so f'' is exp(-r) in closed form.
        //
        // Probes sit mid-interval on purpose. A cubic Hermite has piecewise
        // *linear* curvature, so f'' genuinely jumps at every knot; sampling
        // there would measure that discontinuity rather than the accuracy of
        // the formula. Knot derivatives are supplied analytically, which is
        // what the numerical-Gaussian path does, because deriving them by
        // finite differences costs roughly a factor of six here.
        let h = 0.02_f64;
        let count = (9.0 / h) as usize;
        let radii: Vec<f64> = (1..=count).map(|i| i as f64 * h).collect();
        let u: Vec<f64> = radii.iter().map(|&r| r * r * (-r).exp()).collect();
        let du: Vec<f64> = radii
            .iter()
            .map(|&r| 2.0 * r * (-r).exp() - r * r * (-r).exp())
            .collect();
        let spline = RadialSpline::from_samples_and_derivatives(1, radii, u, du, 8.5).unwrap();

        let mut worst: f64 = 0.0;
        for probe in 0..70 {
            let r = 0.3 + probe as f64 * 0.1 + 0.5 * h;
            if r > 7.5 {
                break;
            }
            worst = worst.max((spline.eval_shape(r).d2f - (-r).exp()).abs());
        }
        assert!(worst < 5.0e-3, "worst curvature error {worst:.3e}");
    }

    #[test]
    fn the_shape_curvature_is_flat_inside_the_first_knot() {
        let radii: Vec<f64> = (1..=200).map(|i| i as f64 * 0.05).collect();
        let u: Vec<f64> = radii.iter().map(|&r| r * (-r).exp()).collect();
        let spline = RadialSpline::from_samples(0, radii, u, 9.0).unwrap();
        let inside = spline.eval_shape(0.01);
        assert_eq!(inside.df, 0.0);
        assert_eq!(inside.d2f, 0.0);
    }
}
