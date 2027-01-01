//! Radial Poisson solve for atom-centered auxiliary functions.
//!
//! An auxiliary function `P = xi(r)/r * Y_LM` has the Coulomb potential
//!
//! ```text
//! Q(r) = q_L(r)/r * Y_LM,
//! ```
//!
//! and the Laplace expansion of `1/|r - r'|` reduces the three-dimensional
//! integral to one dimension:
//!
//! ```text
//! q_L(r) = 4 pi / (2L+1) * [ r^-L  integral_0^r    s^(L+1) xi(s) ds
//!                          + r^(L+1) integral_r^rc s^-L     xi(s) ds ].
//! ```
//!
//! This is what makes auxiliary NAOs practical: one forward and one backward
//! cumulative quadrature give the potential at every mesh point in linear
//! time, with no three-dimensional integration anywhere.
//!
//! # Mesh and accuracy
//!
//! The mesh must be the logarithmic one used everywhere else, `r_i = r_0 e^(ih)`.
//! Substituting `t = ln r` makes the mesh uniform in `t` and turns each
//! integral into `integral g(r(t)) r(t) dt`, so a fourth-order cumulative
//! Newton-Cotes rule applies directly. Cumulative *trapezoid* would be second
//! order and is not accurate enough for a Coulomb metric.
//!
//! # Far field
//!
//! Beyond the support radius the potential is exactly multipolar,
//!
//! ```text
//! q_L(r) = 4 pi / (2L+1) * M_L / r^L,     M_L = integral_0^rc s^(L+1) xi(s) ds,
//! ```
//!
//! which is both the correct tail and a safe screening bound. Note this is
//! `q_L`, so the potential itself `Q = q_L/r * Y_LM` falls off as `r^-(L+1)`.

use super::log_mesh::{lagrange_cubic, stencil};
use anyhow::{bail, Result};

/// Coulomb potential of one radial auxiliary channel.
#[derive(Clone, Debug, PartialEq)]
pub struct RadialCoulomb {
    ell: usize,
    radii: Box<[f64]>,
    /// `q_L(r_i)`, the reduced potential.
    q: Box<[f64]>,
    /// `M_L = integral s^(L+1) xi ds`, the multipole moment.
    multipole_moment: f64,
    r_cut: f64,
    /// Uniform spacing of `ln r`, which the interpolator relies on.
    log_step: f64,
}

impl RadialCoulomb {
    /// Solves the radial Poisson equation for `xi` sampled on `radii`.
    ///
    /// `radii` must be the logarithmic mesh; `xi` is the reduced product
    /// `xi = u_1 u_2 / r` for an on-site AO product, or any reduced auxiliary
    /// radial function.
    pub fn solve(ell: usize, radii: &[f64], xi: &[f64]) -> Result<Self> {
        if radii.len() != xi.len() {
            bail!(
                "radial Poisson got {} radii but {} values",
                radii.len(),
                xi.len()
            );
        }
        if radii.len() < 6 {
            bail!("radial Poisson needs at least six mesh points");
        }
        if radii[0] <= 0.0 {
            bail!("radial Poisson needs strictly positive radii");
        }
        let step = (radii[1] / radii[0]).ln();
        if !(step > 0.0) || !step.is_finite() {
            bail!("radial Poisson needs a logarithmic mesh");
        }
        for window in radii.windows(2) {
            let local = (window[1] / window[0]).ln();
            if (local - step).abs() > 1.0e-9 * step {
                bail!("radial Poisson mesh is not uniformly logarithmic");
            }
        }
        if xi.iter().any(|value| !value.is_finite()) {
            bail!("radial Poisson received a non-finite value");
        }

        let l = ell as i32;
        // Integrands transformed to the uniform log variable: dr = r dt.
        let inner: Vec<f64> = radii
            .iter()
            .zip(xi)
            .map(|(&r, &value)| r.powi(l + 1) * value * r)
            .collect();
        let outer: Vec<f64> = radii
            .iter()
            .zip(xi)
            .map(|(&r, &value)| r.powi(-l) * value * r)
            .collect();

        let mut prefix = cumulative_forward(&inner, step);
        let suffix = cumulative_backward(&outer, step);

        // Contribution from 0 to the first knot. Near the origin
        // xi ~ c r^p, so s^(L+1) xi ~ c r^(L+1+p) integrates analytically.
        // Using the leading power measured from the first two samples keeps
        // this consistent with whatever function was supplied.
        let origin_tail = origin_contribution(radii, xi, l);
        for value in prefix.iter_mut() {
            *value += origin_tail;
        }

        let prefactor = 4.0 * std::f64::consts::PI / (2.0 * ell as f64 + 1.0);
        let q: Vec<f64> = radii
            .iter()
            .enumerate()
            .map(|(index, &r)| {
                prefactor * (r.powi(-l) * prefix[index] + r.powi(l + 1) * suffix[index])
            })
            .collect();

        let multipole_moment = *prefix.last().expect("non-empty mesh");
        let r_cut = *radii.last().expect("non-empty mesh");

        Ok(Self {
            ell,
            radii: radii.to_vec().into_boxed_slice(),
            q: q.into_boxed_slice(),
            multipole_moment,
            r_cut,
            log_step: step,
        })
    }

    #[inline]
    pub fn angular_momentum(&self) -> usize {
        self.ell
    }

    /// `M_L`, the multipole moment that sets the far field.
    #[inline]
    pub fn multipole_moment(&self) -> f64 {
        self.multipole_moment
    }

    #[inline]
    pub fn r_cut(&self) -> f64 {
        self.r_cut
    }

    /// The reduced potential `q_L(r)`.
    ///
    /// Outside the support this switches to the exact multipolar tail rather
    /// than extrapolating the mesh.
    pub fn q(&self, r: f64) -> f64 {
        self.q_and_derivative(r).0
    }

    /// `q_L(r)` together with `dq_L/dr`.
    ///
    /// Both come from the same interpolant, so a force built on the derivative
    /// is consistent with the energy built on the value.
    pub fn q_and_derivative(&self, r: f64) -> (f64, f64) {
        let prefactor = 4.0 * std::f64::consts::PI / (2.0 * self.ell as f64 + 1.0);
        if r >= self.r_cut {
            // Pure multipole tail: q = pref * M / r^L.
            let ell = self.ell as f64;
            let value = prefactor * self.multipole_moment / r.powi(self.ell as i32);
            return (value, -ell * value / r);
        }
        if r <= self.radii[0] {
            return (self.q[0], 0.0);
        }
        // The mesh is uniform in ln r, so a four-point Lagrange cubic on that
        // variable is both cheap and fourth-order. Linear interpolation here
        // costs roughly seven digits and would dominate the Poisson error.
        let (base, x) = stencil(r, self.radii[0], self.log_step, self.q.len());
        let (value, d_dx) = lagrange_cubic(
            x,
            self.q[base],
            self.q[base + 1],
            self.q[base + 2],
            self.q[base + 3],
        );
        // x = ln(r / r0) / h, so dx/dr = 1 / (r h).
        (value, d_dx / (r * self.log_step))
    }

    /// The full radial potential factor, `Q = potential(r) * Y_LM`.
    ///
    /// Equals `q_L(r) / r`, evaluated so that it stays finite at the origin.
    pub fn potential(&self, r: f64) -> f64 {
        if r <= self.radii[0] {
            return self.q[0] / self.radii[0];
        }
        self.q(r) / r
    }

    /// `d/dr` of [`Self::potential`].
    ///
    /// Flat inside the first tabulated radius, matching the constant value
    /// used there.
    pub fn potential_derivative(&self, r: f64) -> f64 {
        if r <= self.radii[0] {
            return 0.0;
        }
        let (q, dq) = self.q_and_derivative(r);
        dq / r - q / (r * r)
    }

    /// Certified upper bound of `|Q|` at and beyond `r`, from the far field.
    pub fn far_field_bound(&self, r: f64) -> f64 {
        if r < self.r_cut {
            return f64::INFINITY;
        }
        let prefactor = 4.0 * std::f64::consts::PI / (2.0 * self.ell as f64 + 1.0);
        (prefactor * self.multipole_moment).abs() / r.powi(self.ell as i32 + 1)
    }
}

/// Integrates a function sampled on a uniformly logarithmic mesh.
///
/// Substituting `t = ln r` turns `integral f dr` into `integral f(r) r dt` on
/// a uniform mesh, so the same fourth-order rule used by the Poisson solve
/// applies. This is the inner product the on-site Coulomb metric needs.
///
/// The integral runs over the sampled range `[radii[0], radii.last()]`, not
/// from zero. That is the intended behaviour for auxiliary work, where every
/// integrand carries `xi ~ r^(l1+l2+1)` and so vanishes at the origin, but a
/// caller integrating a function that is finite at `r = 0` must account for
/// the omitted inner sliver itself.
pub fn integrate_on_log_mesh(radii: &[f64], values: &[f64]) -> Result<f64> {
    if radii.len() != values.len() {
        bail!(
            "log-mesh integration got {} radii but {} values",
            radii.len(),
            values.len()
        );
    }
    if radii.len() < 4 {
        bail!("log-mesh integration needs at least four points");
    }
    let step = (radii[1] / radii[0]).ln();
    if !(step > 0.0) || !step.is_finite() {
        bail!("log-mesh integration needs a logarithmic mesh");
    }
    let transformed: Vec<f64> = radii
        .iter()
        .zip(values)
        .map(|(&r, &value)| value * r)
        .collect();
    Ok(*cumulative_forward(&transformed, step)
        .last()
        .expect("non-empty mesh"))
}

/// Leading-order analytic integral of `s^(L+1) xi` from zero to the first knot.
fn origin_contribution(radii: &[f64], xi: &[f64], l: i32) -> f64 {
    // Estimate the local power from the first two samples: xi ~ c r^p.
    let (r0, r1) = (radii[0], radii[1]);
    let (x0, x1) = (xi[0], xi[1]);
    if x0 == 0.0 || x1 == 0.0 || x0.signum() != x1.signum() {
        return 0.0;
    }
    let power = (x1 / x0).abs().ln() / (r1 / r0).ln();
    let exponent = f64::from(l + 1) + power;
    if !(exponent > -1.0) || !exponent.is_finite() {
        return 0.0;
    }
    // integral_0^r0 c s^(L+1+p) ds = xi(r0) r0^(L+2+p) / (L+2+p)
    x0 * r0.powi(l + 1) * r0 / (exponent + 1.0)
}

/// Fourth-order cumulative integral on a uniformly spaced mesh.
///
/// `out[i]` approximates the integral from the first sample to sample `i`.
/// The interior rule integrates the cubic through four surrounding points over
/// the middle interval; the ends use the matching one-sided cubic rule.
fn cumulative_forward(values: &[f64], step: f64) -> Vec<f64> {
    let n = values.len();
    let mut out = vec![0.0; n];
    for index in 0..n - 1 {
        out[index + 1] = out[index] + interval_integral(values, index, step);
    }
    out
}

/// Fourth-order cumulative integral taken from the far end inward.
///
/// `out[i]` approximates the integral from sample `i` to the last sample.
fn cumulative_backward(values: &[f64], step: f64) -> Vec<f64> {
    let n = values.len();
    let mut out = vec![0.0; n];
    for index in (0..n - 1).rev() {
        out[index] = out[index + 1] + interval_integral(values, index, step);
    }
    out
}

/// Integral of the sampled function over `[i, i+1]`, fourth-order accurate.
#[inline]
fn interval_integral(values: &[f64], index: usize, step: f64) -> f64 {
    let n = values.len();
    if n < 4 {
        // Not enough samples for a cubic rule; fall back to the trapezoid.
        return 0.5 * step * (values[index] + values[index + 1]);
    }
    if index == 0 {
        // Forward cubic over the first interval.
        step / 24.0 * (9.0 * values[0] + 19.0 * values[1] - 5.0 * values[2] + values[3])
    } else if index == n - 2 {
        // Mirror of the forward rule over the last interval.
        step / 24.0
            * (9.0 * values[n - 1] + 19.0 * values[n - 2] - 5.0 * values[n - 3] + values[n - 4])
    } else {
        // Centred cubic over the middle interval.
        step / 24.0
            * (-values[index - 1] + 13.0 * values[index] + 13.0 * values[index + 1]
                - values[index + 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn log_mesh(r0: f64, r_cut: f64, count: usize) -> Vec<f64> {
        let step = (r_cut / r0).ln() / (count - 1) as f64;
        (0..count).map(|i| r0 * (i as f64 * step).exp()).collect()
    }

    #[test]
    fn cumulative_rules_integrate_cubics_exactly() {
        // The interior and boundary rules are both exact through cubics.
        let n = 40;
        let step = 0.05;
        for degree in 0..=3u32 {
            let values: Vec<f64> = (0..n)
                .map(|i| (i as f64 * step).powi(degree as i32))
                .collect();
            let forward = cumulative_forward(&values, step);
            for index in [1usize, 5, 20, n - 1] {
                let t = index as f64 * step;
                let exact = t.powi(degree as i32 + 1) / f64::from(degree + 1);
                assert!(
                    (forward[index] - exact).abs() < 1.0e-12 * exact.abs().max(1.0),
                    "degree {degree} at index {index}: {} vs {exact}",
                    forward[index]
                );
            }
        }
    }

    #[test]
    fn backward_and_forward_cumulatives_are_consistent() {
        let n = 50;
        let step = 0.03;
        let values: Vec<f64> = (0..n).map(|i| (-(i as f64) * step).exp()).collect();
        let forward = cumulative_forward(&values, step);
        let backward = cumulative_backward(&values, step);
        let total = *forward.last().unwrap();
        for index in 0..n {
            assert!(
                (forward[index] + backward[index] - total).abs() < 1.0e-12 * total,
                "split at {index} does not reconstruct the total"
            );
        }
    }

    /// A normalized spherical Gaussian charge distribution has the exact
    /// Coulomb potential `erf(sqrt(alpha) r) / r`.
    ///
    /// Writing that density as `P = xi(r)/r * Y_00` requires
    /// `xi(r) = r * rho(r) * sqrt(4 pi)`.
    #[test]
    fn gaussian_charge_reproduces_the_analytic_error_function_potential() {
        let alpha = 1.7_f64;
        let r_cut = 12.0;
        let radii = log_mesh(1.0e-6, r_cut, 1400);
        let xi: Vec<f64> = radii
            .iter()
            .map(|&r| {
                let density = (alpha / PI).powf(1.5) * (-alpha * r * r).exp();
                r * density * (4.0 * PI).sqrt()
            })
            .collect();

        let solution = RadialCoulomb::solve(0, &radii, &xi).unwrap();

        // The potential of the distribution is Q = q_0(r)/r * Y_00.
        let y00 = (4.0 * PI).sqrt().recip();
        for &r in &[0.05, 0.2, 0.7, 1.5, 3.0, 6.0] {
            let numeric = solution.potential(r) * y00;
            let exact = libm_erf(alpha.sqrt() * r) / r;
            // ~2e-9 relative is the measured accuracy of the whole chain:
            // fourth-order cumulative quadrature plus cubic interpolation of
            // q on the log mesh.
            assert!(
                (numeric - exact).abs() < 1.0e-8 * exact.abs().max(1.0),
                "r={r}: {numeric} vs {exact}"
            );
        }
    }

    #[test]
    fn total_charge_appears_as_the_monopole_far_field() {
        let alpha = 2.3_f64;
        let r_cut = 10.0;
        let radii = log_mesh(1.0e-6, r_cut, 1200);
        let xi: Vec<f64> = radii
            .iter()
            .map(|&r| {
                let density = (alpha / PI).powf(1.5) * (-alpha * r * r).exp();
                r * density * (4.0 * PI).sqrt()
            })
            .collect();
        let solution = RadialCoulomb::solve(0, &radii, &xi).unwrap();

        // Unit charge, so the far field must be exactly 1/r.
        let y00 = (4.0 * PI).sqrt().recip();
        for &r in &[10.0, 25.0, 100.0] {
            let numeric = solution.potential(r) * y00;
            assert!(
                (numeric - 1.0 / r).abs() < 1.0e-10,
                "far field at {r}: {numeric} vs {}",
                1.0 / r
            );
        }
    }

    #[test]
    fn higher_multipoles_match_a_closed_form_case() {
        // For xi supported inside r_cut, the far field must be
        // q_L(r) = 4 pi M_L / (2L+1) r^L exactly.
        let r_cut = 8.0;
        let radii = log_mesh(1.0e-6, r_cut, 1000);
        for ell in 1..=3usize {
            let xi: Vec<f64> = radii
                .iter()
                .map(|&r| r.powi(ell as i32 + 1) * (-1.3 * r * r).exp())
                .collect();
            let solution = RadialCoulomb::solve(ell, &radii, &xi).unwrap();
            let prefactor = 4.0 * PI / (2.0 * ell as f64 + 1.0);
            for &r in &[9.0_f64, 20.0, 60.0] {
                let expected = prefactor * solution.multipole_moment() / r.powi(ell as i32);
                assert!(
                    (solution.q(r) - expected).abs() < 1.0e-12 * expected.abs().max(1.0),
                    "l={ell} r={r}"
                );
            }
        }
    }

    #[test]
    fn potential_is_finite_at_and_below_the_first_knot() {
        let radii = log_mesh(1.0e-6, 6.0, 800);
        let xi: Vec<f64> = radii.iter().map(|&r| r * (-r * r).exp()).collect();
        let solution = RadialCoulomb::solve(0, &radii, &xi).unwrap();
        for &r in &[0.0, 1.0e-12, 1.0e-8, 1.0e-6] {
            assert!(solution.potential(r).is_finite(), "not finite at {r}");
        }
    }

    #[test]
    fn far_field_bound_dominates_the_true_potential() {
        let r_cut = 7.0;
        let radii = log_mesh(1.0e-6, r_cut, 900);
        let xi: Vec<f64> = radii.iter().map(|&r| r * (-0.8 * r * r).exp()).collect();
        let solution = RadialCoulomb::solve(0, &radii, &xi).unwrap();
        for &r in &[7.0, 12.0, 40.0] {
            let bound = solution.far_field_bound(r);
            let actual = solution.potential(r).abs();
            assert!(
                bound >= actual - 1.0e-14,
                "bound {bound} < |Q| {actual} at {r}"
            );
        }
        assert_eq!(solution.far_field_bound(1.0), f64::INFINITY);
    }

    #[test]
    fn log_mesh_integration_matches_closed_form_integrals() {
        let radii = log_mesh(1.0e-7, 30.0, 1500);
        // integral_0^inf r^2 exp(-r) dr = 2, sampled from a tiny inner radius.
        let values: Vec<f64> = radii.iter().map(|&r| r * r * (-r).exp()).collect();
        let numeric = integrate_on_log_mesh(&radii, &values).unwrap();
        assert!((numeric - 2.0).abs() < 1.0e-9, "got {numeric}");

        // integral_0^inf r^3 exp(-r^2) dr = 1/2, another vanishing integrand.
        let values: Vec<f64> = radii.iter().map(|&r| r * r * r * (-r * r).exp()).collect();
        let numeric = integrate_on_log_mesh(&radii, &values).unwrap();
        assert!((numeric - 0.5).abs() < 1.0e-10, "got {numeric}");
    }

    #[test]
    fn log_mesh_integration_excludes_the_region_below_the_first_radius() {
        // Documented behaviour: an integrand that does not vanish at the
        // origin loses the [0, r_0] sliver, which is exactly r_0 here.
        let r0 = 1.0e-7;
        let radii = log_mesh(r0, 30.0, 1500);
        let values: Vec<f64> = radii.iter().map(|&r| (-2.0 * r * r).exp()).collect();
        let numeric = integrate_on_log_mesh(&radii, &values).unwrap();
        let full = 0.5 * (PI / 2.0).sqrt();
        assert!(
            ((full - numeric) - r0).abs() < 1.0e-12,
            "missing sliver {} is not r_0 = {r0}",
            full - numeric
        );
    }

    #[test]
    fn rejects_a_non_logarithmic_mesh() {
        let radii: Vec<f64> = (1..=20).map(|i| i as f64 * 0.1).collect();
        let xi = vec![1.0; radii.len()];
        assert!(RadialCoulomb::solve(0, &radii, &xi).is_err());
    }

    #[test]
    fn rejects_mismatched_input() {
        let radii = log_mesh(1.0e-5, 5.0, 40);
        assert!(RadialCoulomb::solve(0, &radii, &[1.0, 2.0]).is_err());
        assert!(RadialCoulomb::solve(0, &radii[..3], &[1.0, 2.0, 3.0]).is_err());
    }

    /// Minimal error function, accurate enough for the potential comparison.
    fn libm_erf(x: f64) -> f64 {
        // Abramowitz and Stegun 7.1.26 is only ~1e-7; use a series/continued
        // fraction split for the accuracy this test needs.
        if x < 0.0 {
            return -libm_erf(-x);
        }
        if x < 2.0 {
            // Maclaurin series, converges quickly for moderate x.
            let mut term = x * 2.0 / PI.sqrt();
            let mut sum = term;
            for n in 1..200 {
                term *= -x * x / n as f64;
                let contribution = term / (2 * n + 1) as f64;
                sum += contribution;
                if contribution.abs() < 1.0e-18 * sum.abs().max(1.0) {
                    break;
                }
            }
            sum
        } else {
            1.0 - libm_erfc_large(x)
        }
    }

    fn libm_erfc_large(x: f64) -> f64 {
        // Lentz continued fraction for erfc, valid for x >= 2.
        let mut f = 1.0e-300_f64;
        let mut c = f;
        let mut d = 0.0_f64;
        for n in 1..300 {
            let (a, b) = if n == 1 {
                (1.0, x)
            } else {
                (0.5 * (n - 1) as f64, if n % 2 == 0 { x } else { x })
            };
            d = b + a * d;
            if d.abs() < 1.0e-300 {
                d = 1.0e-300;
            }
            c = b + a / c;
            if c.abs() < 1.0e-300 {
                c = 1.0e-300;
            }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1.0e-17 {
                break;
            }
        }
        (-x * x).exp() / PI.sqrt() * f
    }
}
