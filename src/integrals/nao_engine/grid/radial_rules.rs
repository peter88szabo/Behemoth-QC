//! Radial quadrature rules for atom-centered grids.
//!
//! The default is the Mura-Knowles Log3 mapping, which pushes points toward the
//! nucleus where all-electron radial structure lives while keeping a finite
//! node count out to the tail:
//!
//! ```text
//! r(x) = -alpha ln(1 - x^3),   dr/dx = 3 alpha x^2 / (1 - x^3),   0 < x < 1.
//! ```
//!
//! Gauss-Legendre nodes on `(0,1)` supply `x_s` and `w_s`, and the volume
//! weight carried into three dimensions is `w_s r_s^2 dr/dx`.
//!
//! `alpha` is element and profile dependent, not a universal constant.

use anyhow::{bail, Result};

/// One radius and its `r^2 dr` quadrature weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialPoint {
    pub radius: f64,
    /// Volume weight, already including `r^2 dr/dx`.
    pub weight: f64,
}

/// Radial mapping used to place shells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum NaoRadialRule {
    /// Mura-Knowles Log3 mapping.
    #[default]
    MuraKnowlesLog3,
}

impl NaoRadialRule {
    pub const fn name(self) -> &'static str {
        match self {
            Self::MuraKnowlesLog3 => "Mura-Knowles Log3",
        }
    }
}

/// Builds the radial shells of one atom.
pub fn radial_shells(
    rule: NaoRadialRule,
    shell_count: usize,
    alpha: f64,
) -> Result<Vec<RadialPoint>> {
    if shell_count == 0 {
        bail!("a radial rule needs at least one shell");
    }
    if !(alpha > 0.0) || !alpha.is_finite() {
        bail!("radial scale alpha must be finite and positive, found {alpha}");
    }
    match rule {
        NaoRadialRule::MuraKnowlesLog3 => Ok(mura_knowles(shell_count, alpha)),
    }
}

fn mura_knowles(shell_count: usize, alpha: f64) -> Vec<RadialPoint> {
    gauss_legendre_unit_interval(shell_count)
        .into_iter()
        .filter_map(|(x, weight)| {
            let one_minus = 1.0 - x * x * x;
            let radius = -alpha * one_minus.ln();
            let dr_dx = 3.0 * alpha * x * x / one_minus;
            // At large shell counts the innermost node underflows: x^3 rounds
            // to zero, so ln(1) gives radius exactly zero. Such a node carries
            // no volume weight, but a singular operator would evaluate Z/0
            // there and poison the sum with an infinity, so drop it outright.
            let usable = radius > 0.0
                && radius.is_finite()
                && dr_dx.is_finite()
                && (weight * radius * radius * dr_dx).is_finite();
            usable.then_some(RadialPoint {
                radius,
                weight: weight * radius * radius * dr_dx,
            })
        })
        .collect()
}

/// Gauss-Legendre nodes and weights mapped from `[-1,1]` onto `(0,1)`.
///
/// Nodes come from Newton iteration on the Legendre polynomial, which is
/// standard and converges in a handful of steps for the orders used here.
pub fn gauss_legendre_unit_interval(count: usize) -> Vec<(f64, f64)> {
    let mut nodes = Vec::with_capacity(count);
    let n = count as f64;
    for index in 0..count {
        // Chebyshev starting guess for the (index+1)-th root on [-1, 1].
        let mut x = (std::f64::consts::PI * (index as f64 + 0.75) / (n + 0.5)).cos();
        for _ in 0..100 {
            let (value, derivative) = legendre_and_derivative(count, x);
            let step = value / derivative;
            x -= step;
            if step.abs() < 1.0e-15 {
                break;
            }
        }
        let (_, derivative) = legendre_and_derivative(count, x);
        let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
        // Map [-1,1] onto (0,1).
        nodes.push(((1.0 - x) * 0.5, weight * 0.5));
    }
    nodes.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite nodes"));
    nodes
}

/// Legendre polynomial `P_n(x)` and its derivative, by upward recurrence.
fn legendre_and_derivative(order: usize, x: f64) -> (f64, f64) {
    let mut previous = 1.0_f64;
    let mut current = x;
    if order == 0 {
        return (1.0, 0.0);
    }
    for step in 2..=order {
        let k = step as f64;
        let next = ((2.0 * k - 1.0) * x * current - (k - 1.0) * previous) / k;
        previous = current;
        current = next;
    }
    let derivative = order as f64 * (x * current - previous) / (x * x - 1.0);
    (current, derivative)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_legendre_integrates_polynomials_exactly() {
        // An n-point rule is exact through degree 2n-1.
        for count in 2..=12usize {
            let nodes = gauss_legendre_unit_interval(count);
            let weight_sum: f64 = nodes.iter().map(|(_, w)| w).sum();
            assert!(
                (weight_sum - 1.0).abs() < 1.0e-13,
                "weights sum to {weight_sum}"
            );

            for degree in 0..(2 * count - 1) {
                let numeric: f64 = nodes.iter().map(|(x, w)| w * x.powi(degree as i32)).sum();
                let exact = 1.0 / (degree as f64 + 1.0);
                assert!(
                    (numeric - exact).abs() < 1.0e-12,
                    "n={count} degree={degree}: {numeric} vs {exact}"
                );
            }
        }
    }

    #[test]
    fn nodes_lie_strictly_inside_the_unit_interval() {
        for count in [4usize, 17, 40] {
            for (x, weight) in gauss_legendre_unit_interval(count) {
                assert!(x > 0.0 && x < 1.0, "node {x} outside (0,1)");
                assert!(weight > 0.0, "non-positive weight {weight}");
            }
        }
    }

    #[test]
    fn radial_rule_rejects_invalid_input() {
        assert!(radial_shells(NaoRadialRule::MuraKnowlesLog3, 0, 1.0).is_err());
        assert!(radial_shells(NaoRadialRule::MuraKnowlesLog3, 10, 0.0).is_err());
        assert!(radial_shells(NaoRadialRule::MuraKnowlesLog3, 10, f64::NAN).is_err());
    }

    #[test]
    fn radii_are_positive_increasing_and_finite() {
        let shells = radial_shells(NaoRadialRule::MuraKnowlesLog3, 60, 1.4).unwrap();
        assert_eq!(shells.len(), 60);
        assert!(shells.iter().all(|point| point.radius > 0.0));
        for window in shells.windows(2) {
            assert!(window[0].radius > 0.0);
            assert!(window[1].radius > window[0].radius);
        }
        assert!(shells
            .iter()
            .all(|point| point.weight.is_finite() && point.weight > 0.0));
    }

    #[test]
    fn radial_rule_integrates_a_normalized_exponential_density() {
        // integral_0^inf 4 pi r^2 * (exp(-2r)/pi) dr = 1 for a hydrogen 1s density.
        let shells = radial_shells(NaoRadialRule::MuraKnowlesLog3, 120, 1.0).unwrap();
        let integral: f64 = shells
            .iter()
            .map(|point| {
                4.0 * std::f64::consts::PI * point.weight * (-2.0 * point.radius).exp()
                    / std::f64::consts::PI
            })
            .sum();
        // A 120-point Gauss-Legendre rule on the Log3-mapped exponential
        // measures at ~1e-6; this is the quadrature accuracy at that node
        // count, not an unconverged result (see the refinement test below).
        assert!((integral - 1.0).abs() < 1.0e-5, "integral = {integral}");
    }

    #[test]
    fn very_large_shell_counts_never_emit_a_zero_radius() {
        // The innermost Gauss-Legendre node underflows the Log3 map at high
        // order; a zero radius would make any 1/r operator infinite.
        for count in [480usize, 960, 1600] {
            let shells = radial_shells(NaoRadialRule::MuraKnowlesLog3, count, 1.4).unwrap();
            assert!(
                shells
                    .iter()
                    .all(|point| point.radius > 0.0 && point.radius.is_finite()),
                "a non-positive radius survived at {count} shells"
            );
            assert!(shells.iter().all(|point| point.weight.is_finite()));
        }
    }

    #[test]
    fn radial_rule_converges_with_shell_count() {
        let reference = 1.0;
        let mut previous_error = f64::INFINITY;
        for count in [20usize, 40, 80] {
            let shells = radial_shells(NaoRadialRule::MuraKnowlesLog3, count, 1.0).unwrap();
            let integral: f64 = shells
                .iter()
                .map(|point| 4.0 * point.weight * (-2.0 * point.radius).exp())
                .sum();
            let error = (integral - reference).abs();
            assert!(error < previous_error, "error grew at {count} shells");
            previous_error = error;
        }
    }
}
