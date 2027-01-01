//! Exact polynomial extrapolation with odd-order cancellation.
//!
//! The construction is FHI-aims' `wf_extrapolation_coefficients`, and it is
//! more careful than plain polynomial interpolation. Writing the prediction
//! as a combination of the previous matrices,
//!
//! ```text
//! D_pred(t) = sum_{m=1}^{M} B_m D(t - m h)
//! ```
//!
//! its error at order `k` is proportional to
//!
//! ```text
//! C_k = sum_m B_m (-m)^k - delta_{k,0}
//! ```
//!
//! Demanding `C_k = 0` for `k = 0 ..= order` makes the extrapolation exact
//! for polynomials up to that order, and uses `order + 1` of the `M`
//! coefficients. The remaining `M - order - 1` are not spent raising the
//! order further. They kill successive **odd** `C_k` instead, because it is
//! the odd orders that break time-reversal symmetry -- and it is
//! time-irreversibility, not inaccuracy, that makes a trajectory's total
//! energy drift.
//!
//! The construction subsumes the familiar cases. `order = 1, points = 2` is
//! linear extrapolation `2 D(t-h) - D(t-2h)`; `order = 2, points = 3` is
//! quadratic; and `order = 1` with `M` points reproduces Kolafa's
//! always-stable predictor-corrector coefficients, in closed form
//!
//! ```text
//! B_m = (-1)^(m+1) m C(2M, M-m) / C(2M-2, M-1)
//! ```
//!
//! which is the formula CP2K evaluates directly. Both routes are checked
//! against each other in the tests.

use super::dense::solve;
use anyhow::{ensure, Result};

/// Coefficients `B_m`, newest first, annihilating orders `0..=order` and then
/// as many odd orders as there are coefficients left over.
pub(super) fn coefficients(points: usize, order: usize) -> Result<Vec<f64>> {
    ensure!(points >= 1, "a polynomial predictor needs at least one point");
    ensure!(
        order < points,
        "a polynomial of order {order} cannot be determined from {points} point(s)"
    );
    if points == 1 {
        return Ok(vec![1.0]);
    }
    let mut a = vec![vec![0.0f64; points]; points];
    for (row, k) in (0..=order).enumerate() {
        for (column, m) in (1..=points).enumerate() {
            a[row][column] = (-(m as f64)).powi(k as i32);
        }
    }
    // Then successive odd orders, starting above the highest already covered.
    let last_odd = ((order as isize - 1) / 2) * 2 + 1;
    for i in 1..=(points - order - 1) {
        let k = last_odd + 2 * i as isize;
        for (column, m) in (1..=points).enumerate() {
            a[order + i][column] = (-(m as f64)).powi(k as i32);
        }
    }
    let mut rhs = vec![0.0; points];
    rhs[0] = 1.0;
    solve(a, rhs)
}

#[cfg(test)]
mod tests {
    use super::super::dense::binomial;
    use super::*;

    fn assert_close(got: &[f64], expected: &[f64], what: &str) {
        assert_eq!(got.len(), expected.len(), "{what}: length");
        for (i, (g, e)) in got.iter().zip(expected).enumerate() {
            assert!((g - e).abs() < 1e-9, "{what}: element {i}, got {g}, expected {e}");
        }
    }

    /// The textbook cases must come out exactly, or the construction is wrong
    /// in a way nothing else would catch.
    #[test]
    fn the_construction_reproduces_the_textbook_cases() {
        assert_close(&coefficients(2, 1).unwrap(), &[2.0, -1.0], "linear");
        assert_close(&coefficients(3, 2).unwrap(), &[3.0, -3.0, 1.0], "quadratic");
        assert_close(&coefficients(4, 3).unwrap(), &[4.0, -6.0, 4.0, -1.0], "cubic");
    }

    /// Order 1 must reproduce Kolafa's closed form, which is what CP2K
    /// evaluates instead of solving a system. Two independent routes to the
    /// same numbers.
    #[test]
    fn order_one_reproduces_kolafas_closed_form() {
        for m in 2..=8usize {
            let computed = coefficients(m, 1).unwrap();
            let denominator = binomial(2 * m - 2, m - 1);
            let expected: Vec<f64> = (1..=m)
                .map(|j| {
                    let sign = if j % 2 == 1 { 1.0 } else { -1.0 };
                    sign * j as f64 * binomial(2 * m, m - j) / denominator
                })
                .collect();
            assert_close(&computed, &expected, &format!("Kolafa M={m}"));
        }
        // The four-point case is the one quoted in the literature.
        assert_close(&coefficients(4, 1).unwrap(), &[2.8, -2.8, 1.2, -0.2], "ASPC 4");
    }

    /// Exactness on the polynomial degree claimed.
    #[test]
    fn predictors_are_exact_on_their_own_degree() {
        for (points, order) in [(2usize, 1usize), (3, 2), (4, 3), (5, 2), (6, 1), (8, 3)] {
            let b = coefficients(points, order).unwrap();
            for d in 0..=order {
                let predicted: f64 = b
                    .iter()
                    .enumerate()
                    .map(|(j, &c)| c * (-((j + 1) as f64)).powi(d as i32))
                    .sum();
                let exact = if d == 0 { 1.0 } else { 0.0 };
                assert!(
                    (predicted - exact).abs() < 1e-8,
                    "({points},{order}) on t^{d}: {predicted} vs {exact}"
                );
            }
        }
    }

    /// The spare coefficients must actually annihilate odd error orders. This
    /// is the property the whole construction exists for, and the only thing
    /// separating it from plain interpolation -- so it is tested directly,
    /// including the negative half: an even order that should *survive*,
    /// confirming the scheme is selective rather than accidentally exact to
    /// higher order.
    #[test]
    fn spare_coefficients_annihilate_odd_orders_only() {
        let b = coefficients(4, 1).unwrap();
        for k in [3usize, 5] {
            let error: f64 = b
                .iter()
                .enumerate()
                .map(|(j, &c)| c * (-((j + 1) as f64)).powi(k as i32))
                .sum();
            assert!(error.abs() < 1e-8, "odd order {k} should vanish, got {error}");
        }
        let even: f64 = b
            .iter()
            .enumerate()
            .map(|(j, &c)| c * (-((j + 1) as f64)).powi(2))
            .sum();
        assert!(even.abs() > 1e-6, "even order 2 should survive, got {even}");
    }

    #[test]
    fn an_impossible_order_is_refused() {
        assert!(coefficients(2, 5).is_err());
        assert!(coefficients(0, 0).is_err());
    }
}
