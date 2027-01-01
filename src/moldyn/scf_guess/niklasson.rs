//! Niklasson's time-reversible propagation.
//!
//! Every other scheme in this module is an *extrapolation*: it looks at
//! converged matrices from the past and guesses the next one. This one is a
//! *propagation*, and the difference is what it is for.
//!
//! An extrapolation reads the history but never feeds its own output back, so
//! the SCF's residual error at each step enters the trajectory once, with
//! whatever sign the geometry happens to give it. The odd-order cancellation
//! in [`super::polynomial`] makes that error *approximately* time-symmetric.
//! Niklasson's construction makes the propagation *exactly* reversible
//! instead, by subtracting the prediction made at the mirrored time point:
//!
//! ```text
//! D_pred(t + s h) = sum_m B_m D(t + m h) - D_pred(t - s h)
//! ```
//!
//! with the sum running symmetrically over `m = -(s-1) .. (s-1)` and
//! `s = (M+1)/2`. Run the trajectory backwards and the same recursion
//! retraces it, because the equation is unchanged under `s -> -s`. The
//! residual error then has no preferred direction to accumulate in, which is
//! precisely the hysteresis Pulay and Fogarasi documented.
//!
//! The price is a different data flow. The scheme needs its own previous
//! output, so the history must keep `M + 1` past *predictions* alongside the
//! converged matrices; FHI-aims notes the same requirement.
//!
//! # Marginal stability
//!
//! Exact reversibility cuts both ways: an error in the history neither grows
//! nor decays. It persists, flipping sign every `M + 1` steps, forever. That
//! is why the window must be seeded with converged matrices rather than with
//! the scheme's own early low-order guesses -- see [`super::ScfGuessHistory`]
//! -- and it is why Niklasson and co-workers later added a dissipative term.
//! That damped variant is **not implemented here**, and its absence is the
//! reason this scheme does not beat [`super::polynomial`] in practice.
//!
//! # Restriction
//!
//! Available for [`super::GuessTarget::Density`] and
//! [`super::GuessTarget::Fock`] only. Subtracting a previous prediction
//! requires the two to share a gauge, which holds for `P` and `F` and does
//! not hold for molecular orbitals: a stored prediction was aligned against
//! the orbitals of *its* step, not of this one, so the subtraction would mix
//! two different unitary gauges. Rather than quietly produce a
//! plausible-looking wrong answer, the combination is refused.
//!
//! # Construction
//!
//! Following FHI-aims' `wf_extrapolation_nikl_coeffs`: the coefficients are
//! symmetric about the centre, so only `(M+1)/2` are independent, and they
//! are chosen to annihilate as many **even** error orders as possible -- the
//! mirror image of the odd-order condition in [`super::polynomial`], because
//! here the odd orders already cancel by the symmetry of the recursion.

use super::dense::solve;
use anyhow::{ensure, Result};

/// Symmetric coefficients `B_m`, for `points` stored matrices.
///
/// The sum is `2`, not `1`: one unit of weight is cancelled by the subtracted
/// mirror prediction, leaving the customary unit total. That is checked in
/// the tests, and is the quickest way to spot a wrong row in the system.
pub(super) fn coefficients(points: usize) -> Result<Vec<f64>> {
    ensure!(points >= 1, "the Niklasson scheme needs at least one point");
    if points == 1 {
        return Ok(vec![2.0]);
    }
    let independent = (points + 1) / 2;
    let s = (points + 1) as f64 / 2.0;

    let mut a = vec![vec![0.0f64; independent]; independent];
    for column in 0..independent {
        // Scaled time of this point, running from just inside the edge in to
        // the centre.
        let t = (s - (column + 1) as f64) / s;
        // A point landing exactly on the centre has no mirror partner, so it
        // is counted once where every other point is counted twice.
        let multiplicity = if 2 * (column + 1) == points + 1 { 1.0 } else { 2.0 };
        for (row, entry) in a.iter_mut().enumerate() {
            entry[column] = multiplicity * t.powi(2 * row as i32);
        }
    }
    let independent_coefficients = solve(a, vec![2.0; independent])?;

    Ok((0..points)
        .map(|point| {
            if point < independent {
                independent_coefficients[point]
            } else {
                // Mirror image of the corresponding inner point.
                independent_coefficients[points - 1 - point]
            }
        })
        .collect())
}

/// How many past predictions the scheme must keep to reach full order.
pub(super) fn prediction_depth(points: usize) -> usize {
    points + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One unit of weight is cancelled by the subtracted mirror prediction,
    /// so the coefficients must total two. If they did not, a stationary
    /// density would not reproduce itself and every trajectory would drift
    /// from the first step.
    #[test]
    fn the_coefficients_total_two() {
        for points in 1..=9usize {
            let c = coefficients(points).unwrap();
            let sum: f64 = c.iter().sum();
            assert!((sum - 2.0).abs() < 1e-9, "points {points}: {c:?} sums to {sum}");
        }
    }

    /// Time reversibility is the entire purpose, and it shows up in the
    /// coefficients as exact symmetry about the centre.
    #[test]
    fn the_coefficients_are_symmetric() {
        for points in 2..=9usize {
            let c = coefficients(points).unwrap();
            for i in 0..points {
                let mirrored = c[points - 1 - i];
                assert!(
                    (c[i] - mirrored).abs() < 1e-9,
                    "points {points}: c[{i}]={} but mirror is {mirrored}",
                    c[i]
                );
            }
        }
    }

    /// A stationary state must be a fixed point of the whole recursion, not
    /// just of the coefficient sum: predicting from a constant history and a
    /// constant previous prediction must return that same constant.
    #[test]
    fn a_stationary_state_is_a_fixed_point() {
        for points in 1..=7usize {
            let c = coefficients(points).unwrap();
            let value = 0.37;
            let predicted: f64 = c.iter().map(|b| b * value).sum::<f64>() - value;
            assert!(
                (predicted - value).abs() < 1e-9,
                "points {points}: predicted {predicted} from a constant {value}"
            );
        }
    }

    /// The three-point coefficients are small enough to check by hand, which
    /// pins the construction independently of the solver.
    #[test]
    fn the_three_point_case_matches_hand_calculation() {
        let c = coefficients(3).unwrap();
        for (got, expected) in c.iter().zip(&[4.0, -6.0, 4.0]) {
            assert!((got - expected).abs() < 1e-9, "got {c:?}");
        }
    }

    /// Even error orders must be annihilated -- the counterpart of the
    /// odd-order condition in the polynomial scheme, and the reason these
    /// coefficients differ from a plain symmetric average.
    #[test]
    fn even_error_orders_are_annihilated() {
        let points = 5;
        let c = coefficients(points).unwrap();
        let s = (points + 1) as f64 / 2.0;
        for k in [0usize, 2, 4] {
            let error: f64 = c
                .iter()
                .enumerate()
                .map(|(index, b)| {
                    let m = s - 1.0 - index as f64;
                    b * (m / s).powi(k as i32)
                })
                .sum::<f64>()
                - 2.0;
            assert!(error.abs() < 1e-8, "even order {k} should vanish, got {error}");
        }
    }

    #[test]
    fn the_prediction_depth_exceeds_the_history() {
        assert_eq!(prediction_depth(5), 6);
    }
}
