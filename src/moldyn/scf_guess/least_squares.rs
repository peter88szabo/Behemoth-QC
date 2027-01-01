//! Pulay and Fogarasi's least-squares extrapolation.
//!
//! Rather than interpolating exactly through the last `degree + 1` matrices,
//! fit all `points` of them with a degree-`degree` polynomial in time and
//! evaluate the fit one step ahead. Pulay and Fogarasi write the scheme as
//! `(m-n)`: `m` matrices, degree `n`.
//!
//! Their finding is worth repeating because it is counter-intuitive, and it
//! is the reason this scheme exists alongside the exact one. The schemes with
//! the *smallest* tabulated extrapolation error were **not** the fastest in
//! practice. `(3-2)` and `(4-2)` won because their error **fluctuated least
//! along the trajectory** -- a predictor whose error is small but erratic
//! gives the SCF a moving target, and the SCF pays for the variance, not the
//! mean. `(4-2)` is their standard recommendation and the preset here.
//!
//! The fit is accurate but **not time-reversible**, so it does not control
//! the energy hysteresis described in [`super`]. Use it for optimisation and
//! for thermostatted dynamics; prefer [`super::polynomial`] for NVE.
//!
//! # Construction
//!
//! The samples sit at `t = -1, -2, ... -points` and the prediction is at
//! `t = 0`, so the predicted value is the fitted polynomial's constant term.
//! With the fit written as normal equations `(V^T V) c = V^T f` over the
//! Vandermonde matrix `V`, that constant term is one row of
//! `(V^T V)^{-1} V^T`, which is what this returns -- so the per-step cost is
//! a fixed vector of coefficients, exactly like the exact schemes, and the
//! fit itself never runs again.

use super::dense::solve;
use anyhow::{ensure, Result};

/// Coefficients `B_m`, newest first, for the `(points-degree)` scheme.
pub(super) fn coefficients(points: usize, degree: usize) -> Result<Vec<f64>> {
    ensure!(points >= 1, "a least-squares predictor needs at least one point");
    ensure!(
        degree < points,
        "a degree-{degree} fit needs more than {degree} points, got {points}"
    );
    if points == 1 {
        return Ok(vec![1.0]);
    }
    let terms = degree + 1;
    // V[j][k] = t_j^k, t_j = -(j+1).
    let v: Vec<Vec<f64>> = (0..points)
        .map(|j| {
            let t = -((j + 1) as f64);
            (0..terms).map(|k| t.powi(k as i32)).collect()
        })
        .collect();
    let mut normal = vec![vec![0.0f64; terms]; terms];
    for row in 0..terms {
        for column in 0..terms {
            normal[row][column] = (0..points).map(|j| v[j][row] * v[j][column]).sum();
        }
    }
    // The prediction at t = 0 is the constant term, so only the first row of
    // the inverse is needed. The normal matrix is symmetric, so solving
    // against e_0 gives that row.
    let mut rhs = vec![0.0; terms];
    rhs[0] = 1.0;
    let x = solve(normal, rhs)?;
    Ok((0..points)
        .map(|j| (0..terms).map(|k| x[k] * v[j][k]).sum())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A least-squares fit must still be exact on polynomials of its own
    /// degree -- fitting more points than the degree needs does not cost
    /// exactness, it only spreads the noise.
    #[test]
    fn the_fit_is_exact_on_its_own_degree() {
        for (points, degree) in [(3usize, 2usize), (4, 2), (6, 2), (5, 3), (8, 4)] {
            let b = coefficients(points, degree).unwrap();
            for d in 0..=degree {
                let predicted: f64 = b
                    .iter()
                    .enumerate()
                    .map(|(j, &c)| c * (-((j + 1) as f64)).powi(d as i32))
                    .sum();
                let exact = if d == 0 { 1.0 } else { 0.0 };
                assert!(
                    (predicted - exact).abs() < 1e-8,
                    "({points}-{degree}) on t^{d}: {predicted} vs {exact}"
                );
            }
        }
    }

    /// Unlike exact interpolation, every supplied point must carry weight --
    /// that is the mechanism by which the fit damps the fluctuation Pulay and
    /// Fogarasi found mattered more than raw accuracy.
    #[test]
    fn every_point_carries_weight() {
        let b = coefficients(4, 2).unwrap();
        assert_eq!(b.len(), 4);
        assert!(b.iter().all(|c| c.abs() > 1e-6), "(4-2) ignores a point: {b:?}");
    }

    /// When the fit is fully determined it must collapse onto the exact
    /// interpolating scheme, which is a sharp cross-check between two
    /// independently written constructions.
    #[test]
    fn a_fully_determined_fit_matches_exact_interpolation() {
        for degree in 1..=3usize {
            let points = degree + 1;
            let fitted = coefficients(points, degree).unwrap();
            let exact = super::super::polynomial::coefficients(points, degree).unwrap();
            for (f, e) in fitted.iter().zip(&exact) {
                assert!((f - e).abs() < 1e-8, "degree {degree}: {fitted:?} vs {exact:?}");
            }
        }
    }

    #[test]
    fn an_impossible_degree_is_refused() {
        assert!(coefficients(2, 4).is_err());
    }
}
