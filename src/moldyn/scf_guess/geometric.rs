//! CP2K's geometry-fitted extrapolation (`GEXT_PROJ`).
//!
//! Every other scheme here assumes the trajectory is a polynomial in the step
//! *index*: evenly spaced steps, smooth motion, fixed coefficients decided
//! before the run starts. This one asks the geometry instead.
//!
//! The AO overlap matrix is a pure function of the nuclear positions. So if
//! the current overlap can be written as an affine combination of the stored
//! ones,
//!
//! ```text
//! S_now  ~=  sum_i c_i S_i        with  sum_i c_i = 1
//! ```
//!
//! then the current configuration *is* that combination of the stored
//! configurations, as far as the basis can tell -- and the same combination
//! of their converged matrices is the natural guess. The coefficients are
//! refitted every step from data rather than assumed.
//!
//! What this buys over a fixed-coefficient scheme: uneven time steps, a
//! changing thermostat, motion that is not polynomial in time, and rejected
//! and retried steps all stop being special cases. What it costs: the current
//! overlap must be known before the guess is built, which is why prediction
//! happens inside the SCF rather than in the dynamics driver. Nothing in the
//! fit enforces time-reversal symmetry, so it does not control hysteresis.
//!
//! # Construction
//!
//! The constraint `sum c_i = 1` is imposed by making the newest snapshot the
//! reference and fitting only the differences, which removes the constant
//! part exactly:
//!
//! ```text
//! minimise  || (S_now - S_1) - sum_{i>=2} c_i (S_i - S_1) ||_F^2
//! then      c_1 = 1 - sum_{i>=2} c_i
//! ```
//!
//! The normal equations use Frobenius inner products of the difference
//! matrices. They become ill-conditioned exactly when two stored geometries
//! are nearly the same -- which happens routinely at small time steps -- so a
//! ridge term is added to the diagonal.
//!
//! **Deviation from CP2K.** CP2K adds an absolute `eps^2` to the diagonal,
//! tied to the magnitude of its overlap differences. Here the ridge is scaled
//! by the mean diagonal of the normal matrix, making it dimensionless and
//! independent of system size, time step and basis. The default is
//! correspondingly a relative tolerance, not CP2K's absolute one.

use super::dense::solve;
use anyhow::{ensure, Result};
use ndarray::Array2;

/// Default ridge, relative to the mean diagonal of the normal matrix.
pub(super) const DEFAULT_REGULARIZATION: f64 = 1e-8;

/// Frobenius inner product. The overlap matrices are symmetric, so this is
/// also `trace(a b)`, which is the form CP2K evaluates.
fn frobenius(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Fits the current overlap from the stored ones, newest first.
///
/// `overlaps[0]` is the newest and serves as the reference. Returns one
/// coefficient per stored overlap, summing to one by construction.
pub(super) fn coefficients(
    overlaps: &[&Array2<f64>],
    current: &Array2<f64>,
    regularization: f64,
) -> Result<Vec<f64>> {
    ensure!(
        !overlaps.is_empty(),
        "the geometric fit needs at least one stored overlap"
    );
    ensure!(regularization >= 0.0, "the geometric ridge must not be negative");
    let points = overlaps.len();
    if points == 1 {
        return Ok(vec![1.0]);
    }
    for (index, overlap) in overlaps.iter().enumerate() {
        ensure!(
            overlap.dim() == current.dim(),
            "stored overlap {index} is {:?} but the current basis is {:?}",
            overlap.dim(),
            current.dim()
        );
    }

    let reference = overlaps[0];
    let target = current - reference;
    let differences: Vec<Array2<f64>> =
        overlaps[1..].iter().map(|overlap| *overlap - reference).collect();
    let unknowns = differences.len();

    let mut normal = vec![vec![0.0f64; unknowns]; unknowns];
    let mut rhs = vec![0.0f64; unknowns];
    for i in 0..unknowns {
        rhs[i] = frobenius(&differences[i], &target);
        for j in 0..=i {
            let value = frobenius(&differences[i], &differences[j]);
            normal[i][j] = value;
            normal[j][i] = value;
        }
    }

    // Two stored geometries that are nearly identical make the system
    // singular. The ridge keeps it solvable and biases the answer towards
    // small coefficients, which is the safe direction: it degrades towards
    // reusing the newest matrix rather than towards a wild combination.
    let mean_diagonal =
        (0..unknowns).map(|i| normal[i][i]).sum::<f64>() / unknowns.max(1) as f64;
    let ridge = regularization * mean_diagonal;
    if ridge > 0.0 {
        for (i, row) in normal.iter_mut().enumerate() {
            row[i] += ridge;
        }
    }

    // A fit that cannot be solved at all is not worth aborting a trajectory
    // for: fall back to the newest matrix, which is always valid.
    let Ok(fitted) = solve(normal, rhs) else {
        let mut coefficients = vec![0.0; points];
        coefficients[0] = 1.0;
        return Ok(coefficients);
    };

    let mut coefficients = Vec::with_capacity(points);
    coefficients.push(1.0 - fitted.iter().sum::<f64>());
    coefficients.extend(fitted);
    Ok(coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn overlap(value: f64) -> Array2<f64> {
        array![[1.0, value], [value, 1.0]]
    }

    /// The constraint that makes the scheme meaningful: whatever the fit
    /// decides, the coefficients must sum to one, or the predicted matrix has
    /// the wrong trace and therefore the wrong electron count.
    #[test]
    fn the_coefficients_always_sum_to_one() {
        let stored = [overlap(0.5), overlap(0.4), overlap(0.35), overlap(0.2)];
        let references: Vec<&Array2<f64>> = stored.iter().collect();
        for target in [0.6, 0.55, 0.1, -0.3, 0.5] {
            let c = coefficients(&references, &overlap(target), DEFAULT_REGULARIZATION).unwrap();
            let sum: f64 = c.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "target {target}: {c:?} sums to {sum}");
        }
    }

    /// If the current geometry lies exactly on the line through two stored
    /// ones, the fit must find that line -- this is the scheme actually
    /// reading the geometry rather than assuming a step pattern.
    #[test]
    fn a_linear_geometry_is_recovered_exactly() {
        let stored = [overlap(0.5), overlap(0.4)];
        let references: Vec<&Array2<f64>> = stored.iter().collect();
        let c = coefficients(&references, &overlap(0.6), 0.0).unwrap();
        assert!((c[0] - 2.0).abs() < 1e-8, "got {c:?}");
        assert!((c[1] + 1.0).abs() < 1e-8, "got {c:?}");
    }

    /// Asking for a geometry that is already stored must reproduce it,
    /// picking out that snapshot rather than mixing.
    #[test]
    fn an_unchanged_geometry_reuses_the_newest() {
        let stored = [overlap(0.5), overlap(0.4), overlap(0.3)];
        let references: Vec<&Array2<f64>> = stored.iter().collect();
        let c = coefficients(&references, &overlap(0.5), 0.0).unwrap();
        assert!((c[0] - 1.0).abs() < 1e-6, "got {c:?}");
        assert!(c[1].abs() < 1e-6 && c[2].abs() < 1e-6, "got {c:?}");
    }

    /// Duplicated geometries make the normal equations singular. The ridge
    /// must absorb that rather than letting a trajectory die.
    #[test]
    fn duplicated_geometries_stay_solvable() {
        let stored = [overlap(0.5), overlap(0.5), overlap(0.5)];
        let references: Vec<&Array2<f64>> = stored.iter().collect();
        let c = coefficients(&references, &overlap(0.5), DEFAULT_REGULARIZATION).unwrap();
        let sum: f64 = c.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "{c:?}");
        assert!(c.iter().all(|v| v.is_finite()), "{c:?}");
    }

    #[test]
    fn a_mismatched_basis_is_refused() {
        let stored = [overlap(0.5), Array2::<f64>::eye(3)];
        let references: Vec<&Array2<f64>> = stored.iter().collect();
        assert!(coefficients(&references, &overlap(0.5), 0.0).is_err());
    }
}
