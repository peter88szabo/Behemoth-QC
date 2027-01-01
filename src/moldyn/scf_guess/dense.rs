//! Small dense linear algebra for the coefficient systems.
//!
//! Every scheme here ends in a linear solve whose dimension is the number of
//! stored steps -- four, six, rarely more. Reaching for a backend to factor a
//! four-by-four costs more than it saves, so these are the textbook
//! algorithms, written once.

use anyhow::{bail, Result};

/// Gaussian elimination with partial pivoting and row equilibration.
///
/// The equilibration is not decoration. The polynomial schemes build rows of
/// `(-m)^k`, so with eight stored steps and odd orders up to thirteen the
/// entries span eleven decades within a single system. Partial pivoting
/// compares magnitudes across rows, and without rescaling it compares a row
/// measured in units of one against a row measured in units of `10^11`,
/// picking pivots that are large only because their row is. Scaling every row
/// to a maximum of one first costs nothing, changes the exact solution not at
/// all, and recovers the lost digits: it took the eight-point coefficients
/// from four correct decimals to full double precision.
pub(super) fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        bail!("the coefficient system is not square: {n} unknowns");
    }
    for (row, rhs) in a.iter_mut().zip(b.iter_mut()) {
        let largest = row.iter().fold(0.0f64, |acc, value| acc.max(value.abs()));
        if largest > 0.0 {
            for value in row.iter_mut() {
                *value /= largest;
            }
            *rhs /= largest;
        }
    }
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&i, &j| a[i][column].abs().total_cmp(&a[j][column].abs()))
            .expect("a non-empty range has a maximum");
        if a[pivot][column].abs() < 1e-14 {
            bail!("the coefficient system is singular at column {column}");
        }
        a.swap(column, pivot);
        b.swap(column, pivot);
        for row in (column + 1)..n {
            let factor = a[row][column] / a[column][column];
            if factor == 0.0 {
                continue;
            }
            for k in column..n {
                a[row][k] -= factor * a[column][k];
            }
            b[row] -= factor * b[column];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let sum: f64 = ((row + 1)..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - sum) / a[row][row];
    }
    Ok(x)
}

/// Binomial coefficient, exact for the sizes these schemes use.
pub(super) fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut result = 1.0;
    for i in 0..k {
        result = result * (n - i) as f64 / (i as f64 + 1.0);
    }
    result
}

/// In-place lower Cholesky factor of a symmetric positive-definite matrix.
///
/// Used to re-orthonormalise predicted orbitals against the current overlap,
/// which is what CP2K's `make_basis_sm` does.
pub(super) fn cholesky_lower(matrix: &mut [Vec<f64>]) -> Result<()> {
    let n = matrix.len();
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i][j];
            for k in 0..j {
                sum -= matrix[i][k] * matrix[j][k];
            }
            if i == j {
                if sum <= 0.0 {
                    bail!(
                        "the predicted orbitals are linearly dependent in the current basis \
                         (Cholesky pivot {sum:.3e} at {i}); the history is unusable"
                    );
                }
                matrix[i][j] = sum.sqrt();
            } else {
                matrix[i][j] = sum / matrix[j][j];
            }
        }
        for j in (i + 1)..n {
            matrix[i][j] = 0.0;
        }
    }
    Ok(())
}
