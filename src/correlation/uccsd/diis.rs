//! Pulay DIIS on the flat UCCSD amplitudes, with the dimensionless
//! Jacobi correction Ω/D as the error (Pulay, Chem. Phys. Lett. 73,
//! 393–398, 1980). Each trial stays paired with its actual error.

use std::collections::VecDeque;

struct Trial {
    amplitudes: Vec<f64>,
    error: Vec<f64>,
    /// Maximum absolute error component, for scaling the small linear system.
    scale: f64,
}

pub(super) struct Diis {
    depth: usize,
    history: VecDeque<Trial>,
}

impl Diis {
    /// At depths zero and one there is no nontrivial extrapolation.
    pub fn new(depth: usize) -> Self {
        Self {
            depth,
            history: VecDeque::new(),
        }
    }

    /// Store the trial and its preconditioned equation residual. The driver
    /// checks both packed arrays for finiteness. If the affine fit is
    /// unresolved, discard all *older* pairs and return this Jacobi trial.
    /// Keeping a fabricated zero error would make this point a spurious
    /// exact minimizer at every subsequent step.
    pub fn extrapolate(&mut self, vector: Vec<f64>, error: Vec<f64>) -> Vec<f64> {
        if self.depth < 2 {
            return vector;
        }
        let scale = error.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        if scale == 0.0 {
            // A genuine fixed point is optimal. Let the driver verify it,
            // without carrying a zero-norm direction into a later fit.
            self.history.clear();
            return vector;
        }
        if self.history.len() == self.depth {
            self.history.pop_front();
        }
        self.history.push_back(Trial {
            amplitudes: vector,
            error,
            scale,
        });
        if self.history.len() >= 2 {
            if let Some(coefficients) = self.coefficients() {
                let mut out = vec![0.0; self.history[0].amplitudes.len()];
                for (c, trial) in coefficients.iter().zip(&self.history) {
                    out.iter_mut()
                        .zip(&trial.amplitudes)
                        .for_each(|(o, x)| *o += c * x);
                }
                if out.iter().all(|x| x.is_finite()) {
                    return out;
                }
            }
            self.history.drain(..self.history.len() - 1);
        }
        self.history[0].amplitudes.clone()
    }

    /// Minimise ||Σ cᵢ eᵢ||₂ subject to Σ cᵢ = 1. Denote the maximum
    /// absolute component of each eᵢ by sᵢ and the smallest sᵢ by s.
    /// Work with uᵢ = eᵢ/sᵢ and xᵢ = cᵢ sᵢ/s. The constraint row then
    /// becomes s/sᵢ. Transform it and the resulting coefficients together
    /// so that a small physical residual keeps its full significance.
    /// A final common Gram scaling bounds every matrix entry by one.
    fn coefficients(&self) -> Option<Vec<f64>> {
        let n = self.history.len();
        let s = self
            .history
            .iter()
            .map(|t| t.scale)
            .fold(f64::INFINITY, f64::min);
        let mut b = vec![vec![0.0; n + 1]; n + 1];
        let mut largest = 0.0f64;
        for (i, p) in self.history.iter().enumerate() {
            for (j, q) in self.history.iter().take(i + 1).enumerate() {
                let product = scaled_dot(p, q);
                b[i][j] = product;
                b[j][i] = product;
            }
            largest = largest.max(b[i][i]);
            b[i][n] = -s / p.scale;
            b[n][i] = b[i][n];
        }
        for row in &mut b[..n] {
            for x in &mut row[..n] {
                *x /= largest;
            }
        }
        let mut rhs = vec![0.0; n + 1];
        rhs[n] = -1.0;
        let mut c = solve(b, rhs)?;
        c.truncate(n);
        for (x, t) in c.iter_mut().zip(&self.history) {
            *x *= s / t.scale;
        }
        // Nearly parallel errors can produce large, compensating coefficients
        // even at finite pivots. A perturbation δG in a Gram entry changes
        // cᵀGc by at most max|δG| (Σ|cᵢ|)². Restart if a one-epsilon
        // perturbation alone could cost half the precision on the original
        // Gram scale. This is a stability heuristic, not a physical cutoff.
        let amplification = c.iter().map(|x| x.abs()).sum::<f64>();
        let roundoff = f64::EPSILON * amplification.powi(2);
        (roundoff <= f64::EPSILON.sqrt()
            && (c.iter().sum::<f64>() - 1.0).abs() <= f64::EPSILON.sqrt())
        .then_some(c)
    }
}

/// Compute uᵢ·uⱼ. Normally a single division after the dot product
/// suffices. Outside a safe range, scale each component first to avoid
/// overflow or underflow of the products or the sum. Even a vector with
/// usize::MAX components of size 10²⁵⁰ would have a representable sum.
fn scaled_dot(a: &Trial, b: &Trial) -> f64 {
    let pairs = a.error.iter().zip(&b.error);
    let ordinary = 1e-125..=1e125;
    if ordinary.contains(&a.scale) && ordinary.contains(&b.scale) {
        pairs.map(|(x, y)| x * y).sum::<f64>() / (a.scale * b.scale)
    } else {
        pairs.map(|(x, y)| (x / a.scale) * (y / b.scale)).sum()
    }
}

/// Gaussian elimination with partial pivoting for the bounded Pulay
/// matrix. Allow 32 rounding units per eliminated row. A pivot at this
/// resolution cannot reliably distinguish dependent error directions.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        if !a[pivot][col].is_finite() || a[pivot][col].abs() <= 32.0 * f64::EPSILON * n as f64 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let factor = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
#[path = "diis_tests.rs"]
mod tests;
