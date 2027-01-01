//! Integrated residence and marked returns. Positive elimination of a
//! transient generator avoids subtraction of nearly equal probabilities
//! when a very fast reversible pair has a rare irreversible exit.
use super::{KineticModel, KineticSolution, PulseMoments};
use anyhow::{ensure, Result};

/// Factor F=(-K)diag(1/kappa). Store off-diagonal transition probabilities
/// with destinations as rows and sources as columns. Row n combines the
/// absorbers and, for the prompt solve, the first marked jump. Diagonal
/// pivots are recomputed by summing the remaining exits at each step.
struct Balance {
    a: Vec<Vec<f64>>,
    pivot: Vec<f64>,
}
impl Balance {
    /// Eliminate state k. Its incoming flux from j is redistributed with
    /// probabilities a[i,k]/pivot[k]. An immediate j -> k -> j recrossing
    /// causes no net transfer, so skip the diagonal. Recomputing the exit
    /// sum is the subtraction-free stochastic-complement form of LU.
    fn new(model: &KineticModel, prompt: bool) -> Result<Self> {
        let n = model.exit.len();
        let mut a = vec![vec![0.; n]; n + 1];
        for e in &model.edges {
            let i = if e.mark && prompt {
                n
            } else {
                e.target.unwrap_or(n)
            };
            let p = e.rate_per_s / model.exit[e.source];
            ensure!(
                p > 0. || e.rate_per_s == 0.,
                "branching probability underflow"
            );
            a[i][e.source] += p;
        }
        let mut pivot = Vec::with_capacity(n);
        for k in 0..n {
            let d = a[k + 1..].iter().map(|row| row[k]).sum::<f64>();
            ensure!(
                d.is_finite() && d > 0.,
                "unresolved kinetic exit at state {}",
                k + 1
            );
            pivot.push(d);
            let (done, rest) = a.split_at_mut(k + 1);
            for (r, row) in rest.iter_mut().enumerate() {
                row[k] /= d;
                let branch = row[k];
                if branch == 0. {
                    continue;
                }
                for j in k + 1..n {
                    if j != k + 1 + r {
                        row[j] += branch * done[k][j];
                    }
                }
            }
        }
        Ok(Self { a, pivot })
    }

    /// Propagate a nonnegative source through the factors and undo column
    /// scaling. For probabilities this gives residence in seconds. Applying
    /// the factors again to residence gives the first time moment in s^2.
    fn apply(&self, rhs: &[f64], exit: &[f64]) -> Result<Vec<f64>> {
        let mut y = rhs.to_vec();
        let n = y.len();
        for k in 0..n {
            let flux = y[k];
            for (i, u) in y.iter_mut().enumerate().skip(k + 1) {
                *u += self.a[i][k] * flux;
            }
        }
        for k in (0..n).rev() {
            let returns: f64 = (k + 1..n).map(|j| self.a[k][j] * y[j]).sum();
            y[k] = (y[k] + returns) / self.pivot[k];
        }
        for (u, &k) in y.iter_mut().zip(exit) {
            let value = *u / k;
            ensure!(
                value.is_finite() && (value > 0. || *u == 0.),
                "unrepresentable kinetic balance"
            );
            *u = value;
        }
        Ok(y)
    }
}

/// Transfer only the first marked jump. For the first time moment add
/// B v0 to u1, preserving all time already spent before that jump.
fn marked(m: &KineticModel, x: &[f64], mut rhs: Vec<f64>) -> Vec<f64> {
    for e in &m.edges {
        if let Some(t) = e.target.filter(|_| e.mark) {
            rhs[t] += e.rate_per_s * x[e.source];
        }
    }
    rhs
}

/// Componentwise residual in the original physical units. Compare total
/// inflow to total outflow so a small population is still tested locally.
fn residual(m: &KineticModel, x: &[f64], rhs: &[f64], prompt: bool) -> f64 {
    let mut incoming = rhs.to_vec();
    for e in &m.edges {
        if let Some(t) = e.target.filter(|_| !(prompt && e.mark)) {
            incoming[t] += e.rate_per_s * x[e.source];
        }
    }
    let mut error = 0_f64;
    for ((&u, &k), b) in x.iter().zip(&m.exit).zip(incoming) {
        let a = u * k;
        if !a.is_finite() || !b.is_finite() {
            return f64::INFINITY;
        }
        if a != b {
            error = error.max((a - b).abs() / a.max(b));
        }
    }
    error
}

/// Total, prompt and delayed moments use the same generator and outgoing
/// rates. Removing a marked edge from the prompt *diagonal* as well as the
/// incoming block would artificially increase the prompt survival time.
pub(super) fn integrate(m: &KineticModel) -> Result<KineticSolution> {
    let n = m.exit.len();
    let f = Balance::new(m, false)?;
    let u = f.apply(&m.preparation, &m.exit)?;
    let v = f.apply(&u, &m.exit)?;
    let mut error = residual(m, &u, &m.preparation, false).max(residual(m, &v, &u, false));
    let total = PulseMoments::new(&m.edges, u, v)?;
    let (prompt, delayed) = if m.edges.iter().any(|e| e.mark && e.rate_per_s > 0.) {
        let f0 = Balance::new(m, true)?;
        let u0 = f0.apply(&m.preparation, &m.exit)?;
        let v0 = f0.apply(&u0, &m.exit)?;
        let b = marked(m, &u0, vec![0.; n]);
        let u1 = f.apply(&b, &m.exit)?;
        let c = marked(m, &v0, u1.clone());
        let v1 = f.apply(&c, &m.exit)?;
        error = error
            .max(residual(m, &u0, &m.preparation, true))
            .max(residual(m, &v0, &u0, true))
            .max(residual(m, &u1, &b, false))
            .max(residual(m, &v1, &c, false));
        (
            PulseMoments::new(&m.edges, u0, v0)?,
            PulseMoments::new(&m.edges, u1, v1)?,
        )
    } else {
        (
            total.clone(),
            PulseMoments::new(&m.edges, vec![0.; n], vec![0.; n])?,
        )
    };
    for (x, a, b) in [
        (
            &total.residence_s,
            &prompt.residence_s,
            &delayed.residence_s,
        ),
        (&total.first_s2, &prompt.first_s2, &delayed.first_s2),
    ] {
        for j in 0..n {
            let y = a[j] + b[j];
            ensure!(y.is_finite(), "nonfinite prompt/delayed decomposition");
            if x[j] != y {
                error = error.max((x[j] - y).abs() / x[j].max(y));
            }
        }
    }
    let tau = total.residence_s.iter().sum::<f64>();
    let (mut yield_sum, mut time_sum) = (0., 0.);
    for (e, moment) in m.edges.iter().zip(&total.channels) {
        if e.target.is_none() {
            yield_sum += moment.count;
            time_sum += moment.first_s;
        }
    }
    ensure!(
        tau > 0. && tau.is_finite() && time_sum.is_finite() && yield_sum.is_finite(),
        "kinetic lifetime or yield outside floating-point range"
    );
    error = error
        .max((yield_sum - 1.).abs())
        .max((time_sum / tau - 1.).abs());
    ensure!(
        error <= 1e-8,
        "kinetic balance, lifetime or yield failed conservation ({error:.3e})"
    );
    Ok(KineticSolution {
        total,
        prompt,
        delayed,
        survival_time_s: tau,
        terminal_yield: yield_sum,
        terminal_time_s: time_sum,
        max_relative_residual: error,
    })
}
