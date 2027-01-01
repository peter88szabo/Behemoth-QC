//! Nonnegative scaling and squaring of a uniformized Markov generator.
//! Only the transient columns need to be stored. Aggregate absorbing
//! probabilities by source, then split them among competing terminal edges.
use super::{KineticModel, KineticSnapshot};
use anyhow::{ensure, Result};

/// Column j contains transient probabilities followed by probabilities of
/// absorption from each transient source. A source may be in the pre-mark
/// layer or the post-mark layer. The omitted absorbing columns are identity.
type Propagator = Vec<Vec<f64>>;

fn identity(n: usize) -> Propagator {
    let mut mat = vec![vec![0.; 2 * n]; n];
    for (j, col) in mat.iter_mut().enumerate() {
        col[j] = 1.;
    }
    mat
}

/// Form I+L/nu. All entries are nonnegative. Retain the physical exit
/// explicitly even when 1-k/nu rounds to one for a slow mode.
fn uniformized(m: &KineticModel, nu: f64, layers: usize) -> Result<Propagator> {
    let n = m.exit.len();
    let d = n * layers;
    let mut u = identity(d);
    for layer in 0..layers {
        for j in 0..n {
            let k = j + n * layer;
            u[k][k] = (nu - m.exit[j]) / nu;
        }
        for e in &m.edges {
            let j = e.source + n * layer;
            let i = match e.target {
                Some(t) => t + n * if e.mark { layers - 1 } else { layer },
                None => d + j,
            };
            let probability = e.rate_per_s / nu;
            ensure!(
                probability > 0. || e.rate_per_s == 0.,
                "time trace underflow in transition probability"
            );
            u[j][i] += probability;
        }
    }
    Ok(u)
}

/// Composition X Y. Already absorbed probability in Y is carried
/// forward exactly. We never subtract a near-unit survival probability.
fn product(x: &Propagator, y: &Propagator) -> Propagator {
    let n = x.len();
    let mut result = vec![vec![0.; 2 * n]; n];
    for (dst, src) in result.iter_mut().zip(y) {
        dst[n..].copy_from_slice(&src[n..]);
        for (&scale, col) in src.iter().zip(x) {
            if scale > 0. {
                for (a, &b) in dst.iter_mut().zip(col) {
                    *a += scale * b;
                }
            }
        }
    }
    result
}

/// Correct rounding drift in stochastic columns after each squaring. A
/// significant error is fatal. Explicit sinks remain positive for weak
/// channels and cannot be spuriously created for a forbidden edge.
fn normalize(mat: &mut Propagator) -> Result<()> {
    for col in mat {
        let sum = col.iter().sum::<f64>();
        ensure!(
            (sum - 1.).abs() < 1e-10,
            "propagator lost probability (column sum {sum})"
        );
        for x in col {
            *x /= sum;
        }
    }
    Ok(())
}

/// Evaluate the Poisson mixture at reduced mean <=1/2, then repeatedly
/// double the time. The remaining Poisson tail is dominated by a geometric
/// series after the last term. Keep extra terms for weak multistep paths.
fn at(u: &Propagator, mean: f64) -> Result<Propagator> {
    ensure!(
        mean.is_finite(),
        "unrepresentable propagation time times rate"
    );
    let mut q = mean;
    let mut squares = 0;
    while q > 0.5 {
        q *= 0.5;
        squares += 1;
    }
    let mut p = identity(u.len());
    if q == 0. {
        return Ok(p);
    }
    let mut weight = (-q).exp();
    for (j, col) in p.iter_mut().enumerate() {
        col[j] = weight;
    }
    let mut power = u.clone();
    for k in 1..=64 {
        weight *= q / (k as f64);
        for (src, dst) in power.iter().zip(&mut p) {
            for (&a, b) in src.iter().zip(dst) {
                *b += a * weight;
            }
        }
        let ratio = q / ((k + 1) as f64);
        if k >= u.len().min(20) && weight * ratio / (1. - ratio) < 1e-21 {
            break;
        }
        power = product(u, &power);
    }
    normalize(&mut p)?;
    for _ in 0..squares {
        p = product(&p, &p);
        normalize(&mut p)?;
    }
    Ok(p)
}

/// Project the propagator onto the prepared pulse. Channel-specific
/// cumulative yields partition the total absorbed flux from each source.
pub(super) fn evaluate(m: &KineticModel, times: &[f64]) -> Result<Vec<KineticSnapshot>> {
    if times.is_empty() {
        return Ok(vec![]);
    }
    ensure!(
        times.iter().all(|&x| x >= 0. && x.is_finite()) && times.windows(2).all(|x| x[1] > x[0]),
        "times_s must be finite, nonnegative, strictly increasing absolute times in seconds"
    );
    let n = m.exit.len();
    let layers = if m.edges.iter().any(|e| e.mark && e.rate_per_s > 0.) {
        2
    } else {
        1
    };
    let d = n * layers;
    let nu = m.exit.iter().copied().fold(0., f64::max);
    let work: f64 = times
        .iter()
        .map(|t| (nu * t).log2().max(0.) + 24.)
        .sum::<f64>()
        * (d as f64).powi(3);
    ensure!(
        times.len() <= 4096 && (m.edges.len() + n) * times.len() <= 1_000_000 && work <= 2e9,
        "time trace too large. Request fewer times or omit times_s for moments alone"
    );
    let u = uniformized(m, nu, layers)?;
    let mut output = Vec::with_capacity(times.len());
    for &t in times {
        let prop = at(&u, nu * t)?;
        let mut x = vec![0.; 2 * d];
        for (&scale, col) in m.preparation.iter().zip(&prop) {
            for (p, &y) in x.iter_mut().zip(col) {
                *p += scale * y;
            }
        }
        let prompt = x[..n].to_vec();
        let delayed = if layers == 2 {
            x[n..d].to_vec()
        } else {
            vec![0.; n]
        };
        let mut prompt_yield = vec![0.; m.edges.len()];
        let mut delayed_yield = prompt_yield.clone();
        for (j, e) in m.edges.iter().enumerate() {
            if e.target.is_none() && e.rate_per_s > 0. {
                let fraction = e.rate_per_s / m.sink[e.source];
                prompt_yield[j] = x[d + e.source] * fraction;
                if layers == 2 {
                    delayed_yield[j] = x[d + n + e.source] * fraction;
                }
            }
        }
        let error = (prompt
            .iter()
            .chain(&delayed)
            .chain(&prompt_yield)
            .chain(&delayed_yield)
            .sum::<f64>()
            - 1.)
            .abs();
        ensure!(error < 1e-9, "time trace violates conservation at {t} s");
        output.push(KineticSnapshot {
            time_s: t,
            prompt,
            delayed,
            prompt_yield,
            delayed_yield,
            conservation_error: error,
        });
    }
    Ok(output)
}
