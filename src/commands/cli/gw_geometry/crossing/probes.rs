use super::{Endpoint, InternalProjector, PairSurface};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Remove a component along a normalized, unweighted Cartesian axis.
pub(super) fn remove(a: &[f64], axis: &[f64]) -> Vec<f64> {
    let c = dot(a, axis);
    a.iter().zip(axis).map(|(x, y)| x - c * y).collect()
}

/// Return the normal pointing to positive U_S - U_T, plus its slope.
pub(super) fn spin_normal(a: &[f64], b: &[f64]) -> Result<(Vec<f64>, f64)> {
    let mut axis = a.iter().zip(b).map(|(s, t)| s - t).collect::<Vec<_>>();
    let d = dot(&axis, &axis).sqrt();
    ensure!(
        d.is_finite() && d > 1e-8,
        "an isolated singlet-triplet seam requires a resolved gap gradient, got {d:.4e} Eh/bohr"
    );
    for s in &mut axis {
        *s /= d;
    }
    Ok((axis, d))
}

/// Pick a reproducible internal tangent by the largest projected Cartesian
/// coordinate. A seam with zero internal dimension has no tangent to test.
pub(super) fn tangent(x: &[f64], axes: &[Vec<f64>]) -> Result<Option<Vec<f64>>> {
    let p = InternalProjector::new(x)?;
    if p.dimension() <= axes.len() {
        return Ok(None);
    }
    let mut best = Vec::new();
    let mut length = 0.;
    for i in 0..x.len() {
        let mut u = vec![0.; x.len()];
        u[i] = 1.;
        p.apply(&mut u)?;
        for _ in 0..2 {
            for v in axes {
                u = remove(&u, v);
            }
        }
        let norm = dot(&u, &u).sqrt();
        if norm > length {
            best = u;
            length = norm;
        }
    }
    ensure!(length > 1e-8, "cannot construct an internal seam tangent");
    for z in &mut best {
        *z /= length;
    }
    Ok(Some(best))
}

/// Compare analytic gradients of the signed gap and the mean energy with
/// displaced values on the same pair of tracked states.
pub(super) fn check(surface: &mut PairSurface, end: &Endpoint, h: f64) -> Result<Value> {
    let mut axes = end
        .axes
        .iter()
        .enumerate()
        .map(|(i, a)| (format!("normal_{}", i + 1), a.clone()))
        .collect::<Vec<_>>();
    if let Some(t) = tangent(&end.x, &end.axes)? {
        axes.push(("tangent".to_string(), t));
    }
    let [a, b] = end.state.gradients()?;
    let mut records = Vec::new();
    for (name, d) in axes {
        let mut gaps = [0.; 2];
        let mut means = [0.; 2];
        let mut states = Vec::new();
        for (i, s) in [-h, h].into_iter().enumerate() {
            let x = end
                .x
                .iter()
                .zip(&d)
                .map(|(x, u)| x + s * u)
                .collect::<Vec<_>>();
            let p = surface
                .at(&x, Some(&end.state), true)
                .with_context(|| format!("vertical check {name}, displacement {s:+.3e} bohr"))?;
            gaps[i] = p.gap();
            means[i] = 0.5 * (p.energy[0] + p.energy[1]);
            states.push(json!({"offset_bohr":s,"roots":p.optical.roots,
                "energy_eh":p.energy,"gap_eh":gaps[i],"cosines":p.optical.overlaps}));
        }
        let mean_fd = (means[1] - means[0]) / (2. * h);
        let mean = 0.5 * (dot(a, &d) + dot(b, &d));
        let (kind, pred, fd) = (
            "signed_gap_slope_eh_per_bohr",
            dot(a, &d) - dot(b, &d),
            (gaps[1] - gaps[0]) / (2. * h),
        );
        ensure!(
            [mean, mean_fd, pred, fd].iter().all(|v| v.is_finite()),
            "nonfinite crossing diagnostic on {name}"
        );
        println!("  {name:<10} {kind}  analytic {pred:+.7e}  displaced {fd:+.7e}  mean slope error {:+.2e} Eh/bohr",mean_fd-mean);
        records.push(
            json!({"direction":name,"axis":d,"observable":kind,"analytic":pred,
            "displaced":fd,"mean_slope_eh_per_bohr":mean,"displaced_mean_slope_eh_per_bohr":mean_fd,
            "samples":states}),
        );
    }
    Ok(json!({"step_bohr":h,"evaluations":2*records.len(),"directions":records}))
}
