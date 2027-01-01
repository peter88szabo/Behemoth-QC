//! Optional differences of total gradients in the tangent space.
//! Each displacement follows the accepted pair, with the signed gap
//! normal recalculated to account for curvature of the constraint.
use super::{
    probes::{dot, remove, spin_normal, tangent},
    Endpoint, InternalProjector, Options, PairSurface, Point,
};
use anyhow::{ensure, Context, Result};
use behemoth::numeric::linalg::{Backend, LinAlg};
use ndarray::Array2;
use serde_json::{json, Value};
fn force(x: &[f64], p: &Point, _o: &Options) -> Result<Vec<f64>> {
    let rigid = InternalProjector::new(x)?;
    let [a, b] = p.gradients()?;
    let (mut gs, mut gt) = (a.to_vec(), b.to_vec());
    rigid.apply(&mut gs)?;
    rigid.apply(&mut gt)?;
    let (axis, _) = spin_normal(&gs, &gt)?;
    Ok(remove(&gs, &axis))
}

/// Orthogonalize projected coordinate directions with pivoting. Unit
/// displacements in this space are in bohr, without nuclear masses.
fn basis(x: &[f64], normals: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let mut b = normals.to_vec();
    while let Some(t) = tangent(x, &b)? {
        b.push(t);
    }
    Ok(b.split_off(normals.len()))
}

/// Central difference columns in the tangent frame. The raw skew is
/// retained for diagnosis of root changes or inaccurate derivatives.
fn differentiate(
    x: &[f64],
    t: &[Vec<f64>],
    h: f64,
    mut project: impl FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<Array2<f64>> {
    let n = t.len();
    let mut k = Array2::zeros((n, n));
    for (j, u) in t.iter().enumerate() {
        let mut sample = |s: f64| -> Result<Vec<f64>> {
            let at = x.iter().zip(u).map(|(x, d)| x + s * d).collect::<Vec<_>>();
            let f = project(&at).with_context(|| format!("tangent {} at {s:+.3e} bohr", j + 1))?;
            ensure!(
                f.len() == x.len() && f.iter().all(|v| v.is_finite()),
                "invalid projected derivative"
            );
            Ok(f)
        };
        let plus = sample(h)?;
        let minus = sample(-h)?;
        let df = plus
            .iter()
            .zip(&minus)
            .map(|(a, b)| (a - b) / (2. * h))
            .collect::<Vec<_>>();
        for (i, v) in t.iter().enumerate() {
            k[(i, j)] = dot(v, &df);
        }
    }
    ensure!(
        k.iter().all(|z| z.is_finite()),
        "invalid constrained curvature"
    );
    Ok(k)
}

/// Use 2d independent analytical pairs, always tracking to the final
/// accepted solution. A negative mode is reported rather than silently
/// discarding the geometry. Its sign should be checked at a second step.
pub(super) fn check(surface: &mut PairSurface, end: &Endpoint, o: &Options) -> Result<Value> {
    let t = basis(&end.x, &end.axes)?;
    let h = o.curvature_bohr.unwrap_or(0.002);
    let r = InternalProjector::new(&end.x)?.dimension();
    let n = t.len();
    ensure!(
        r == n + end.axes.len(),
        "inconsistent crossing tangent dimension"
    );
    if n == 0 {
        return Ok(json!({"dimension":0,"evaluations":0,"eigenvalues_eh_per_bohr2":[]}));
    }
    println!("  Constrained curvature on {n} tangent directions, step {h:.3e} bohr");
    let mut worst = 1_f64;
    let k = differentiate(&end.x, &t, h, |x| {
        ensure!(
            InternalProjector::new(x)?.dimension() == r,
            "displacement changed the number of rotations"
        );
        let p = surface.at(x, Some(&end.state), false)?;
        worst = worst.min(p.optical.overlaps[0]).min(p.optical.overlaps[1]);
        force(x, &p, o)
    })?;
    let sym = (&k + &k.t()) * 0.5;
    let skew = (&k - &k.t())
        .iter()
        .fold(0.0_f64, |m, v| m.max(0.5 * v.abs()));
    let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(&sym)?;
    ensure!(
        values.len() == n && values.iter().all(|v| v.is_finite()),
        "nonfinite seam curvatures"
    );
    let mut soft = vec![0.; end.x.len()];
    for (i, u) in t.iter().enumerate() {
        for (z, v) in soft.iter_mut().zip(u) {
            *z += vectors[(i, 0)] * v;
        }
    }
    println!(
        "  Seam curvatures (Eh/bohr^2) {:?}, maximum skew {skew:.2e}",
        values.to_vec()
    );
    if values[0] < 0. {
        println!("  WARNING  negative seam curvature. Check smaller steps before assigning a local minimum.");
    }
    Ok(json!({"dimension":n,"step_bohr":h,"evaluations":2*n,
        "rows_tangent_basis":t,"minimum_tracking_cosine":worst,
        "symmetric_eh_per_bohr2":sym.rows().into_iter().map(|r|r.to_vec()).collect::<Vec<_>>(),
        "max_skew_eh_per_bohr2":skew,"eigenvalues_eh_per_bohr2":values.to_vec(),
        "softest_axis":soft}))
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Seam x = b*y²/2 with m = a*x + c*y²/2. The correct curvature
    /// along y is c + a*b. Even its sign may differ from frozen projection.
    #[test]
    fn changing_normal_contributes_to_constrained_curvature() -> Result<()> {
        let (a, b, c) = (1.5, -2., 1.);
        let k = differentiate(&[0., 0.], &[vec![0., 1.]], 1e-5, |x| {
            let g = [a, c * x[1]];
            let (n, _) = spin_normal(&[1., -b * x[1]], &[0., 0.])?;
            Ok(remove(&g, &n))
        })?;
        assert!((k[(0, 0)] - (c + a * b)).abs() < 1e-8);
        Ok(())
    }

    /// The tangential projector must remove all five rigid directions for
    /// a diatomic. A three-atom bent molecule has three internal directions.
    #[test]
    fn internal_tangent_dimension_and_orthogonality() -> Result<()> {
        let v = 2_f64.sqrt().recip();
        let n = vec![-v, 0., 0., v, 0., 0.];
        assert!(basis(&[0., 0., 0., 1., 0., 0.], &[n.clone()])?.is_empty());
        let mut n = n;
        n.extend([0.; 3]);
        let x = [0., 0., 0., 1., 0., 0., 0., 2., 0.];
        let t = basis(&x, &[n.clone()])?;
        assert_eq!(t.len(), 2);
        assert!(dot(&t[0], &t[1]).abs() < 1e-12);
        for u in &t {
            assert!(dot(u, &n).abs() < 1e-12 && (dot(u, u) - 1.).abs() < 1e-12);
        }
        assert_eq!(basis(&x, &[n, t[0].clone()])?.len(), 1);
        Ok(())
    }
}
