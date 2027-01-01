//! Analytical tests with three internal Cartesian displacements of a
//! nonlinear triatomic. The surface has nonzero normal gradients even
//! at its exactly known constrained minimum.
use super::*;

const ORIGIN: [f64; 9] = [0., 0., 0., 2., 0., 0., 0., 2., 0.];

/// Orthonormalized bond and separation derivatives span the internal
/// space of this reference triangle. Values use a Euclidean bohr metric.
fn directions() -> [Vec<f64>; 3] {
    let y = 2_f64.sqrt().recip();
    let mut basis = [
        vec![-y, 0., 0., y, 0., 0., 0., 0., 0.],
        vec![0., -y, 0., 0., 0., 0., 0., y, 0.],
        vec![0., 0., 0., 1., -1., 0., -1., 1., 0.],
    ];
    let (a, t) = basis.split_at_mut(2);
    for v in a.iter() {
        let f = dot(&t[0], v);
        add(&mut t[0], -f, v);
    }
    let n = norm(&t[0]);
    for v in &mut t[0] {
        *v /= n;
    }
    basis
}

/// The mean includes a finite linear normal tilt. Rotate the two
/// traceless components arbitrarily to emulate an adiabatic basis
/// change within a degenerate pair, at fixed physical geometry.
fn model(x: &[f64], theta: f64) -> BranchingModel {
    let [a, b, t] = directions();
    let mut dx = x.to_vec();
    add(&mut dx, -1., &ORIGIN);
    let s = dot(&a, &dx);
    let q = dot(&b, &dx);
    let z = dot(&t, &dx);
    let (u, v) = theta.sin_cos();
    let mut mean = vec![0.; 9];
    add(&mut mean, 0.041, &a);
    add(&mut mean, -0.05, &b);
    add(&mut mean, 1.2 * z, &t);
    let row = |k: f64, l: f64| {
        let mut r = vec![0.; 9];
        add(&mut r, 0.1 * k, &a);
        add(&mut r, 0.02 * l, &b);
        r
    };
    BranchingModel {
        mean_eh: -14. + 0.041 * s - 0.05 * q + 0.6 * z * z,
        mean_gradient: mean,
        constraints_eh: [0.1 * v * s - 0.02 * u * q, 0.1 * u * s + 0.02 * v * q],
        derivatives: [row(v, -u), row(u, v)],
    }
}

#[test]
fn projected_seam_is_invariant_to_pair_rotation_and_sign() -> Result<()> {
    let mut x = ORIGIN;
    let [a, b, t] = directions();
    add(&mut x, 0.014, &a);
    add(&mut x, -0.017, &b);
    add(&mut x, 0.02, &t);
    let o = BranchingOptions::default();
    let reference = BranchingPlane::analyze(&x, &model(&x, 0.), &o)?;
    for angle in [0., 0.3, 1.4, 2.1, 3.8] {
        let mut m = model(&x, angle);
        m.constraints_eh[1] *= -1.;
        for v in &mut m.derivatives[1] {
            *v *= -1.;
        }
        let p = BranchingPlane::analyze(&x, &m, &o)?;
        assert_eq!(p.internal_dimension, 3);
        for i in 0..2 {
            assert!((dot(&m.derivatives[i], &p.normal_step) + m.constraints_eh[i]).abs() < 1e-14);
            assert!(dot(&m.derivatives[i], &p.projected_gradient).abs() < 1e-14);
            assert!((p.slopes[i] - reference.slopes[i]).abs() < 1e-14);
        }
        for j in 0..9 {
            assert!((p.normal_step[j] - reference.normal_step[j]).abs() < 1e-13);
            assert!((p.projected_gradient[j] - reference.projected_gradient[j]).abs() < 1e-13);
        }
    }
    Ok(())
}

#[test]
fn linear_seam_can_move_uphill_and_rejected_anchor_is_not_retained() -> Result<()> {
    let x = ORIGIN.to_vec();
    let [a, _, _] = directions();
    let mut start = x.clone();
    add(&mut start, -0.16, &a);
    let opts = BranchingOptions {
        gap_eh: 1e-10,
        max_gradient: 1e-9,
        rms_gradient: 1e-9,
        ..Default::default()
    };
    let mut seen = Vec::new();
    let mut attempts = 0;
    let r = optimize_branching_plane(
        start,
        opts,
        |x, prev: Option<&usize>| {
            attempts += 1;
            if attempts == 2 {
                bail!("simulated root loss");
            }
            if attempts == 3 {
                assert_eq!(prev, Some(&1));
            }
            Ok((model(x, 0.4 * attempts as f64), attempts))
        },
        |q, anchor| {
            seen.push((q.mean_eh, *anchor));
            Ok(())
        },
    )?;
    assert!(r.point.converged, "{}", r.message);
    assert!(r.point.mean_eh > seen[0].0);
    assert!((r.point.mean_eh + 14.).abs() < 1e-9);
    assert!(r.point.plane.gap_eh <= 1e-10);
    assert_eq!(r.evaluations, attempts);
    assert_eq!(seen[1].1, 3);
    Ok(())
}

#[test]
fn degeneracy_alone_is_insufficient() -> Result<()> {
    let opts = BranchingOptions::default();
    let mut start = ORIGIN.to_vec();
    add(&mut start, 0.4, &directions()[2]);
    let a = BranchingPlane::analyze(&start, &model(&start, 0.3), &opts)?;
    assert!(a.gap_eh < 1e-14 && norm(&a.projected_gradient) > 0.1);
    let r = optimize_branching_plane(
        start.clone(),
        opts.clone(),
        |x, _| Ok((model(x, 0.3), ())),
        |_, _| Ok(()),
    )?;
    assert!(r.point.converged && (r.point.mean_eh + 14.).abs() < 1e-6);
    let mut q = model(&ORIGIN, 0.);
    q.derivatives[1] = q.derivatives[0].clone();
    assert!(BranchingPlane::analyze(&ORIGIN, &q, &opts).is_err());
    let a = InternalProjector::new(&[-1., 0., 0., 0., 0., 0., 1., 0., 0.])?;
    assert_eq!(a.dimension(), 4);
    let r = optimize_branching_plane(
        start,
        opts,
        |x, anchor| {
            ensure!(anchor.is_none(), "lost electronic subspace");
            Ok((model(x, 0.), ()))
        },
        |_, _| Ok(()),
    )?;
    assert!(!r.point.converged && r.message.contains("lost electronic subspace"));
    Ok(())
}
