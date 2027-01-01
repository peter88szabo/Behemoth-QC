//! Exact spin-free seam checks, independent of any electronic solver.
use super::*;

fn options() -> SpinCrossingOptions {
    SpinCrossingOptions {
        coordinate_mode: SpinCrossingCoordinateMode::Cartesian,
        trajectory_file: None,
        verbosity: 0,
        energy_tol: 1e-10,
        rms_gradient: 1e-10,
        max_gradient: 1e-10,
        rms_step: 1e-9,
        max_step: 1e-9,
        ..Default::default()
    }
}

/// A pair of harmonic potentials intersect at x=0.1. The minimum along
/// the seam is (0.1,-0.2,0.3). Neither normal force vanishes there.
struct Well(f64);
impl Objective for Well {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        Ok(0.5 * ((x[0] - 0.1 - self.0).powi(2) + (x[1] + 0.2).powi(2) + (x[2] - 0.3).powi(2)))
    }
    fn gradient(&mut self, x: &[f64], g: &mut [f64]) -> Result<()> {
        g.copy_from_slice(&[x[0] - 0.1 - self.0, x[1] + 0.2, x[2] - 0.3]);
        Ok(())
    }
}

#[test]
fn tangential_minimum_is_symmetric() -> Result<()> {
    for s in [-0.05, 0.05] {
        let r = optimize_spin_crossing(
            vec![0.4, 0.1, -0.5],
            None,
            &mut Well(s),
            &mut Well(-s),
            options(),
        )?;
        assert!(r.converged && r.energy_gap().abs() < 1e-10);
        assert!(r.gradient_a[0].abs() > 0.0499);
        for (&a, b) in r.x.iter().zip([0.1, -0.2, 0.3]) {
            assert!((a - b).abs() < 2e-10);
        }
        assert_eq!(r.x, r.points.last().unwrap().x);
        assert_eq!(r.cycles, r.points.len());
    }
    Ok(())
}

#[test]
fn a_converged_point_never_returns_an_unchecked_trial() -> Result<()> {
    // At 1e-6 the gap is 1e-6 Eh. The small proposed -98e-6 bohr
    // step would *open* it to 97e-6 Eh, outside the 50e-6 criterion.
    let mut calls = 0;
    for x0 in [1e-6, 1e-2] {
        let mut opt = options();
        opt.max_cycles = 1;
        opt.energy_tol = 5e-5;
        opt.max_gradient = 1e-3;
        opt.rms_gradient = 1e-3;
        opt.max_step = 1e-3;
        opt.rms_step = 1e-3;
        let c = optimize_spin_crossing_pair(
            vec![x0, 0., 0.],
            None,
            |x, g| {
                calls += 1;
                let (a, b) = g.unwrap();
                a[0] = 0.5;
                b[0] = -0.5;
                Ok((0.5 * x[0], -0.5 * x[0]))
            },
            opt,
        )?;
        assert_eq!(c.converged, x0 < 5e-5);
        assert_eq!(c.energy_gap(), x0);
        assert_eq!(c.x[0], x0);
    }
    assert_eq!(calls, 2);
    Ok(())
}

#[test]
fn invalid_or_indistinguishable_surfaces_are_rejected() {
    let z = vec![0.; 3];
    assert!(effective_gradient(0., 0., &z, &z, 1., 140.).is_err());
    assert!(effective_gradient(f64::NAN, 0., &z, &[1., 0., 0.], 1., 140.).is_err());
    let mut opt = options();
    opt.fac_perpendicular = 0.;
    assert!(optimize_spin_crossing(z, None, &mut Well(0.1), &mut Well(-0.1), opt).is_err());
}
