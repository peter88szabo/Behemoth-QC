//! Independent oscillator checks of the momentum insertion and its units.

use super::{harmonic_tests::model, BandKind::*, *};
use ndarray::array;

const EV_CM: f64 = CM1_TO_AU * 27.211_386_245_988;
const FGR: f64 = 2. * std::f64::consts::PI / 6.582_119_569e-16;

fn gaussian(x: f64, s: f64) -> f64 {
    (-0.5 * (x / s).powi(2)).exp() / ((2. * std::f64::consts::PI).sqrt() * s)
}

/// An equal-mass diatomic has a single axial stretch. A rigid translation
/// drops out and any sign convention for the mode must propagate to g.
#[test]
fn signed_cartesian_projection() {
    let a = 1. / (2. * 1822.888486209_f64).sqrt();
    let modes = array![[0.], [0.], [-a], [0.], [0.], [a]];
    let q = promoting_modes(&[1., 2., 3., 1., 2., 5.], &modes, &[1100.]).unwrap()[0];
    assert!((q.derivative_au - 2. * a).abs() < 1e-14);
    assert!((q.g_ev - 2. * a * (1100. * CM1_TO_AU).sqrt() * 27.211386245988).abs() < 1e-14);
    assert!(promoting_modes(&[0.; 6], &modes, &[-1.]).is_err());
    assert!(promoting_modes(&[0.; 3], &modes, &[1100.]).is_err());
}

/// A thermally populated, undisplaced oscillator has upward and downward
/// one-quantum branches with an exactly known ratio in either direction.
#[test]
fn thermal_emission_and_absorption() {
    let w = 480.;
    let eps = w * EV_CM;
    let m = HarmonicMap::from_duschinsky(&model(array![[1.]], vec![0.], vec![w], vec![w])).unwrap();
    let r = (-w * CM1_TO_AU / (3.166811563455607e-6 * 310.)).exp();
    let g = 0.003;
    for kind in [Absorption, Emission] {
        for sign in [1., -1.] {
            let calc = internal_conversion(&m, kind, &[g], sign * eps, 0.003, 310.).unwrap();
            let expected =
                FGR * 0.5 * g * g * gaussian(0., 0.003) / (1. - r) * if sign > 0. { 1. } else { r };
            assert!((calc.rate_per_s / expected - 1.).abs() < 1e-10, "{calc:?}");
            assert!(calc.quadrature_relative_bound < 1e-10);
        }
    }
}

/// Displaced equal-frequency oscillator overlap via the finite expansion
/// of exp(-a²/2 + a(v-u) + uv). This uses no Gaussian matrix machinery.
fn overlap(m: i32, n: i32, a: f64) -> f64 {
    if n < 0 {
        return 0.;
    }
    let fact = |i: i32| (1..=i).map(f64::from).product::<f64>();
    let poly = (0..=m.min(n))
        .map(|k| a.powi(m - k) * (-a).powi(n - k) / (fact(k) * fact(m - k) * fact(n - k)))
        .sum::<f64>();
    (-0.5 * a * a).exp() * (fact(m) * fact(n)).sqrt() * poly
}

/// With displacement and thermal occupation, changing the sign of the
/// annihilation term (an HT insertion) would fail this independent sum.
#[test]
fn thermal_momentum_interference() {
    let w = 840.;
    let a = 0.72;
    let vertex = 0.0014;
    let sigma = 0.03;
    let t = 510.;
    let delta = 0.072;
    let m = HarmonicMap::from_duschinsky(&model(
        array![[1.]],
        vec![a * 2f64.sqrt()],
        vec![w],
        vec![w],
    ))
    .unwrap();
    let r = (-w * CM1_TO_AU / (3.166811563455607e-6 * t)).exp();
    let (mut reference, mut wrong) = (0., 0.);
    for n in 0..22 {
        for j in 0..52 {
            let up = ((n + 1) as f64).sqrt() * overlap(j, n + 1, a);
            let down = (n as f64).sqrt() * overlap(j, n - 1, a);
            let f = FGR
                * 0.5
                * vertex
                * vertex
                * (1. - r)
                * r.powi(n)
                * gaussian(delta - (j - n) as f64 * w * EV_CM, sigma);
            reference += f * (up - down).powi(2);
            wrong += f * (up + down).powi(2);
        }
    }
    assert!((wrong / reference - 1.).abs() > 0.01);
    for kind in [Absorption, Emission] {
        let k = internal_conversion(&m, kind, &[vertex], delta, sigma, t).unwrap();
        assert!(
            (k.rate_per_s / reference - 1.).abs() < 1e-10,
            "{k:?} vs {reference}"
        );
    }
}

/// Two rotated distorted oscillators. Preserve interference, the ordering
/// of the emitting modes, the 1/sqrt(2) factor and overall phase invariance.
#[test]
fn mixed_modes_and_signs() {
    let m = HarmonicMap::from_duschinsky(&model(
        array![[0.8, -0.6], [0.6, 0.8]],
        vec![0.3, -1.2],
        vec![820., 1300.],
        vec![902., 1593.],
    ))
    .unwrap();
    for kind in [Absorption, Emission] {
        let series = m.progression(kind, 40, 1200).unwrap();
        let k = |g: &[f64]| {
            internal_conversion(&m, kind, g, 0.13, 0.014, 0.)
                .unwrap()
                .rate_per_s
        };
        let g = [0.0007, -0.001];
        let reference = internal_conversion_sticks(&series, &g, 0.13, 0.014).unwrap();
        let rate = k(&g);
        assert!((rate / reference.rate_per_s - 1.).abs() < 1e-10);
        assert!(reference.missing_rate_bound_per_s <= 1e-9 * rate);
        assert!((k(&[-2. * g[0], -2. * g[1]]) / rate - 4.).abs() < 1e-10);
        assert!((k(&[g[0], -g[1]]) / rate - 1.).abs() > 0.01);
        assert_eq!(k(&[0., 0.]), 0.);
        assert!(internal_conversion(&m, kind, &g, 0.2, 0., 0.).is_err());
        assert!(internal_conversion(&m, kind, &g, 0.2, 0.01, -20.).is_err());
    }
}

/// At high release a real-axis transform loses this rare line entirely
/// in roundoff. Check the tilted result against a Poisson stick tail.
#[test]
fn weak_tail_and_resource_limit() {
    let w = 1500.;
    let m =
        HarmonicMap::from_duschinsky(&model(array![[1.]], vec![0.4], vec![w], vec![w])).unwrap();
    let p = m.progression(Emission, 64, 100).unwrap();
    let delta = 22. * w * EV_CM;
    let k = internal_conversion(&m, Emission, &[0.001], delta, 0.025, 0.).unwrap();
    let reference = internal_conversion_sticks(&p, &[0.001], delta, 0.025).unwrap();
    assert!(k.tilt_per_ev > 1. && k.rate_per_s > 0. && k.rate_per_s < 1e-20);
    assert!(
        (k.rate_per_s / reference.rate_per_s - 1.).abs() < 1e-7,
        "{k:?} vs {reference:?}"
    );
    assert!(internal_conversion(&m, Emission, &[0.001], delta, 1e-15, 0.).is_err());
}

/// Integration by parts with y=A x+b moves the constant momentum
/// operator to the accepting bra. This checks both sides of a
/// non-orthogonal map and would fail with A^T in place of A^-1.
#[test]
fn momentum_duality_in_both_directions() {
    let map = HarmonicMap::from_duschinsky(&model(
        array![[0.83, 0.38], [-0.41, 0.82]],
        vec![0.31, -0.77],
        vec![211., 1343.],
        vec![447., 930.],
    ))
    .unwrap();
    let g = [0.009, -0.001];
    for kind in [Absorption, Emission] {
        let initial = map.from_final_momentum(kind, &g).unwrap();
        let p = map.progression(kind, 8, 90).unwrap();
        let mut f = std::collections::BTreeMap::new();
        p.visit(false, |levels, _, fc, _| {
            let k = levels.iter().filter(|&&c| c == 0).count();
            f.insert([k, levels.len() - k], fc);
            Ok(())
        })
        .unwrap();
        p.visit(true, |levels, _, _, one| {
            if levels.len() >= 8 {
                return Ok(());
            }
            let k = levels.iter().filter(|&&c| c == 0).count();
            let q = [k, levels.len() - k];
            let lhs = one[0] * initial[0] + one[1] * initial[1];
            let mut rhs = 0.;
            for j in 0..2 {
                let mut v = q;
                v[j] += 1;
                rhs -= g[j] * (v[j] as f64).sqrt() * f[&v];
                if q[j] > 0 {
                    v[j] -= 2;
                    rhs += g[j] * (q[j] as f64).sqrt() * f[&v];
                }
            }
            assert!((lhs - rhs).abs() < 2e-14);
            Ok(())
        })
        .unwrap();
    }
}

/// A change of global axes of the initial structure must rotate d before
/// the accepting modes are used. A translation cannot affect a vector.
#[test]
fn align_the_initial_coupling() {
    let start = [0., 0., 0., 1., 0., 0., 0., 2., 0.];
    let end = [1., 2., 3., 1., 3., 3., -1., 2., 3.];
    let d = [1., 0., 0., -1., 0., 0., 0., 0., 0.];
    let modes = array![[0.], [0.2], [0.], [0.], [-0.2], [0.], [0.], [0.], [0.]];
    let a = accepting_modes(&d, &start, &end, &[1., 2., 1.], &modes, &[300.]).unwrap();
    assert!((a[0].derivative_au - 0.4).abs() < 1e-12);
}
