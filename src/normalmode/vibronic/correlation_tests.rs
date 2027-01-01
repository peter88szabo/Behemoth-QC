//! Compare the harmonic time trace with closed forms and explicit lines.
use super::{correlation::Correlation, harmonic_tests::model, *};
use crate::numeric::complex_linalg::Complex as C;
use ndarray::array;

fn options(temperature_k: f64) -> CorrelationOptions {
    CorrelationOptions {
        temperature_k,
        sigma_cm1: 60.,
        half_span_cm1: None,
    }
}

/// The one-line Einstein coefficient must not depend on sampling time.
/// Double-counting t=0 would fail by producing an omega^3 background.
#[test]
fn single_einstein_line() {
    let m = HarmonicMap::from_duschinsky(&model(array![[1.]], vec![0.], vec![1550.], vec![1550.]))
        .unwrap();
    let w = 25000. * CM1_TO_AU;
    for t in [0., 77., 298.15, 5000.] {
        let o = options(t);
        let x = correlation_profile(
            &m,
            BandKind::Emission,
            w,
            OpticalMoment::CondonStrength(0.01),
            o,
        )
        .unwrap();
        let k = 4. * 0.01 / (3. * 2.4188843265864e-17) * (w / super::LIGHT_SPEED_AU).powi(3);
        assert!((x.narrow_line_estimate / k - 1.).abs() < 1e-10);
        assert!((x.profile_integral / k - 1. - 3. * (o.sigma_cm1 / 25000.).powi(2)).abs() < 1e-10);
        assert!(x.negative_weight < 1e-13 && x.zero_time_error < 1e-14);
    }
}

/// A linear operator in an undisplaced oscillator has two lines with
/// weights proportional to 1+n and n. Their ratio is the Boltzmann
/// factor. At finite T this tests both propagation directions and HT
/// covariance even when the constant dipole vanishes.
#[test]
fn thermal_ht_hot_band() {
    let f = 580.;
    let m = HarmonicMap::from_duschinsky(&model(array![[1.]], vec![0.], vec![f], vec![f])).unwrap();
    let op = OpticalMoment::Electric {
        dipole: [0.; 3],
        derivatives: Some(&[[0., 1., 0.]]),
    };
    let n = 1. / (f * CM1_TO_AU / (3.166811563455607e-6 * 370.)).exp_m1();
    for kind in [BandKind::Absorption, BandKind::Emission] {
        let a = correlation_profile(&m, kind, 0.12, op, options(370.)).unwrap();
        let high = a
            .samples
            .iter()
            .filter(|x| x[0] * CM1_TO_AU > 0.12)
            .map(|x| x[1])
            .sum::<f64>()
            * a.step_cm1;
        let expected = if kind == BandKind::Emission {
            n
        } else {
            1. + n
        };
        assert!((high - 0.5 * expected).abs() < 2e-10);
        assert!((a.closure - 0.5 - n).abs() < 1e-12);
    }
}

/// Direct sums over unequal, rotated oscillators independently test
/// both HT terms, destructive interference, the sign of the reverse
/// displacement and the Jacobian for a non-orthogonal projection.
#[test]
fn squeezed_correlation_matches_sticks() {
    let m = HarmonicMap::from_duschinsky(&model(
        array![[0.8, -0.6], [0.57, 0.76]],
        vec![0.5, -1.3],
        vec![760., 1090.],
        vec![970., 812.],
    ))
    .unwrap();
    let op = OpticalMoment::Electric {
        dipole: [0.3, -0.5, 0.03],
        derivatives: Some(&[[0.1, -0.4, 0.01], [0.5, 0.2, 0.3]]),
    };
    for kind in [BandKind::Absorption, BandKind::Emission] {
        let e = 0.135;
        let sgn = if kind == BandKind::Emission { -1. } else { 1. };
        let p = m.progression(kind, 55, 1800).unwrap();
        let times = [0., 0.008, 0.014, -0.064, 0.23];
        let mut fourier = [C::default(); 5];
        let reference = optical_lines(&p, e, op, |_, line| {
            for (v, t) in fourier.iter_mut().zip(times) {
                *v += C::from_polar(line.strength, sgn * (e - line.energy) * t / CM1_TO_AU);
            }
            Ok(())
        })
        .unwrap();
        let corr = Correlation::new(&m, kind, op, 0.).unwrap();
        for (z, t) in fourier.into_iter().zip(times) {
            let fft = corr.at(&mut corr.buffer(), C::new(t, 0.)).unwrap();
            assert!((z - fft).norm() < 1e-10, "{z} {fft}");
        }
        let v = correlation_profile(&m, kind, e, op, options(0.)).unwrap();
        assert!((v.narrow_line_estimate / reference.observable - 1.).abs() < 2e-10);
    }
}

/// A displaced oscillator with unchanged curvature has the exact thermal
/// characteristic exp[S((n+1)(e^-iwt-1)+n(e^iwt-1))].
#[test]
fn thermal_poisson_and_grid_guard() {
    let s = 3.2;
    let f = 1500.;
    let m = HarmonicMap::from_duschinsky(&model(
        array![[1.]],
        vec![(2f64 * s).sqrt()],
        vec![f],
        vec![f],
    ))
    .unwrap();
    let op = OpticalMoment::CondonStrength(0.4);
    let temp = 1900.;
    let fnc = Correlation::new(&m, BandKind::Absorption, op, temp).unwrap();
    let n = 1. / (f * CM1_TO_AU / (3.166811563455607e-6 * temp)).exp_m1();
    for t in [0., 0.002, 0.012, 0.054, 0.072] {
        let z = C::from_polar(1., -t * f);
        let exact = 0.4 * (s * ((n + 1.) * (z - 1.) + n * (z.conj() - 1.))).exp();
        assert!((fnc.at(&mut fnc.buffer(), C::new(t, 0.)).unwrap() - exact).norm() < 1e-12);
    }
    let test = |opts| correlation_profile(&m, BandKind::Absorption, 0.12, op, opts);
    assert!(test(CorrelationOptions {
        half_span_cm1: Some(2000.),
        ..options(temp)
    })
    .is_err());
    assert!(test(options(-1.)).is_err());
    assert!(test(CorrelationOptions {
        sigma_cm1: 0.,
        ..options(0.)
    })
    .is_err());
    assert!(test(options(temp)).unwrap().wrap_weight_bound < 1e-11);
}
