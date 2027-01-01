//! Closed forms and a separate coordinate-space quadrature. Test signs
//! as well as intensities so a reversed shift or lost phase cannot hide.

use super::{BandKind::*, Duschinsky, HarmonicMap, CM1_TO_AU};
use ndarray::{array, Array2};

/// Test with explicitly specified dimensionless shift and frequencies.
pub(super) fn model(j: Array2<f64>, b: Vec<f64>, initial: Vec<f64>, fin: Vec<f64>) -> Duschinsky {
    let d = b.len();
    Duschinsky {
        rotation: j,
        displacement: b,
        rows: (0..d).collect(),
        columns: (0..d).collect(),
        row_frequencies_cm1: fin,
        column_frequencies_cm1: initial,
    }
}

/// A displaced oscillator has the same 0-0 integral on both sides,
/// alternating signs on reversal, and a Poisson probability distribution.
#[test]
fn signed_poisson_and_reciprocity() {
    let b = 2.6f64.sqrt();
    let map = HarmonicMap::from_duschinsky(&model(array![[1.]], vec![b], vec![1234.], vec![1234.]))
        .unwrap();
    for (kind, sign) in [(Absorption, 1.), (Emission, -1.)] {
        let series = map.progression(kind, 28, 30).unwrap();
        let mut amplitude = (-0.65f64).exp();
        let summary = series
            .visit(true, |v, e, f, first| {
                let k = v.len() as f64;
                assert!((e - k * 1234. * CM1_TO_AU).abs() < 1e-14);
                assert!((f - amplitude).abs() < 1e-13);
                let d = sign * 1.3f64.sqrt();
                assert!((first[0] - (k / d - d) * amplitude).abs() < 1e-13);
                amplitude *= d / (k + 1.).sqrt();
                Ok(())
            })
            .unwrap();
        assert_eq!(summary.states, 29);
        assert!((summary.probability - 1.).abs() < 1e-13);
        assert!((summary.first_probability[0] - 1.).abs() < 1e-13);
    }
}

/// A pure frequency change creates pairs of quanta, never a fundamental.
#[test]
fn squeezing_without_displacement() {
    let map = HarmonicMap::from_duschinsky(&model(array![[1.]], vec![0.], vec![500.], vec![2000.]))
        .unwrap();
    assert!((map.origin_amplitude.powi(2) - 0.8).abs() < 1e-13);
    let series = map.progression(Absorption, 100, 101).unwrap();
    let c = series
        .visit(false, |seq, _, amp, _| {
            if seq.len() % 2 == 1 {
                assert!(amp.abs() < 1e-13);
            }
            if seq.len() == 2 {
                assert!((amp - 0.8f64.sqrt() * 0.6 / 2f64.sqrt()).abs() < 1e-13);
            }
            Ok(())
        })
        .unwrap();
    assert!((1. - c.probability).abs() < 1e-11);
    assert!(map.progression(Absorption, 100, 100).is_err());
}

/// Explicit two-dimensional integration of the (2,1) excited level
/// with different axes, frequencies and a nontrivial projection Jacobian.
#[test]
fn rotated_unequal_oscillators_against_direct_quadrature() {
    let j = array![[0.8, -0.6], [0.594, 0.792]];
    let input = model(j, vec![0.5, -0.4], vec![800., 1500.], vec![1700., 1100.]);
    let map = HarmonicMap::from_duschinsky(&input).unwrap();
    assert!((map.singular_values[0] - 0.99).abs() < 1e-12);
    let step = 0.07;
    let mut numeric = [0.; 4];
    for ix in -145..=145 {
        for iy in -145..=145 {
            let (x, y) = (ix as f64 * step, iy as f64 * step);
            let u = 0.5 + 0.8 * (1700f64 / 800.).sqrt() * x - 0.6 * (1700f64 / 1500.).sqrt() * y;
            let v =
                -0.4 + 0.594 * (1100f64 / 800.).sqrt() * x + 0.792 * (1100f64 / 1500.).sqrt() * y;
            let det = 0.99 * (1700f64 * 1100. / (800. * 1500.)).sqrt();
            let a = step * step * det.sqrt() / std::f64::consts::PI
                * (-0.5 * (x * x + y * y + u * u + v * v)).exp()
                * (2. * u * u - 1.)
                * v;
            numeric[0] += a;
            numeric[1] += a * 2f64.sqrt() * x;
            numeric[2] += a * 2f64.sqrt() * y;
            numeric[3] += a * 2f64.sqrt() * x * (0.2 * x - 0.3 * y);
        }
    }
    let series = map.progression(Absorption, 30, 500).unwrap();
    let mut found = false;
    let c = series
        .visit(true, |seq, _, amp, first| {
            if seq == [0, 0, 1] {
                let mut out = [[0.; 3]; 2];
                let s = [[0.2, 0., 0.], [-0.3, 0., 0.]];
                let ht = super::spectroscopy::linear(first, Some(&s));
                series.outgoing_ht(seq, ht, &mut series.project_ht(&s), &mut out);
                for (analytic, check) in [amp, first[0], first[1], out[0][0]].iter().zip(numeric) {
                    assert!(
                        (analytic - check).abs() < 2e-12,
                        "{analytic} versus {check}"
                    );
                }
                found = true;
            }
            Ok(())
        })
        .unwrap();
    assert!(found && (1. - c.probability).abs() < 1e-10);
    assert_eq!(c.states, 496);
}

/// An identity map also verifies the enumerator for repeated quanta in
/// more than two modes and the loss of norm at a deliberately low cutoff.
#[test]
fn identity_and_lost_dimension() {
    let mut input = model(Array2::eye(7), vec![0.; 7], vec![1234.; 7], vec![1234.; 7]);
    let map = HarmonicMap::from_duschinsky(&input).unwrap();
    let c = map
        .progression(Absorption, 6, 1800)
        .unwrap()
        .visit(true, |v, _, f, one| {
            assert!((f - f64::from(u8::from(v.is_empty()))).abs() < 1e-12);
            for (i, a) in one.iter().enumerate() {
                assert!((a - f64::from(u8::from(v == [i]))).abs() < 1e-12);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(c.states, 1716);
    assert!(map.progression(Absorption, 100, 2000000).is_err());
    input.rotation[(6, 6)] = 1e-9;
    assert!(HarmonicMap::from_duschinsky(&input).is_err());
    input.column_frequencies_cm1.pop();
    assert!(HarmonicMap::from_duschinsky(&input).is_err());
}
