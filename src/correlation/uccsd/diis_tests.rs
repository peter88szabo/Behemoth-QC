//! Small Pulay systems with independently known least-squares solutions.
use super::Diis;

/// Compare components on the scale of these order-one trial amplitudes.
fn close(got: &[f64], expected: &[f64]) {
    assert_eq!(got.len(), expected.len());
    for (x, y) in got.iter().zip(expected) {
        assert!((x - y).abs() < 2e-12, "{got:?} expected {expected:?}");
    }
}

#[test]
fn duplicate_restart_preserves_the_latest_pair_and_recovers() {
    for scale in [1.0, 1e-14, 1e-200, 1e200] {
        let mut d = Diis::new(8);
        d.extrapolate(vec![1., 0.], vec![scale, 0.]);
        let step = d.extrapolate(vec![1., 0.], vec![scale, 0.]);
        close(&step, &[1., 0.]);
        assert_eq!(d.history.len(), 1);
        assert_eq!(d.history[0].error, [scale, 0.]);
        let next = d.extrapolate(vec![0., 1.], vec![0., scale]);
        close(&next, &[0.5, 0.5]);
        // The trials equal their true errors after dividing by scale.
        // The minimized squared norm is 1/2, versus 1 on a stale point.
        close(&[next[0] * next[0] + next[1] * next[1]], &[0.5]);
    }
}

#[test]
fn almost_dependent_errors_keep_the_newest_trial_without_resetting_its_error() {
    for delta in [0., 1e-10, 1e-8] {
        let mut d = Diis::new(4);
        d.extrapolate(vec![7., -3.], vec![1., 0.]);
        let trial = d.extrapolate(vec![2., 0.], vec![1., delta]);
        assert_eq!(d.history.len(), 1);
        assert_eq!(d.history[0].error, [1., delta]);
        close(&trial, &[2., 0.]);
        let mixed = d.extrapolate(vec![0., 2.], vec![0., 1.]);
        let w = (1.0 - delta) / (1.0 + (1.0 - delta).powi(2));
        close(&mixed, &[2.0 * w, 2.0 * (1.0 - w)]);
    }
}

#[test]
fn affine_constraint_preserves_real_residual_weights() {
    for scale in [1e-200, 1.0, 1e200] {
        let mut d = Diis::new(2);
        d.extrapolate(vec![1., 0.], vec![scale, 0.]);
        // Minimize c² + 4(1−c)². Normalizing the error directions
        // without changing the constraint would incorrectly give 1/2.
        close(
            &d.extrapolate(vec![0., 1.], vec![0., 2. * scale]),
            &[0.8, 0.2],
        );
        // An older entry must be evicted at depth two.
        close(&d.extrapolate(vec![2., 0.], vec![scale, 0.]), &[1.6, 0.2]);
    }
    // A dependent Gram matrix need not imply a singular *constrained*
    // problem. Opposite errors can cancel exactly with unequal weights.
    let mut d = Diis::new(3);
    d.extrapolate(vec![1.], vec![1.]);
    close(&d.extrapolate(vec![4.], vec![-2.]), &[2.]);
}

#[test]
fn repeated_restarts_and_exact_fixed_points_are_distinct() {
    let mut d = Diis::new(3);
    for k in 0..5 {
        let v = k as f64;
        close(&d.extrapolate(vec![v], vec![2.]), &[v]);
        assert_eq!(d.history.len(), 1);
        assert_eq!(d.history[0].error, [2.]);
    }
    close(&d.extrapolate(vec![8.], vec![0.]), &[8.]);
    assert!(d.history.is_empty());
    close(&d.extrapolate(vec![3.], vec![1.]), &[3.]);
}

#[test]
fn nearly_parallel_and_overflowing_combinations_fall_back_to_the_real_pair() {
    // Collinear errors separated only by their lengths can lead to
    // coefficients near ±10⁶, even if the affine sum rounds to one.
    let mut d = Diis::new(4);
    d.extrapolate(vec![1.], vec![1.]);
    close(&d.extrapolate(vec![8.], vec![1. + 1e-6]), &[8.]);
    assert_eq!(d.history.len(), 1);
    assert_eq!(d.history[0].error, [1. + 1e-6]);

    // The exact weights are 2 and −1. A finite linear solve does not
    // imply that the corresponding sum of amplitude vectors is finite.
    let mut d = Diis::new(3);
    d.extrapolate(vec![f64::MAX], vec![1.]);
    assert_eq!(d.extrapolate(vec![3.], vec![2.]), [3.]);
    assert_eq!(d.history.len(), 1);
    assert_eq!(d.history[0].error, [2.]);
}

#[test]
fn disabled_extrapolation_does_not_store_a_vector_pair() {
    for depth in [0, 1] {
        let mut d = Diis::new(depth);
        for step in [0.2, 0.1, 0.] {
            assert_eq!(d.extrapolate(vec![step], vec![step]), [step]);
            assert!(d.history.is_empty());
        }
    }
}
