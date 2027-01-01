//! Stress the two weighted series with measured and constructed traces.
use super::super::result::{AcResult, AcTimings};
use super::*;

/// Series measured 2026-10-03 (`ac_verbosity = 2`, n = 1..10).
const NAPHTHALENE: [f64; 10] = [
    -2.33, 3.24e-1, -2.05e-1, 9.06e-2, -5.21e-2, 2.99e-2, -1.78e-2, 1.13e-2, -6.95e-3, 4.66e-3,
];
const FORMALDEHYDE_ROOT_0: [f64; 10] = [
    -5.89e-1, 1.05e-1, -7.42e-2, 4.55e-2, -3.29e-2, 2.47e-2, -1.86e-2, 1.47e-2, -1.14e-2, 9.20e-3,
];
const FORMALDEHYDE_ROOT_2: [f64; 10] = [
    -5.38e-1, 8.10e-2, -3.05e-2, 2.21e-2, 4.82e-4, 1.18e-2, 7.62e-3, 1.16e-2, 1.22e-2, 1.53e-2,
];

/// Preserve the distinction between ordinary slow decay, growth hidden
/// by one weak ratio, and a large, sustained late oscillation.
#[test]
fn measured_series_separate_decay_and_instability() -> Result<()> {
    for traces in [&NAPHTHALENE, &FORMALDEHYDE_ROOT_0] {
        for state in statuses(traces, 1e-6)? {
            let AcnStatus::Unconverged {
                tail_estimate: Some(tail),
                last_increment,
                ..
            } = state
            else {
                panic!("{state:?}")
            };
            assert!(tail > 0.0 && tail < 10.0 * last_increment.abs());
        }
    }
    let large = [
        -2.4, 30.0, -20.0, 25.0, -24.0, 26.0, -25.0, 24.6, -24.4, 24.2,
    ];
    for traces in [&FORMALDEHYDE_ROOT_2, &large] {
        for state in statuses(traces, 1e-6)? {
            assert!(matches!(state, AcnStatus::Diverging { .. }), "{state:?}");
        }
    }
    Ok(())
}

#[test]
fn short_or_zero_series_do_not_invent_rates() -> Result<()> {
    for data in [&[-1.][..], &[0.], &[0., -0.1], &[-1., 0.4, -0.16]] {
        for state in statuses(data, 1e-6)? {
            assert!(matches!(state, AcnStatus::Insufficient { .. }));
            assert!(!state.usable());
            assert!(!summary("ACn", Some(state), 0., None, 1e-6).contains("NaN"));
        }
    }
    assert!(statuses(&[0.; 4], 1e-6)?.iter().all(AcnStatus::usable));
    for tol in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(statuses(&[1.], tol).is_err());
    }
    assert!(statuses(&[], 1e-6).is_err());
    assert!(accumulate(vec![1., f64::NAN], Default::default()).is_err());
    assert!(accumulate(vec![f64::MAX; 4], Default::default()).is_err());
    Ok(())
}

#[test]
fn a_single_cancellation_or_a_slow_tail_is_not_convergence() -> Result<()> {
    for traces in [
        [-1., 0.1, -0.01, 0.],
        [-1., 0., -0.01, 1e-19],
        [0., 0., 0.01, -0.01],
        [3.0e-6, -2.98e-6, 2.96e-6, -2.94e-6],
    ] {
        for state in statuses(&traces, 1e-6)? {
            assert!(!state.usable(), "{state:?}");
        }
    }
    for state in statuses(&[-1., 1e-2, -1e-3, 1e-4, -1e-5, 1e-6, -1e-7], 1e-6)? {
        assert!(state.usable(), "{state:?}");
    }
    Ok(())
}

/// At order ten the same 6 microhartree trace contributes 6/11 and 3
/// microhartree. Only the coupling-integrated series meets 1 microhartree.
#[test]
fn different_weights_produce_different_publishable_totals() -> Result<()> {
    let traces = vec![
        -1., 0.3, -0.1, 0.03, -0.002, 0.0004, -6e-5, 3.6e-5, -9e-6, 6e-6,
    ];
    let [a, b] = statuses(&traces, 1e-6)?;
    assert!(matches!(a,AcnStatus::Converged{last_increment,..} if last_increment==6e-6/11.0));
    assert!(matches!(b,AcnStatus::Unconverged{last_increment,..} if last_increment==3e-6));
    let series = accumulate(traces, Default::default())?;
    let partial = series.correlation();
    let mut result = AcResult {
        reference_energy: -20.,
        ac0: Some(-0.5),
        ac0_sectors: Default::default(),
        acn: Some(series),
        acn_status: Some(a),
        ac1n_status: Some(b),
        ffac0: None,
        discarded_active_modes: Default::default(),
        pairs: 0,
        dropped_pairs: 0,
        factor_rank: 0,
        timings: AcTimings::default(),
    };
    assert_eq!(result.total_acn(), Some(-20. + partial));
    assert_eq!(result.total_ac1n(), None);
    assert!(
        summary("ACn", Some(a), partial, result.total_acn(), 1e-6).contains("E(reference + ACn)")
    );
    for bad in [
        None,
        Some(b),
        Some(AcnStatus::Diverging {
            order: 10,
            growth: 1.3,
        }),
        Some(AcnStatus::Insufficient {
            order: 1,
            last_increment: -0.5,
        }),
        Some(AcnStatus::Converged {
            order: 8,
            last_increment: 0.,
        }),
    ] {
        result.acn_status = bad;
        assert_eq!(result.total_acn(), None);
        assert_eq!(result.total_ac0(), Some(-20.5));
        assert!(!summary("ACn", bad, partial, result.total_acn(), 1e-6).contains("E(reference +"));
    }
    Ok(())
}
