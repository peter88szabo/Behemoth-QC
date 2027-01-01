use super::*;
use ndarray::array;

fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    let error = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(error < tolerance, "maximum error {error:e}");
}

#[test]
fn kalman_frobenius_packing_and_orthogonal_rotation() {
    let a = array![[1.2, 0.3, -0.7], [0.3, -0.2, 0.8], [-0.7, 0.8, 2.1]];
    let q = array![[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]];
    let packed = pack_fock(&a);
    close(&[norm2(&packed)], &[a.iter().map(|x| x * x).sum()], 1e-13);
    close(
        unpack_fock(&packed, 3).as_slice().unwrap(),
        a.as_slice().unwrap(),
        1e-14,
    );
    close(
        &[norm2(&pack_fock(&q.t().dot(&a).dot(&q)))],
        &[norm2(&packed)],
        1e-13,
    );
}

#[test]
fn kalman_update_has_exact_single_broyden_limit() {
    let mut l = vec![vec![0.2, -0.3, 0.4], vec![0.7, 0.1, -0.2]];
    let old = l.clone();
    let u = [0.3, -0.8];
    let y = [0.5, -0.2, 0.9];
    let innovation = difference(&y, &combine(&old, &u));
    let mut c = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    action_update(&mut l, &mut c, &u, &y, 0.0).unwrap();
    close(&combine(&l, &u), &y, 1e-14);
    for j in 0..2 {
        close(
            &l[j],
            &old[j]
                .iter()
                .zip(&innovation)
                .map(|(x, e)| x + e * u[j] / norm2(&u))
                .collect::<Vec<_>>(),
            1e-14,
        );
    }
    close(&matvec(&c, &u), &[0.0, 0.0], 1e-14);
}

#[test]
fn kalman_joseph_replay_matches_independent_batch_normal_equations() {
    let initial = vec![vec![0.2, -0.3, 0.4], vec![0.7, 0.1, -0.2]];
    let inputs = [[1.0, 0.2], [-0.4, 1.2], [0.3, -0.7]];
    let outputs = [[0.3, 0.8, -0.2], [0.7, -0.3, 0.5], [-0.1, 0.9, 0.4]];
    let variances = [0.1, 0.3, 0.2];
    let mut l = initial.clone();
    let mut c = vec![vec![1.7, 0.0], vec![0.0, 1.7]];
    let mut precision = vec![vec![1.0 / 1.7, 0.0], vec![0.0, 1.0 / 1.7]];
    let mut natural = initial
        .iter()
        .map(|v| scaled(v, 1.0 / 1.7))
        .collect::<Vec<_>>();
    for k in 0..3 {
        action_update(&mut l, &mut c, &inputs[k], &outputs[k], variances[k]).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                precision[i][j] += inputs[k][i] * inputs[k][j] / variances[k];
            }
            for row in 0..3 {
                natural[i][row] += outputs[k][row] * inputs[k][i] / variances[k];
            }
        }
    }
    for row in 0..3 {
        let mut rhs = vec![natural[0][row], natural[1][row]];
        let reference = gauss_jordan_solve(&mut precision.clone(), &mut rhs).unwrap();
        close(&[l[0][row], l[1][row]], &reference, 1e-13);
    }
    for j in 0..2 {
        let mut rhs = vec![0.0; 2];
        rhs[j] = 1.0;
        let reference = gauss_jordan_solve(&mut precision.clone(), &mut rhs).unwrap();
        close(&[c[0][j], c[1][j]], &reference, 1e-13);
    }
    assert!(c[0][0] > 0.0 && c[1][1] > 0.0 && c[0][0] * c[1][1] > c[0][1] * c[1][0]);
}

#[test]
fn kalman_risk_uses_all_outputs_and_obeys_trust_radius() {
    close(
        &[risk_alpha(&[-1.0, 0.5], &[1.0, -0.2], 0.7, 1.0, 1.0)],
        &[1.1 / 1.74],
        1e-14,
    );
    assert_eq!(risk_alpha(&[1.0], &[1.0], 0.1, 1.0, 1.0), 0.0);
    let model = ActionModel {
        basis: vec![vec![1.0, 0.0]],
        actions: vec![vec![1.0, 10.0]],
        covariance: vec![vec![0.0]],
        used_pairs: 1,
    };
    close(
        &model.risk_step(&[-1.0, 1.0], 0.0, 10.0).unwrap(),
        &[-9.0 / 101.0, 0.0],
        1e-12,
    );
    assert!(norm2(&model.risk_step(&[-1.0, 1.0], 0.0, 0.01).unwrap()).sqrt() <= 0.010000000001);
    assert!(model.predict(&[0.0, 1.0]).is_none());
}

fn sample_history() -> VecDeque<Evaluation> {
    [
        [0.0, 0.0, 0.0],
        [0.4, 0.1, -0.2],
        [0.3, -0.1, 0.05],
        [0.1, 0.04, 0.08],
    ]
    .iter()
    .enumerate()
    .map(|(id, x)| Evaluation {
        id,
        x: x.to_vec(),
        r: vec![
            -1.2 * x[0] + 0.2 * x[1] + 0.1,
            0.1 * x[0] - 0.8 * x[1] - 0.2,
            -1.4 * x[2] + 0.07 * x[1] + 0.04,
        ],
    })
    .collect()
}

#[test]
fn kalman_fresh_replay_does_not_double_count_and_retains_unseen_prior() {
    let history = sample_history();
    let d = [0.1, 0.2, -0.03];
    let opts = KalmanDiisOptions::default();
    let first = ActionModel::fit(&history, &d, &opts).unwrap();
    let second = ActionModel::fit(&history, &d, &opts).unwrap();
    assert_eq!(first.actions, second.actions);
    assert_eq!(first.covariance, second.covariance);
    let history = VecDeque::from([
        Evaluation {
            id: 0,
            x: vec![0.0, 0.0],
            r: vec![0.0, 0.0],
        },
        Evaluation {
            id: 1,
            x: vec![1.0, 0.0],
            r: vec![-2.0, 0.0],
        },
    ]);
    let model = ActionModel::fit(&history, &[0.0, 1.0], &opts).unwrap();
    let (action, variance) = model.predict(&[0.0, 1.0]).unwrap();
    close(&action, &[0.0, -1.0], 1e-14);
    close(&[variance], &[1.0], 1e-14);
}

#[test]
fn kalman_normalized_rank_test_retains_small_independent_steps() {
    let mut basis = Vec::new();
    append_direction(&mut basis, &[1e8, 0.0], 8);
    append_direction(&mut basis, &[1e-12, 1e-12], 8);
    assert_eq!(basis.len(), 2);
    close(&[dot(&basis[0], &basis[1])], &[0.0], 1e-14);
}

#[test]
fn kalman_observation_identity_epoch_reset_and_parameter_validation() {
    let mut controller = KalmanDiis::new(KalmanDiisOptions::default()).unwrap();
    controller
        .observe_actual(1, 0, vec![0.0], vec![1.0], 0.1)
        .unwrap();
    assert!(controller
        .observe_actual(1, 0, vec![0.0], vec![1.0], 0.1)
        .is_err());
    assert!(controller
        .observe_actual(2, 0, vec![f64::NAN], vec![1.0], 0.1)
        .is_err());
    controller
        .observe_actual(1, 1, vec![0.0, 1.0], vec![1.0, 2.0], 0.1)
        .unwrap();
    assert_eq!(controller.history.len(), 1);
    assert_eq!(controller.current_trial().unwrap(), [0.0, 1.0]);
    for value in [
        "diis,history=0",
        "diis,risk=-1",
        "diis,prior=nan",
        "diis,alpha=0",
        "diis,unknown=1",
        "diis,rank=33",
        "diis,scale=2",
        "no-such-mode",
    ] {
        assert!(KalmanDiisOptions::parse(value).is_err(), "{value}");
    }
    let settings = KalmanDiisOptions::parse("d1,prior=0.3,history=6,rank=4,alpha=1.5").unwrap();
    assert_eq!(settings.mode, KalmanDiisMode::Diis);
    assert_eq!(settings.prior, 0.3);
}

#[test]
fn kalman_proposal_is_invariant_under_fixed_orthogonal_coordinates() {
    let rotation = |v: &[f64]| vec![0.6 * v[0] - 0.8 * v[1], 0.8 * v[0] + 0.6 * v[1], v[2]];
    let history = sample_history();
    let direction = [0.1, 0.2, -0.03];
    let rotated = history
        .iter()
        .map(|p| Evaluation {
            id: p.id,
            x: rotation(&p.x),
            r: rotation(&p.r),
        })
        .collect();
    let options = KalmanDiisOptions::default();
    let first = ActionModel::fit(&history, &direction, &options).unwrap();
    let second = ActionModel::fit(&rotated, &rotation(&direction), &options).unwrap();
    let (v, var) = first.predict(&direction).unwrap();
    let (vr, varr) = second.predict(&rotation(&direction)).unwrap();
    close(&rotation(&v), &vr, 1e-12);
    close(&[var], &[varr], 1e-12);
}

#[test]
fn kalman_shadow_preserves_actual_scf_trajectory_and_build_count() {
    use crate::numeric::linalg::{Backend, LinAlg};
    use crate::solver::restricted_scf::{run_restricted_scf_with_kalman, RestrictedScfBuild};
    let linalg = LinAlg::new(Backend::Auto).unwrap();
    let options = crate::hamiltonian::hartree_fock::RhfOptions::default().restricted_scf_options();
    let run = |settings: Option<&KalmanDiisOptions>| {
        let mut builds = 0;
        let mut trace = Vec::new();
        let core = array![[-1.0, 0.12], [0.12, 0.2]];
        let result = run_restricted_scf_with_kalman(
            &linalg,
            &Array2::eye(2),
            &Array2::eye(2),
            1,
            array![[2.0, 0.0], [0.0, 0.0]],
            0.0,
            &options,
            settings,
            |input| {
                builds += 1;
                let d = input.density;
                let f = &core
                    + &array![
                        [0.3 * d[(1, 1)], -0.1 * d[(0, 1)]],
                        [-0.1 * d[(1, 0)], 0.3 * d[(0, 0)]]
                    ];
                let energy = 0.5 * (d * (&core + &f)).sum();
                Ok(RestrictedScfBuild {
                    effective_matrix: f,
                    electronic_energy: energy,
                    method_data: (),
                })
            },
            |record, _| {
                trace.push((
                    record.total_energy,
                    record.density_rms,
                    record.commutator_rms,
                ))
            },
        )
        .unwrap();
        assert_eq!(builds, result.iterations.len() + 1);
        (trace, result.density, builds)
    };
    let baseline = run(None);
    let shadow = run(Some(&KalmanDiisOptions {
        mode: KalmanDiisMode::Shadow,
        ..Default::default()
    }));
    assert!(baseline.0.len() > 3);
    assert_eq!(baseline, shadow);
    let control = run(Some(&KalmanDiisOptions {
        mode: KalmanDiisMode::ScaledDiis,
        ..Default::default()
    }));
    assert!((control.0.last().unwrap().0 - baseline.0.last().unwrap().0).abs() < 1e-8);
    assert!((control.1 - baseline.1).iter().all(|x| x.abs() < 1e-5));
}
