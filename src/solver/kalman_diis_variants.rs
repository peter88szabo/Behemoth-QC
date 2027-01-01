//! Additional variants from the user's Kalman-SCF note. No extra Fock calls.
use super::*;

/// C: fresh inverse-action regression s = B*y. The regressor is itself a
/// residual difference: this is explicitly an errors-in-variables approximation.
pub(super) fn inverse_step(
    history: &VecDeque<Evaluation>,
    options: &KalmanDiisOptions,
    radius: f64,
) -> Option<(Vec<f64>, f64, usize, usize)> {
    let current = history.back()?;
    let pairs = history
        .iter()
        .zip(history.iter().skip(1))
        .map(|(a, b)| (difference(&b.r, &a.r), difference(&b.x, &a.x)))
        .collect::<Vec<_>>();
    let mut basis = Vec::new();
    // Include the entire current residual, so unseen action retains its prior.
    append_direction(&mut basis, &current.r, options.rank);
    for (y, _) in pairs.iter().rev() {
        append_direction(&mut basis, y, options.rank);
    }
    let m = basis.len();
    if m == 0 {
        return None;
    }
    let mut actions = basis
        .iter()
        .map(|v| scaled(v, -options.beta))
        .collect::<Vec<_>>();
    let mut covariance = (0..m)
        .map(|i| {
            (0..m)
                .map(|j| if i == j { options.prior.powi(2) } else { 0.0 })
                .collect()
        })
        .collect();
    let mut used = 0;
    for (y, s) in pairs {
        let amplitude = norm2(&y).sqrt();
        if amplitude <= 10.0 * options.noise_floor {
            continue;
        }
        let normalized = scaled(&y, amplitude.recip());
        let u = project(&basis, &normalized);
        if norm2(&difference(&normalized, &combine(&basis, &u))) > 1e-12 {
            continue;
        }
        let variance =
            (options.noise_floor / amplitude).powi(2) + (options.nonlinearity * amplitude).powi(2);
        action_update(
            &mut actions,
            &mut covariance,
            &u,
            &scaled(&s, amplitude.recip()),
            variance,
        )?;
        used += 1;
    }
    if used == 0 {
        return None;
    }
    let u = project(&basis, &current.r);
    let variance = dot(&u, &matvec(&covariance, &u));
    if !variance.is_finite() || variance < -1e-12 * norm2(&current.r) {
        return None;
    }
    let mut step = scaled(&combine(&actions, &u), -1.0);
    let length = norm2(&step).sqrt();
    if !length.is_finite() || length <= 1e-30 {
        return None;
    }
    // A correction-uncertainty trust bound, NOT a predicted residual decrease.
    let fraction = (radius / (length + (options.risk * variance.max(0.0)).sqrt())).min(1.0);
    for value in &mut step {
        *value *= fraction;
    }
    Some((step, variance.max(0.0) * fraction * fraction, m, used))
}

/// Convex QP on a nonnegative simplex INCLUDING the zero-step vertex:
/// min 1/2 a'H a + g'a, a>=0, sum(a)<=1. Enumerate <=3-dimensional faces.
fn bounded_weights(h: &[Vec<f64>], g: &[f64]) -> Option<Vec<f64>> {
    let n = g.len();
    if n == 0 || n > 3 {
        return None;
    }
    let scale = (0..n).map(|i| h[i][i].abs()).fold(0.0, f64::max);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let mut best = vec![0.0; n];
    let mut value = 0.0;
    for mask in 1usize..(1 << n) {
        let active = (0..n).filter(|i| mask & (1 << i) != 0).collect::<Vec<_>>();
        for boundary in [false, true] {
            let m = active.len();
            let size = m + usize::from(boundary);
            let mut a = vec![vec![0.0; size]; size];
            let mut b = vec![0.0; size];
            for i in 0..m {
                b[i] = -g[active[i]] / scale;
                for j in 0..m {
                    a[i][j] = h[active[i]][active[j]] / scale;
                }
                if boundary {
                    a[i][m] = 1.0;
                    a[m][i] = 1.0;
                }
            }
            if boundary {
                b[m] = 1.0;
            }
            let Ok(solution) = gauss_jordan_solve(&mut a, &mut b) else {
                continue;
            };
            if solution[..m].iter().any(|x| !x.is_finite() || *x < -1e-10)
                || solution[..m].iter().sum::<f64>() > 1.0 + 1e-10
            {
                continue;
            }
            let mut weights = vec![0.0; n];
            for i in 0..m {
                weights[active[i]] = solution[i].max(0.0);
            }
            let total = weights.iter().sum::<f64>().max(1.0);
            for x in &mut weights {
                *x /= total;
            }
            let objective = dot(g, &weights) + 0.5 * dot(&weights, &matvec(h, &weights));
            if objective < value {
                best = weights;
                value = objective;
            }
        }
    }
    (value < 0.0).then_some(best)
}

/// D2: bounded mixture of DIIS, fixed-point, and direct-response directions.
/// Full shared covariance is retained. Capping each vertex bounds any mixture.
pub(super) fn bank_step(
    model: &ActionModel,
    residual: &[f64],
    diis: &[f64],
    options: &KalmanDiisOptions,
) -> Option<Vec<f64>> {
    let response = model.risk_step(residual, options.risk, options.trust_radius)?;
    let mut directions = vec![
        scaled(diis, options.alpha_max),
        scaled(residual, options.beta),
        response,
    ];
    for d in &mut directions {
        let fraction = (options.trust_radius / norm2(d).sqrt().max(1e-30)).min(1.0);
        for x in d {
            *x *= fraction;
        }
    }
    let coordinates = directions
        .iter()
        .map(|d| project(&model.basis, d))
        .collect::<Vec<_>>();
    let actions = directions
        .iter()
        .map(|d| model.predict(d).map(|v| v.0))
        .collect::<Option<Vec<_>>>()?;
    let h = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| {
                    dot(&actions[i], &actions[j])
                        + options.risk
                            * dot(&coordinates[i], &matvec(&model.covariance, &coordinates[j]))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let g = actions.iter().map(|v| dot(residual, v)).collect::<Vec<_>>();
    let weights = bounded_weights(&h, &g)?;
    Some(combine(&directions, &weights))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kalman_inverse_has_correct_secant_sign_and_uncertainty_bound() {
        let history = VecDeque::from([
            Evaluation {
                id: 1,
                x: vec![0.0],
                r: vec![1.0],
            },
            Evaluation {
                id: 2,
                x: vec![0.2],
                r: vec![0.6],
            },
        ]);
        let options = KalmanDiisOptions {
            mode: KalmanDiisMode::Inverse,
            nonlinearity: 0.0,
            noise_floor: 1e-12,
            ..Default::default()
        };
        let (step, _, _, used) = inverse_step(&history, &options, 10.0).unwrap();
        assert!((step[0] - 0.3).abs() < 1e-12);
        assert_eq!(used, 1);
        let (limited, _, _, _) = inverse_step(&history, &options, 0.01).unwrap();
        assert!(norm2(&limited).sqrt() <= 0.010000000001);
    }
    #[test]
    fn kalman_inverse_keeps_unseen_baseline_action() {
        let history = VecDeque::from([
            Evaluation {
                id: 1,
                x: vec![0.0, 0.0],
                r: vec![0.0, 1.0],
            },
            Evaluation {
                id: 2,
                x: vec![1.0, 0.0],
                r: vec![-2.0, 1.0],
            },
        ]);
        let options = KalmanDiisOptions {
            mode: KalmanDiisMode::Inverse,
            nonlinearity: 0.0,
            noise_floor: 1e-12,
            ..Default::default()
        };
        let (step, var, _, _) = inverse_step(&history, &options, 10.0).unwrap();
        assert!((step[0] + 1.0).abs() < 1e-12 && (step[1] - 1.0).abs() < 1e-12);
        assert!((var - 1.0).abs() < 1e-12);
    }
    #[test]
    fn kalman_bank_qp_obeys_bounds_and_cross_terms() {
        let identity = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let a = bounded_weights(&identity, &[-2.0, -0.5]).unwrap();
        assert!((a[0] - 1.0).abs() < 1e-12 && a[1].abs() < 1e-12);
        let a = bounded_weights(&identity, &[-0.2, -0.3]).unwrap();
        assert!((a[0] - 0.2).abs() < 1e-12 && (a[1] - 0.3).abs() < 1e-12);
        let a = bounded_weights(&[vec![1.0, 0.8], vec![0.8, 1.0]], &[-0.5, -0.5]).unwrap();
        assert!((a[0] - 0.5 / 1.8).abs() < 1e-12 && (a[1] - 0.5 / 1.8).abs() < 1e-12);
        assert!(bounded_weights(&identity, &[0.1, 0.2]).is_none());
    }
}
