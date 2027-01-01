//! Limiting cases, irreversible loss, tagged returns and long time scales.
use super::*;

fn edge(i: usize, t: Option<usize>, k: f64, mark: bool) -> KineticEdge {
    KineticEdge {
        source: i,
        target: t,
        rate_per_s: k,
        mark,
    }
}
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 3e-11 * b.abs().max(1e-300),
        "{a:.16e} != {b:.16e}"
    );
}

/// An exact exponential with two branches. The zero-rate channel has no
/// conditional time. Trace points do not enter the integrated solution.
#[test]
fn isolated() -> Result<()> {
    let m = KineticModel::new(
        &[1.],
        &[
            edge(0, None, 1e8, false),
            edge(0, None, 3e8, false),
            edge(0, None, 0., false),
        ],
    )?;
    let sol = m.solve()?;
    close(sol.survival_time_s, 2.5e-9);
    close(sol.total.channels[0].count, 0.25);
    close(sol.total.channels[1].mean_time_s().unwrap(), 2.5e-9);
    assert_eq!(sol.total.channels[2].mean_time_s(), None);
    for p in m.trace(&[0., 1e-20, 2.5e-9, 1e-7, 1.])? {
        let exponent = -4e8 * p.time_s;
        close(p.prompt[0], exponent.exp());
        close(p.prompt_yield[0], -0.25 * exponent.exp_m1());
        assert_eq!(p.delayed_yield[0], 0.);
    }
    Ok(())
}

/// Two-state formula in the accompanying derivation. Both reverse ISC
/// and the *second* ISC can recur. The forward count exceeds one.
#[test]
fn delayed_returns() -> Result<()> {
    let (a, b, f, q, p) = (9.0, 18.0, 0.6, 0.4, 2.0);
    let s = f + q + a;
    let t = p + b;
    let d = s * t - a * b;
    let m = KineticModel::new(
        &[1., 0.],
        &[
            edge(0, Some(1), a, false),
            edge(1, Some(0), b, true),
            edge(0, None, f, false),
            edge(0, None, q, false),
            edge(1, None, p, false),
        ],
    )?;
    let r = m.solve()?;
    close(r.survival_time_s, (t + a) / d);
    close(r.total.residence_s[0], t / d);
    close(r.total.first_s2[0], (t * t + a * b) / (d * d));
    close(r.total.first_s2[1], a * (s + t) / (d * d));
    close(r.total.channels[2].count, f * t / d);
    close(r.total.channels[4].count, a * p / d);
    close(r.prompt.channels[2].count, f / s);
    close(r.prompt.channels[2].mean_time_s().unwrap(), 1. / s);
    close(r.delayed.channels[2].count, f * t / d * a * b / (s * t));
    close(
        r.delayed.channels[2].mean_time_s().unwrap(),
        1. / s + (s + t) / d,
    );
    assert!(r.total.channels[0].count > 1.);
    for z in m.trace(&[0., 0.001, 0.01, 0.2, 0.7, 100.])? {
        let time = z.time_s;
        let x = (-s * time).exp();
        let y = (-t * time).exp();
        close(z.prompt[0], x);
        close(z.prompt[1], a * (x - y) / (t - s));
        close(z.prompt_yield[2], f * (1. - x) / s);
        let half = (s + t) / 2.;
        let v = ((s - t).powi(2) / 4. + a * b).sqrt();
        let low = (-(half - v) * time).exp();
        let hi = (-(half + v) * time).exp();
        close(
            z.prompt[0] + z.delayed[0],
            (low + hi) * 0.5 + (t - s) * (low - hi) / (4. * v),
        );
        close(z.prompt[1] + z.delayed[1], a * (low - hi) / (2. * v));
        if time == 100. {
            close(z.delayed_yield[2], r.delayed.channels[2].count);
        }
    }
    Ok(())
}

/// A tiny marked contribution is lost by subtracting prompt from total.
/// Solve from the positive source B u0 instead.
#[test]
fn weak_mark_and_dark_triplet() -> Result<()> {
    let m = KineticModel::new(
        &[0., 1.],
        &[
            edge(0, None, 5., false),
            edge(1, None, 1., false),
            edge(1, Some(0), 1e-22, true),
        ],
    )?;
    let s = m.solve()?;
    close(s.delayed.channels[0].count, 1e-22);
    close(s.delayed.channels[0].mean_time_s().unwrap(), 1.2);
    close(s.prompt.channels[1].count, 1.);
    close(m.trace(&[200.])?[0].delayed_yield[0], 1e-22);
    Ok(())
}

/// Resolving a very rare decay within an otherwise fast communicating
/// class requires keeping the exits separate from the outgoing diagonals.
#[test]
fn nearly_reversible_stiff_cycle() -> Result<()> {
    let m = KineticModel::new(
        &[0.5, 0.5],
        &[
            edge(0, Some(1), 1e20, false),
            edge(1, Some(0), 1e20, true),
            edge(0, None, 1., false),
            edge(1, None, 1., false),
        ],
    )?;
    let s = m.solve()?;
    close(s.survival_time_s, 1.);
    close(s.total.channels[0].count, 5e19);
    for p in m.trace(&[0., 1e-19, 1e-6, 1., 100.])? {
        close(p.prompt[0] + p.delayed[0], 0.5 * (-p.time_s).exp());
        close(
            p.prompt_yield[2] + p.delayed_yield[2],
            -0.5 * (-p.time_s).exp_m1(),
        );
    }
    Ok(())
}

/// More than one marked branch and an unprepared source. Verify that
/// terminal yields and time moments add for a mixture of initial pulses.
#[test]
fn arbitrary_graph_linearity() -> Result<()> {
    let e = [
        edge(0, Some(1), 6., false),
        edge(1, Some(2), 3., true),
        edge(2, Some(0), 1., true),
        edge(1, Some(0), 4., false),
        edge(2, None, 3., false),
        edge(0, None, 7., false),
        edge(3, None, 8., false),
        edge(0, Some(1), 5., true),
    ];
    let a = KineticModel::new(&[1., 0., 0., 0.], &e)?.solve()?;
    let b = KineticModel::new(&[0., 1., 0., 0.], &e)?.solve()?;
    let m = KineticModel::new(&[0.3, 0.7, 0., 0.], &e)?;
    let c = m.solve()?;
    let p = &m.trace(&[1e3])?[0];
    for j in 0..e.len() {
        let av = a.delayed.channels[j];
        let bv = b.delayed.channels[j];
        close(c.delayed.channels[j].count, 0.3 * av.count + 0.7 * bv.count);
        close(
            c.delayed.channels[j].first_s,
            0.3 * av.first_s + 0.7 * bv.first_s,
        );
        if e[j].target.is_none() {
            close(p.prompt_yield[j], c.prompt.channels[j].count);
            close(p.delayed_yield[j], c.delayed.channels[j].count);
        }
    }
    Ok(())
}

#[test]
fn reject_invalid_models_and_time_grids() -> Result<()> {
    let term = edge(0, None, 2., false);
    for k in [-0.1, f64::INFINITY, f64::NAN] {
        assert!(KineticModel::new(&[1.], &[term, edge(0, None, k, false)]).is_err());
    }
    assert!(KineticModel::new(&[0.2], &[term]).is_err());
    assert!(KineticModel::new(&[1.], &[term, edge(0, Some(0), 2., false)]).is_err());
    assert!(KineticModel::new(&[1.], &[term, edge(0, None, 1., true)]).is_err());
    assert!(KineticModel::new(
        &[1., 0., 0.],
        &[
            term,
            edge(1, Some(2), 1., false),
            edge(2, Some(1), 1., true),
            edge(2, None, 0., false)
        ]
    )
    .is_err());
    let m = KineticModel::new(&[1.], &[term])?;
    for v in [[0., 0.], [1., 0.], [-1., 1.], [0., f64::NAN]] {
        assert!(m.trace(&v).is_err());
    }
    Ok(())
}
