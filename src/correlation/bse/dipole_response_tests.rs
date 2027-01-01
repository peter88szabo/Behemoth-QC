//! Independent tests of BSE charge poles, tensor normalisation and
//! the Casimir-Polder integral. Use small real matrices with nonzero B
//! so an accidental X-only or TDA contraction fails numerically.

use super::{
    solve_bse_tda, solve_linear_response, transition_properties, BseDipoleResponse, BseSpin,
    SINGLET_FACTOR, UNRESTRICTED_FACTOR,
};
use ndarray::{array, Array2};

/// Compare signed entries, including nearly vanishing off-diagonals.
fn close(x: f64, expected: f64, tol: f64) {
    assert!(
        (x - expected).abs() <= tol * expected.abs().max(1.0),
        "{x:.14e} vs {expected:.14e}"
    );
}

/// Direct two-coordinate inverse, independent of LAPACK diagonalisation.
fn inverse(x: &Array2<f64>) -> Array2<f64> {
    let det = x[[0, 0]] * x[[1, 1]] - x[[1, 0]] * x[[0, 1]];
    assert!(det > 0.0);
    array![[x[[1, 1]], -x[[0, 1]]], [-x[[1, 0]], x[[0, 0]]]] / det
}

/// Two coupled modes have distinct X+Y and X-Y and noncommuting A±B.
/// Compare the full tensor with a driven response, also for B=0 (TDA).
/// All inputs are in atomic units.
#[test]
fn dipole_response_agrees_with_charge_resolvent() {
    let a = array![[0.64, -0.07], [-0.07, 0.83]];
    let d = array![[0.38, -0.21, 0.5], [0.11, 0.5, 0.77]];
    for tda in [false, true] {
        let b = if tda {
            Array2::zeros((2, 2))
        } else {
            array![[0.12, 0.093], [0.093, -0.06]]
        };
        let (e, x) = if tda {
            let mode = solve_bse_tda(&a, BseSpin::Singlet).unwrap();
            (mode.excitations, mode.amplitudes)
        } else {
            let mode = solve_linear_response(&a, &b).unwrap();
            (mode.excitations, mode.x_plus_y)
        };
        for spin in [SINGLET_FACTOR, UNRESTRICTED_FACTOR] {
            let moments = transition_properties(&e, &x, &d, spin).unwrap();
            let response = BseDipoleResponse::from_poles(2, &e, &moments.dipoles).unwrap();
            close(
                response.oscillator_strength_sum(),
                moments.oscillator_strengths.iter().sum(),
                1e-14,
            );
            let mut last = f64::INFINITY;
            for u in [0.0, 0.017, 0.247, 0.98, 3.4, 97.0] {
                let driven = inverse(&(&a + &b + inverse(&(&a - &b)) * (u * u)));
                let expected = d.t().dot(&driven.dot(&d)) * (2.0 * spin * spin);
                let actual = response.polarizability(u).unwrap();
                for i in 0..3 {
                    for j in 0..3 {
                        close(actual[i][j], expected[[i, j]], 2e-13);
                        assert_eq!(actual[i][j], actual[j][i]);
                    }
                }
                let iso = trace_mean(actual);
                assert!(0.0 < iso && iso < last);
                last = iso;
            }
            close(
                1e16 * trace_mean(response.polarizability(1e8).unwrap()),
                response.oscillator_strength_sum(),
                2e-13,
            );
        }
    }
}

/// Orientational average of a Cartesian dipole polarizability.
fn trace_mean(a: [[f64; 3]; 3]) -> f64 {
    (a[0][0] + a[1][1] + a[2][2]) / 3.0
}

/// Independent integration of the returned tensors, u = tan(t) with
/// 0 < t < pi/2. Midpoints avoid infinities at the upper endpoint.
fn quadrature(a: &BseDipoleResponse, b: &BseDipoleResponse) -> f64 {
    let n = 2048;
    let h = std::f64::consts::FRAC_PI_2 / n as f64;
    let mut sum = 0.0;
    for k in 0..n {
        let u = (h * (k as f64 + 0.5)).tan();
        sum += (1.0 + u * u)
            * trace_mean(a.polarizability(u).unwrap())
            * trace_mean(b.polarizability(u).unwrap());
    }
    sum * 3.0 * h / std::f64::consts::PI
}

/// Include coincident poles and a dark state. For a single isotropic
/// oscillator the London result is 3 omega alpha(0)^2 / 4.
#[test]
fn dipole_response_c6_matches_london_and_independent_quadrature() {
    let a = BseDipoleResponse::from_poles(1, &[0.2], &[[1.1, 0.0, -0.3]]).unwrap();
    let b = BseDipoleResponse::from_poles(
        4,
        &[0.1, 0.2, 0.2, 7.0],
        &[
            [0.0; 3],
            [0.0, 0.9, -0.01],
            [0.5, 0.0, 0.0],
            [-0.4, 0.4, 0.35],
        ],
    )
    .unwrap();
    assert_eq!(b.pole_count(), 4);
    let alpha = trace_mean(a.polarizability(0.0).unwrap());
    close(a.c6_with(&a).unwrap(), 0.75 * 0.2 * alpha.powi(2), 1e-14);
    for (x, y) in [(&a, &a), (&b, &b), (&a, &b)] {
        let exact = x.c6_with(y).unwrap();
        close(exact, y.c6_with(x).unwrap(), 1e-14);
        close(exact, quadrature(x, y), 2e-13);
    }
}

/// A zero root or partial set of positive roots is not a physical static
/// spectrum, even if the invalid or missing root is nominally dark.
#[test]
fn dipole_response_rejects_bad_poles_missing_roots_and_unphysical_grid() {
    let mu = [[0.0, 0.6, 0.1]];
    assert!(BseDipoleResponse::from_poles(2, &[1.0], &mu).is_err());
    assert!(BseDipoleResponse::from_poles(0, &[], &[]).is_err());
    assert!(BseDipoleResponse::from_poles(1, &[1.0], &[]).is_err());
    assert!(BseDipoleResponse::from_poles(1, &[0.1], &[[f64::NAN; 3]]).is_err());
    let response = BseDipoleResponse::from_poles(1, &[1.0], &mu).unwrap();
    for x in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(response.polarizability(x).is_err());
        assert!(BseDipoleResponse::from_poles(1, &[x], &mu).is_err());
    }
    assert!(BseDipoleResponse::from_poles(1, &[0.0], &mu).is_err());
}
