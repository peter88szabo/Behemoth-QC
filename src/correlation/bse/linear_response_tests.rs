//! The solver has a closed form in one dimension and a limit the Tamm-Dancoff
//! path already covers, so both are checked against directly.

use ndarray::Array2;

use super::linear_response::solve_linear_response;

/// `[[a, b], [-b, -a]]` has eigenvalue `sqrt(a^2 - b^2)`.
#[test]
fn a_one_dimensional_problem_matches_the_closed_form() {
    for (a, b) in [(1.0_f64, 0.3_f64), (0.5, -0.2), (2.0, 1.9)] {
        let matrix_a = Array2::from_elem((1, 1), a);
        let matrix_b = Array2::from_elem((1, 1), b);
        let solution = solve_linear_response(&matrix_a, &matrix_b).unwrap();
        let expected = (a * a - b * b).sqrt();
        assert!(
            (solution.excitations[0] - expected).abs() < 1.0e-12,
            "A={a}, B={b}: got {}, closed form gives {expected}",
            solution.excitations[0]
        );
    }
}

/// With `B = 0` the full problem is the Tamm-Dancoff one, so its roots are
/// the eigenvalues of `A` and `X+Y` equals `X-Y`.
#[test]
fn a_vanishing_coupling_block_reduces_to_tamm_dancoff() {
    let mut a = Array2::<f64>::zeros((3, 3));
    a[(0, 0)] = 0.4;
    a[(1, 1)] = 0.7;
    a[(2, 2)] = 1.1;
    a[(0, 1)] = 0.05;
    a[(1, 0)] = 0.05;
    let b = Array2::<f64>::zeros((3, 3));

    let solution = solve_linear_response(&a, &b).unwrap();
    let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto).unwrap();
    let (values, _) = linalg.eigh(&a).unwrap();

    for (found, wanted) in solution.excitations.iter().zip(values.iter()) {
        assert!(
            (found - wanted).abs() < 1.0e-12,
            "got {found} where A's eigenvalue is {wanted}"
        );
    }
    for state in 0..3 {
        for pair in 0..3 {
            assert!(
                (solution.x_plus_y[(state, pair)] - solution.x_minus_y[(state, pair)]).abs()
                    < 1.0e-10,
                "X+Y and X-Y differ at ({state},{pair}) although B vanishes"
            );
        }
    }
}

/// The coupling block always lowers the roots: `sqrt(a^2 - b^2) < a`.
#[test]
fn the_coupling_block_lowers_every_root() {
    let mut a = Array2::<f64>::zeros((2, 2));
    a[(0, 0)] = 0.6;
    a[(1, 1)] = 0.9;
    let b = Array2::from_elem((2, 2), 0.1);

    let tda = solve_linear_response(&a, &Array2::zeros((2, 2))).unwrap();
    let full = solve_linear_response(&a, &b).unwrap();
    for state in 0..2 {
        assert!(
            full.excitations[state] < tda.excitations[state],
            "state {state}: full {} should sit below Tamm-Dancoff {}",
            full.excitations[state],
            tda.excitations[state]
        );
    }
}

/// An unstable reference makes `A - B` indefinite, which has no real
/// spectrum. Returning `sqrt` of a negative number instead would produce
/// silently meaningless energies.
#[test]
fn an_indefinite_difference_is_rejected() {
    let a = Array2::from_elem((1, 1), 0.3);
    let b = Array2::from_elem((1, 1), 0.5);
    let error = solve_linear_response(&a, &b).unwrap_err();
    assert!(
        error.to_string().contains("positive definite"),
        "the error should name the instability, got: {error}"
    );
}

#[test]
fn mismatched_blocks_are_rejected() {
    let a = Array2::<f64>::zeros((3, 3));
    let b = Array2::<f64>::zeros((2, 2));
    assert!(solve_linear_response(&a, &b).is_err());
}
