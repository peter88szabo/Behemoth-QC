use super::*;
use ndarray::array;

/// Both eigensolver paths must reject the formerly clamped direction, whose
/// norm would have been 0.01 in the physical overlap metric.
#[test]
fn dependent_overlap_is_rejected_by_both_solvers() {
    for small in [1e-12, 0.0, -1e-14] {
        let overlap = array![[1.0, 0.0], [0.0, small]];
        assert!(lowdin_orthogonalizer(&overlap, 1e-10).is_err());
        assert!(lowdin_orthogonalizer_divide_conquer(&overlap, 1e-10).is_err());
    }
}

/// A valid generalized eigenproblem must preserve orbital norms, the
/// electron count of a doubly occupied MO, and the original H C = S C e.
#[test]
fn accepted_overlap_preserves_metric_and_electron_count() {
    let overlap = array![[1.0, 0.2], [0.2, 1.0]];
    let h = array![[-1.0, 0.1], [0.1, 0.5]];
    for x in [
        lowdin_orthogonalizer(&overlap, 1e-10).unwrap(),
        lowdin_orthogonalizer_divide_conquer(&overlap, 1e-10).unwrap(),
    ] {
        let (energies, c) = diag_in_orthonormal_basis(&h, &x, 1).unwrap();
        let metric = c.t().dot(&overlap).dot(&c);
        let residual = h.dot(&c) - overlap.dot(&c).dot(&Array2::from_diag(&energies));
        assert!((&metric - &Array2::<f64>::eye(2))
            .iter()
            .all(|v| v.abs() < 1e-12));
        assert!(residual.iter().all(|v| v.abs() < 1e-12));
        let occupied = c.column(0);
        assert!((2.0 * occupied.dot(&overlap.dot(&occupied)) - 2.0).abs() < 1e-12);
    }
}

/// Invalid metrics must fail before entering LAPACK or the Jacobi solver.
#[test]
fn invalid_overlap_inputs_are_rejected() {
    for overlap in [
        Array2::zeros((0, 0)),
        Array2::zeros((2, 1)),
        array![[f64::NAN]],
    ] {
        assert!(lowdin_orthogonalizer(&overlap, 1e-10).is_err());
        assert!(lowdin_orthogonalizer_divide_conquer(&overlap, 1e-10).is_err());
    }
    assert!(lowdin_orthogonalizer(&Array2::eye(2), f64::NAN).is_err());
}
