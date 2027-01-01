use super::jacobi;
use crate::numeric::linalg::{Backend, LinAlg};
use ndarray::array;

/// Already diagonal matrices still require a paired column permutation.
#[test]
fn diagonal_eigenpairs_honor_both_sort_orders() {
    let matrix = vec![
        vec![2.0, 0.0, 0.0],
        vec![0.0, -1.0, 0.0],
        vec![0.0, 0.0, 0.5],
    ];
    for (order, expected, columns) in [
        (1, vec![-1.0, 0.5, 2.0], vec![1, 2, 0]),
        (-1, vec![2.0, 0.5, -1.0], vec![0, 2, 1]),
        (0, vec![2.0, -1.0, 0.5], vec![0, 1, 2]),
    ] {
        let (vectors, energies) = jacobi(&matrix, 100, 1e-10, order);
        assert_eq!(energies, expected);
        for (column, &row) in columns.iter().enumerate() {
            assert_eq!(vectors[row][column], 1.0);
        }
    }
}

/// Exercise both public pure-backend routes used by SCF, including a matrix
/// whose tiny off-diagonal terms are below the Jacobi convergence threshold.
#[test]
fn pure_backend_orders_initially_converged_matrices() {
    let solver = LinAlg::new(Backend::Pure).unwrap();
    let matrix = array![[0.0, 1e-12], [1e-12, -1.0]];
    for (energies, vectors) in [
        solver.eigh(&matrix).unwrap(),
        solver.eigh_divide_conquer(&matrix).unwrap(),
    ] {
        assert_eq!(energies.to_vec(), vec![-1.0, 0.0]);
        assert_eq!(vectors[(1, 0)], 1.0);
        let residual = matrix.dot(&vectors) - vectors.dot(&ndarray::Array2::from_diag(&energies));
        assert!(residual.iter().all(|value| value.abs() <= 1e-10));
    }
}
