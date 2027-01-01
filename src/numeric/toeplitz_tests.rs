//! Dimensionless linear-algebra checks. Dense matrices are test oracles only.

use super::{dimensions, solve_complex_in_place, solve_real_in_place, Complex};
use ndarray::{Array1, Array2};
use ndarray_linalg::Solve;

/// A damped oscillatory correlation gives an HPD matrix with a genuine
/// phase. Use two different frequencies to exercise the general recursion.
/// A transposed row convention or interleaved columns fail this comparison.
#[test]
fn complex_columns_match_independent_dense_solves() {
    let mut worst = 0.0_f64;
    for n in [3_usize, 5, 9, 17, 33, 65, 129, 257] {
        let row: Vec<_> = (0..n)
            .map(|k| {
                let t = k as f64;
                Complex::from_polar((-0.15 * t).exp(), 0.45 * t)
                    + Complex::from_polar(0.7 * (-0.25 * t).exp(), -0.75 * t)
            })
            .collect();
        let dense = Array2::from_shape_fn((n, n), |(i, j)| {
            if j >= i {
                row[j - i]
            } else {
                row[i - j].conj()
            }
        });
        let original: Vec<_> = (0..3 * n)
            .map(|k| Complex::new((0.3 * k as f64).cos(), (0.25 * k as f64).sin()))
            .collect();
        let mut batch = original.clone();
        solve_complex_in_place(&row, &mut batch).unwrap();
        for (b, x) in original.chunks_exact(n).zip(batch.chunks_exact(n)) {
            let reference = dense.solve(&Array1::from_vec(b.to_vec())).unwrap();
            for (computed, expected) in x.iter().zip(reference.iter()) {
                worst = worst.max((computed - expected).norm());
            }
        }
        assert!(worst < 2e-10, "order {n}, max error {worst:e}");
    }
    eprintln!("Toeplitz complex vs dense, max absolute error {worst:e}");
}

/// The inverse of rho^|i-j| is tridiagonal. This independent linear-cost
/// oracle covers the FFT path at a large order without a dense allocation.
#[test]
fn real_large_system_matches_exact_inverse() {
    let n = 8193;
    let rho = 0.75_f64;
    let row: Vec<_> = (0..n).map(|i| rho.powi(i)).collect();
    let b: Vec<_> = (0..2 * n).map(|i| (0.01 * i as f64).cos()).collect();
    let mut x = b.clone();
    solve_real_in_place(&row, &mut x).unwrap();
    let mut worst = 0.0_f64;
    for (column, solution) in b.chunks_exact(row.len()).zip(x.chunks_exact(row.len())) {
        for (i, &v) in solution.iter().enumerate() {
            let expected = if i == 0 {
                column[0] - rho * column[1]
            } else if i + 1 == row.len() {
                column[i] - rho * column[i - 1]
            } else {
                (1.0 + rho * rho) * column[i] - rho * (column[i - 1] + column[i + 1])
            } / (1.0 - rho * rho);
            worst = worst.max((v - expected).abs());
        }
    }
    eprintln!("Toeplitz real vs exact, max absolute error {worst:e}");
    assert!(worst < 2e-9, "max error {worst:e}");
}

/// Dimension checks run before FFI, including sizes that would wrap the
/// upstream u32 arena product or RHS counter. Never allocate those sizes.
#[test]
fn rejects_unsupported_sizes_before_allocation() {
    for (n, count) in [(0, 0), (1, 1), (2, 2), (4, 4), (5, 0), (5, 6), (9, 8)] {
        assert!(dimensions(n, count).is_err());
    }
    let too_large = (1 << 23) + 1;
    assert!(dimensions(too_large, too_large).is_err());
    #[cfg(target_pointer_width = "64")]
    assert!(dimensions(3, u32::MAX as usize + 3).is_err());
}

/// Validate data and both reflection coefficients of a degree-two Schur
/// step. The final row below has a positive leading 2x2 minor but negative
/// determinant. Rejected calls must never expose a partial solution.
#[test]
fn rejects_invalid_matrices_and_preserves_input() {
    let mut b = [1., 2., 3.];
    for row in [
        [0., 0., 0.],
        [-1., 0., 0.],
        [1., f64::NAN, 0.],
        [1., 1., 1.],
        [1., 0.9, -0.5],
    ] {
        assert!(solve_real_in_place(&row, &mut b).is_err(), "{row:?}");
        assert_eq!(b, [1., 2., 3.]);
    }
    let mut z = [Complex::new(1., 0.); 3];
    let mut row = [Complex::default(); 3];
    row[0] = Complex::new(1., 0.1);
    assert!(solve_complex_in_place(&row, &mut z).is_err());
    row[0].im = 0.;
    z[1].im = f64::INFINITY;
    assert!(solve_complex_in_place(&row, &mut z).is_err());
}
