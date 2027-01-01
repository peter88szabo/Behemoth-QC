//! The closed-form ring coefficients: Coulomb cycles times one gap kernel (E1).
//!
//! ```text
//! E^(m) = (-1)^(m+1) 2^(m-2) / m  sum_(p1..pm) V_p1p2 V_p2p3 ... V_pmp1  S_m(D_p1, ..., D_pm)
//! S_m   = (2/pi) int_0^inf dw prod_l D_l / (w^2 + D_l^2) = H_(m-2) / H_(m-1)
//! ```
//!
//! with `H_k = det[e_(2j-i)]_(i,j=1..k)` the leading Hurwitz minors of
//! `P(z) = prod_j (z + D_j) = sum_r e_r z^(m-r)` (`e_r = 0` outside `0..m`).
//! The determinant form stays regular at coincident gaps, which occur in the
//! cycle sums even for a nondegenerate spectrum (repeated transition labels).
//! The gaps are scaled by their maximum before the minors are formed. The
//! explicit sum has `N_ph^m` terms, so it is a check for small molecules and low
//! orders, independent of both the frequency quadrature and the ring-CCD
//! recursion.

use ndarray::Array2;
use rayon::prelude::*;

/// Determinant of a small dense matrix by Gaussian elimination with partial
/// pivoting.
fn determinant(mut a: Vec<f64>, n: usize) -> f64 {
    let mut det = 1.0;
    for col in 0..n {
        let pivot = (col..n).max_by(|&x, &y| a[x * n + col].abs().total_cmp(&a[y * n + col].abs())).expect("rows");
        if a[pivot * n + col] == 0.0 {
            return 0.0;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            det = -det;
        }
        det *= a[col * n + col];
        for row in col + 1..n {
            let factor = a[row * n + col] / a[col * n + col];
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
        }
    }
    det
}

/// `S_m(D_1, ..., D_m)` from the Hurwitz-minor ratio.
pub(super) fn gap_kernel(gaps: &[f64]) -> f64 {
    let m = gaps.len();
    let scale = gaps.iter().copied().fold(0.0, f64::max);
    // Elementary symmetric polynomials of the scaled gaps.
    let mut e = vec![0.0; m + 1];
    e[0] = 1.0;
    for (j, d) in gaps.iter().enumerate() {
        let x = d / scale;
        for r in (1..=j + 1).rev() {
            e[r] += x * e[r - 1];
        }
    }
    let coefficient = |r: isize| if r < 0 || r > m as isize { 0.0 } else { e[r as usize] };
    let minor = |k: usize| {
        if k == 0 {
            return 1.0;
        }
        let mut a = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                a[i * k + j] = coefficient(2 * (j as isize + 1) - (i as isize + 1));
            }
        }
        determinant(a, k)
    };
    minor(m - 2) / minor(m - 1) * scale.powi(1 - m as i32)
}

/// `E^(m)` by the explicit cycle sum over the transitions of `V`.
pub(super) fn cycle_sum(v: &Array2<f64>, gaps: &[f64], m: usize) -> f64 {
    let n = gaps.len();
    let prefactor = if m % 2 == 0 { -1.0 } else { 1.0 } * 2f64.powi(m as i32 - 2) / m as f64;
    let total: f64 = (0..n)
        .into_par_iter()
        .map(|first| {
            let mut path = vec![first; m];
            let mut path_gaps = vec![0.0; m];
            let mut sum = 0.0;
            // Odometer over p2..pm.
            let mut index = vec![0usize; m - 1];
            loop {
                for (k, p) in index.iter().enumerate() {
                    path[k + 1] = *p;
                }
                let mut product = 1.0;
                for k in 0..m {
                    product *= v[(path[k], path[(k + 1) % m])];
                }
                if product != 0.0 {
                    for k in 0..m {
                        path_gaps[k] = gaps[path[k]];
                    }
                    sum += product * gap_kernel(&path_gaps);
                }
                let mut position = 0;
                loop {
                    if position == m - 1 {
                        return sum;
                    }
                    index[position] += 1;
                    if index[position] < n {
                        break;
                    }
                    index[position] = 0;
                    position += 1;
                }
            }
        })
        .sum();
    prefactor * total
}
