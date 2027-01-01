//! The ring-CCD recursion: every coefficient without frequency quadrature.
//!
//! For `A = D + l A'` and `B = l B'` the ring-CCD amplitudes solve
//! `B + A T + T A + T B T = 0` with `E = pref tr(B T)`. Expanding
//! `T = sum_n l^n T^[n]`:
//!
//! ```text
//! T^[1]_pq = -B'_pq / (D_p + D_q)
//! T^[n]_pq = -[A' T^[n-1] + T^[n-1] A' + sum_(k=1..n-2) T^[k] B' T^[n-1-k]]_pq / (D_p + D_q)
//! E^(n+1)  = pref tr(B' T^[n])
//! ```
//!
//! Direct rings: `A' = B' = V` and `pref = 1/2`. The cost is
//! `O(M^2 N_ph^3)` for `M` orders and `O(M N_ph^2)` storage, so it is a check
//! for a few hundred to a thousand transitions, not the production route.
//! `B' T^[k]` is stored once per order so that each new order costs one
//! product per earlier one.

use ndarray::Array2;

use crate::numeric::tensor_contractions::row_major_gemm;

/// `left right`, threaded.
fn product(left: &Array2<f64>, right: &Array2<f64>) -> Array2<f64> {
    let (m, k) = left.dim();
    let n = right.ncols();
    let mut out = Array2::<f64>::zeros((m, n));
    row_major_gemm(
        false,
        false,
        m,
        n,
        k,
        1.0,
        left.as_slice().expect("standard layout"),
        k,
        right.as_slice().expect("standard layout"),
        n,
        0.0,
        out.as_slice_mut().expect("standard layout"),
        n,
    );
    out
}

fn trace_product(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
    // tr(L R) for symmetric R: the elementwise sum of L and R^T.
    left.iter().zip(right.t().iter()).map(|(a, b)| a * b).sum()
}

/// `E^(m)`, `m = 0..=order` (entries 0 and 1 zero).
pub(super) fn ring_ccd_series(gaps: &[f64], a_prime: &Array2<f64>, b_prime: &Array2<f64>, prefactor: f64, order: usize) -> Vec<f64> {
    let n = gaps.len();
    let denominator = Array2::from_shape_fn((n, n), |(p, q)| gaps[p] + gaps[q]);
    let mut energies = vec![0.0; order + 1];
    let mut amplitudes: Vec<Array2<f64>> = vec![Array2::zeros((0, 0))];
    let mut b_times: Vec<Array2<f64>> = vec![Array2::zeros((0, 0))];
    let first = -(b_prime / &denominator);
    energies[2] = prefactor * trace_product(b_prime, &first);
    b_times.push(product(b_prime, &first));
    amplitudes.push(first);
    for level in 2..order {
        let previous = &amplitudes[level - 1];
        let mut x = product(a_prime, previous);
        x += &product(previous, a_prime);
        for k in 1..=level - 2 {
            x += &product(&amplitudes[k], &b_times[level - 1 - k]);
        }
        let next = -(x / &denominator);
        energies[level + 1] = prefactor * trace_product(b_prime, &next);
        b_times.push(product(b_prime, &next));
        amplitudes.push(next);
    }
    energies
}
