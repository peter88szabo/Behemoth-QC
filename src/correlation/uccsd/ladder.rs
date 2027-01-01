//! The particle-particle ladder of the dressed Hamiltonian, built from the
//! dressed factors block by block.
//!
//! `L_ij^ab = sum_ef t_ij^ef (ae|bf)~` for every spin block: for a same-spin
//! block the antisymmetry of `t` makes this `1/2 sum_ef t_ij^ef <ab||ef>~`,
//! for the alpha-beta block it is the ladder itself. As in MRCC's DF-direct
//! CCSD the four-external integrals are never stored: for a block of `a`, one
//! GEMM over the factor index gives `(ae|bf)~` as `[(a,e),(f,b)]`, whose
//! rows of one `a` are the `[(e,f), b]` operand of the GEMM with `t`.

use ndarray::{Array2, Array4};
use rayon::prelude::*;

use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::tensor_contractions::row_major_gemm;

/// Virtual rows `a` per block: the `(ae|bf)` block of `rows * v1 * v2^2`
/// doubles stays below a sixteenth of `max_memory_mb` and 256 MB.
pub(super) fn block_rows(v1: usize, v2: usize, max_memory_mb: usize) -> usize {
    let budget = (max_memory_mb * 1_000_000 / 16).min(256_000_000) / 8;
    (budget / (v1 * v2 * v2).max(1)).clamp(1, v1.max(1))
}

/// `L[i,j,a,b] = sum_ef t[i,j,e,f] sum_Q left[Q,(a,e)] right_swapped[Q,(f,b)]`
/// with `t` of shape `[o1, o2, v1, v2]`, `left` the dressed factors of the
/// spin of `a, e` as `[Q, (a,e)]` and `right_swapped` those of `b, f` as
/// `[Q, (f,b)]`.
pub(super) fn ladder(t: &Array4<f64>, left: &Array2<f64>, right_swapped: &Array2<f64>, block: usize) -> Array4<f64> {
    let (o1, o2, v1, v2) = t.dim();
    let rank = left.nrows();
    let (pairs, cols) = (o1 * o2, v1 * v2);
    let mut out = Array4::<f64>::zeros((o1, o2, v1, v2));
    if pairs == 0 || cols == 0 {
        return out;
    }
    let t = t.as_slice().expect("standard layout");
    let (left, right) = (left.as_slice().expect("standard layout"), right_swapped.as_slice().expect("standard layout"));
    let output = out.as_slice_mut().expect("standard layout");
    let block = block.max(1);
    let mut m = Vec::new();
    for a0 in (0..v1).step_by(block) {
        let na = block.min(v1 - a0);
        // m[(a,e),(f,b)] for a in the block.
        m.clear();
        m.resize(na * v1 * v2 * v2, 0.0);
        row_major_gemm(true, false, na * v1, v2 * v2, rank, 1.0, &left[a0 * v1..], v1 * v1, right, v2 * v2, 0.0, &mut m, v2 * v2);
        for a in a0..a0 + na {
            let operand = &m[(a - a0) * v1 * v2 * v2..(a - a0 + 1) * v1 * v2 * v2]; // [(e,f), b]
            row_major_gemm(false, false, pairs, v2, cols, 1.0, t, cols, operand, v2, 0.0, &mut output[a * v2..], cols);
        }
    }
    out
}

/// Flops of the two ladder routes for a `[o1, o2, v1, v2]` block of rank
/// `rank`: `(block route, pair route)`.
pub(super) fn ladder_flops(o1: usize, o2: usize, v1: usize, v2: usize, rank: usize, same_spin: bool) -> (f64, f64) {
    let (o1, o2, v1, v2, rank) = (o1 as f64, o2 as f64, v1 as f64, v2 as f64, rank as f64);
    let block = 2.0 * rank * v1 * v1 * v2 * v2 + 2.0 * o1 * o2 * v1 * v1 * v2 * v2;
    let pairs = if same_spin { o1 * (o1 - 1.0) / 2.0 } else { o1 * o2 };
    (block, 2.0 * pairs * rank * v1 * v2 * (v1 + v2))
}

/// The ladder of [`ladder`], one occupied pair at a time:
///
/// ```text
/// Z_Q[b, e] = sum_f R_Q[b, f] t_ij[e, f],   L_ij[a, b] += sum_e A_Q[a, e] Z_Q[b, e],
/// ```
///
/// with `A_Q = left[Q]` as `[a, e]` and `R_Q = right[Q]` as `[b, f]` (the
/// unswapped factors of the spin of `b, f`). It costs `2 rank v1 v2 (v1 + v2)`
/// per pair instead of rebuilding `(ae|bf)~` (`2 rank v1^2 v2^2` per block),
/// which wins whenever the pairs are fewer than about `v / 2`: radicals in
/// augmented quadruple-zeta bases. For a same-spin block `t_ji = -t_ij` gives
/// `L_ji = -L_ij`, so only `i < j` is computed. Pairs run in parallel, each
/// with single-threaded BLAS and its own `Z` buffer of at most 4 M doubles.
pub(super) fn ladder_by_pairs(t: &Array4<f64>, left: &Array2<f64>, right: &Array2<f64>, same_spin: bool) -> Array4<f64> {
    let (o1, o2, v1, v2) = t.dim();
    let rank = left.nrows();
    let mut out = Array4::<f64>::zeros((o1, o2, v1, v2));
    if o1 == 0 || o2 == 0 || v1 == 0 || v2 == 0 || rank == 0 {
        return out;
    }
    debug_assert_eq!(left.ncols(), v1 * v1);
    debug_assert_eq!(right.ncols(), v2 * v2);
    let cols = v1 * v2;
    let chunk = (4_000_000 / cols).clamp(1, rank);
    let t = t.as_slice().expect("standard layout");
    let (left, right) = (left.as_slice().expect("standard layout"), right.as_slice().expect("standard layout"));
    {
        let _single = SingleThreadedBlas::acquire();
        out.as_slice_mut()
            .expect("standard layout")
            .par_chunks_mut(cols)
            .enumerate()
            .filter(|(pair, _)| !same_spin || pair / o2 < pair % o2)
            .for_each_init(
                || vec![0.0; chunk * v2 * v1],
                |z, (pair, target)| {
                    let amplitudes = &t[pair * cols..(pair + 1) * cols]; // [e, f]
                    for q0 in (0..rank).step_by(chunk) {
                        let nq = chunk.min(rank - q0);
                        // Z[(q, b), e] = sum_f R[(q, b), f] t[e, f]
                        row_major_gemm(false, true, nq * v2, v1, v2, 1.0, &right[q0 * v2 * v2..], v2, amplitudes, v2, 0.0, z, v1);
                        for q in 0..nq {
                            // L[a, b] += sum_e A_q[a, e] Z_q[b, e]
                            let a_q = &left[(q0 + q) * v1 * v1..(q0 + q + 1) * v1 * v1];
                            let z_q = &z[q * v2 * v1..(q + 1) * v2 * v1];
                            row_major_gemm(false, true, v1, v2, v1, 1.0, a_q, v1, z_q, v1, 1.0, target, v2);
                        }
                    }
                },
            );
    }
    if same_spin {
        for i in 0..o1 {
            for j in 0..i {
                let upper = out.slice(ndarray::s![j, i, .., ..]).to_owned();
                out.slice_mut(ndarray::s![i, j, .., ..]).assign(&(-upper));
            }
        }
    }
    out
}

#[cfg(test)]
mod pair_tests {
    use super::*;

    fn pseudo_random(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    /// Both routes against the explicit sum, for a mixed and an antisymmetric
    /// same-spin block, with non-symmetric (dressed-like) factors.
    #[test]
    fn pair_route_matches_the_block_route() {
        let mut seed = 7;
        let (rank, o1, o2, v1, v2) = (9, 3, 4, 5, 6);
        let left = Array2::from_shape_fn((rank, v1 * v1), |_| pseudo_random(&mut seed));
        let right = Array2::from_shape_fn((rank, v2 * v2), |_| pseudo_random(&mut seed));
        let right_swapped = Array2::from_shape_fn((rank, v2 * v2), |(q, fb)| right[[q, (fb % v2) * v2 + fb / v2]]);
        let t = Array4::from_shape_fn((o1, o2, v1, v2), |_| pseudo_random(&mut seed));
        let explicit = Array4::from_shape_fn((o1, o2, v1, v2), |(i, j, a, b)| {
            let mut sum = 0.0;
            for e in 0..v1 {
                for f in 0..v2 {
                    let integral: f64 = (0..rank).map(|q| left[[q, a * v1 + e]] * right[[q, b * v2 + f]]).sum();
                    sum += t[[i, j, e, f]] * integral;
                }
            }
            sum
        });
        let block = ladder(&t, &left, &right_swapped, 2);
        let pairs = ladder_by_pairs(&t, &left, &right, false);
        let worst = |a: &Array4<f64>| a.iter().zip(explicit.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(worst(&block) < 1.0e-12 && worst(&pairs) < 1.0e-12, "block {:e}, pairs {:e}", worst(&block), worst(&pairs));

        // Same spin: t antisymmetric in (i, j) and (e, f).
        let (o, v) = (4, 5);
        let left = Array2::from_shape_fn((rank, v * v), |_| pseudo_random(&mut seed));
        let left_swapped = Array2::from_shape_fn((rank, v * v), |(q, fb)| left[[q, (fb % v) * v + fb / v]]);
        let raw = Array4::from_shape_fn((o, o, v, v), |_| pseudo_random(&mut seed));
        let t = Array4::from_shape_fn((o, o, v, v), |(i, j, a, b)| raw[[i, j, a, b]] - raw[[j, i, a, b]] - raw[[i, j, b, a]] + raw[[j, i, b, a]]);
        let block = ladder(&t, &left, &left_swapped, 3);
        let pairs = ladder_by_pairs(&t, &left, &left, true);
        let difference = block.iter().zip(pairs.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(difference < 1.0e-12, "same-spin pair route differs by {difference:e}");
    }
}
