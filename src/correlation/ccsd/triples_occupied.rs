//! The perturbative triples correction (T), closed shell: occupied-triple loop.
//!
//! Test-only cross-check of `triples_virtual.rs`: equally fast on propenal/cc-pVDZ
//! but its `v^3` block per worker does not scale to large virtual spaces.
//!
//! Equations from PySCF's reference implementation (`cc/ccsd_t_slow.py`,
//! the closed-shell spin adaptation `r3`), reorganised around occupied
//! triples `i >= j >= k` as in MRCC's default `talg=occ`: each triple gives a
//! `v^3` block of the symmetrised
//!
//! ```text
//! W_ijk^abc = P [ sum_f (ia|bf) t_kj^cf - sum_m (ia|jm) t_mk^bc ]
//! V_ijk^abc = P [ (ia|jb) t_k^c + t_ij^ab f_kc ]
//! E(T) = 1/3 sum_ijk sum_abc W r3(W + V/2) / D,   D = e_i+e_j+e_k-e_a-e_b-e_c
//! ```
//!
//! where `P` sums the six simultaneous permutations of `(ia, jb, kc)`. Twelve
//! GEMMs per triple (`v^2 x v x v` particle, `v x v^2 x o` hole) produce `W`;
//! seven write straight into `W[a,b,c]`, five into a `[b,a,c]` buffer added
//! back line by line, so no strided `v^3` permutation is ever made. The
//! `r3` contraction is evaluated per unordered virtual triple from the six
//! permuted values: with `Y = W + V/2`, `E`/`O` the sums over even/odd
//! orderings of `(a,b,c)`,
//! `sum_s W_s r3(Y)_s = 3 sum_s W_s Y_s + E_W (E_Y - 2 O_Y) + O_W (O_Y - 2 E_Y)`.
//! Triples run in parallel, one single-threaded BLAS per worker.

use ndarray::{Array2, Array4};
use rayon::prelude::*;
use std::time::Instant;

use super::integrals::{axes, CcsdIntegrals};
use super::tensor_ops::{flat, permuted};
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::tensor_contractions::row_major_gemm;

/// `C = alpha op(A) op(B) + C` on sub-slices with explicit leading dimensions.
#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_acc(
    ta: bool,
    tb: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    row_major_gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, 1.0, c, ldc);
}

/// `E(T)` from converged closed-shell CCSD amplitudes.
pub(super) fn triples_correction(ints: &CcsdIntegrals, t1: &Array2<f64>, t2: &Array4<f64>) -> f64 {
    triples_correction_timed(ints, t1, t2).0
}

fn lap(clock: &mut Instant) -> f64 {
    let now = Instant::now();
    let seconds = now.duration_since(*clock).as_secs_f64();
    *clock = now;
    seconds
}

/// `E(T)` and the seconds spent in GEMMs, `W`/`Y` assembly and the energy
/// step, summed over workers.
pub(super) fn triples_correction_timed(ints: &CcsdIntegrals, t1: &Array2<f64>, t2: &Array4<f64>) -> (f64, [f64; 3]) {
    let (o, v) = (ints.nocc, ints.nvir);
    let (v2, v3) = (v * v, v * v * v);
    // (ia|bf) as [i,a,b,f], and (kc|af) as [k,a,c,f].
    let ovvv = permuted(&ints.vovv, axes("kcab", "ckab"));
    let swapped = permuted(&ovvv, axes("kacf", "kcaf"));
    let ovvv = flat(&ovvv);
    let swapped = flat(&swapped);
    let ovoo = flat(&ints.ovoo);
    let t2s = flat(t2);
    let exchange = flat(&ints.exchange);
    let t1s = t1.as_slice().expect("standard layout");
    let fov = ints.fov.as_slice().expect("standard layout");
    let (e_o, e_v) = (&ints.e_occ, &ints.e_vir);

    // Slabs: t2[p,q] and K[p,q] are v x v; ovvv[p], swapped[p] are v^2 x v.
    let t2_pair = |p: usize, q: usize| &t2s[(p * o + q) * v2..(p * o + q + 1) * v2];
    let k_pair = |p: usize, q: usize| &exchange[(p * o + q) * v2..(p * o + q + 1) * v2];
    let ovvv_slab = |p: usize| &ovvv[p * v3..(p + 1) * v3];
    let swapped_slab = |p: usize| &swapped[p * v3..(p + 1) * v3];
    // ovoo[p,a,q,m] for fixed (p,q): [a, m] with row stride o^2.
    let ovoo_pair = |p: usize, q: usize| &ovoo[(p * v * o + q) * o..];
    // t2[m,r,x,y] for fixed r: [m, (x,y)] with row stride o v^2.
    let t2_column = |r: usize| &t2s[r * v2..];
    // t2[r,m,x,y] for fixed r: [m, (x,y)] with row stride v^2.
    let t2_row = |r: usize| &t2s[r * o * v2..(r + 1) * o * v2];

    let triples: Vec<(usize, usize, usize)> =
        (0..o).flat_map(|i| (0..=i).flat_map(move |j| (0..=j).map(move |k| (i, j, k)))).collect();

    let _single = SingleThreadedBlas::acquire();
    let contributions: Vec<(f64, [f64; 3])> = triples
        .par_iter()
        .map_init(
            || (vec![0.0; v3], vec![0.0; v3]),
            |(w, s), &(i, j, k)| {
                let mut prof = [0.0; 3];
                let mut clock = Instant::now();
                w.fill(0.0);
                s.fill(0.0);
                let (osq, ov2) = (o * o, o * v2);
                // Particle terms straight into W[a,b,c].
                gemm_acc(false, true, v2, v, v, 1.0, ovvv_slab(i), v, t2_pair(k, j), v, w, v);
                gemm_acc(false, true, v, v2, v, 1.0, t2_pair(i, k), v, ovvv_slab(j), v, w, v2);
                gemm_acc(false, true, v, v2, v, 1.0, t2_pair(i, j), v, swapped_slab(k), v, w, v2);
                // Hole terms straight into W[a,b,c].
                gemm_acc(false, false, v, v2, o, -1.0, ovoo_pair(i, j), osq, t2_column(k), ov2, w, v2);
                gemm_acc(false, false, v, v2, o, -1.0, ovoo_pair(i, k), osq, t2_row(j), v2, w, v2);
                gemm_acc(true, true, v2, v, o, -1.0, t2_column(j), ov2, ovoo_pair(k, i), osq, w, v);
                gemm_acc(true, true, v2, v, o, -1.0, t2_row(i), v2, ovoo_pair(k, j), osq, w, v);
                // The rest lands as S[b,a,c].
                gemm_acc(false, true, v, v2, v, 1.0, t2_pair(j, k), v, ovvv_slab(i), v, s, v2);
                gemm_acc(false, true, v2, v, v, 1.0, ovvv_slab(j), v, t2_pair(k, i), v, s, v);
                gemm_acc(false, true, v, v2, v, 1.0, t2_pair(j, i), v, swapped_slab(k), v, s, v2);
                gemm_acc(false, false, v, v2, o, -1.0, ovoo_pair(j, i), osq, t2_column(k), ov2, s, v2);
                gemm_acc(false, false, v, v2, o, -1.0, ovoo_pair(j, k), osq, t2_row(i), v2, s, v2);
                prof[0] += lap(&mut clock);
                for a in 0..v {
                    for b in 0..v {
                        let target = &mut w[(a * v + b) * v..(a * v + b + 1) * v];
                        let source = &s[(b * v + a) * v..(b * v + a + 1) * v];
                        target.iter_mut().zip(source).for_each(|(x, y)| *x += y);
                    }
                }
                // Y = W + V/2 in S's storage (S is spent), contiguous in c:
                // V/2 = K_ij[a,b] t1_k[c] + t_ij[a,b] f_k[c] + K_ik[a,c] t1_j[b]
                //     + t_ik[a,c] f_j[b] + K_jk[b,c] t1_i[a] + t_jk[b,c] f_i[a].
                let (k_ij, k_ik, k_jk) = (k_pair(i, j), k_pair(i, k), k_pair(j, k));
                let (t_ij, t_ik, t_jk) = (t2_pair(i, j), t2_pair(i, k), t2_pair(j, k));
                let (t1_i, t1_j, t1_k) = (&t1s[i * v..(i + 1) * v], &t1s[j * v..(j + 1) * v], &t1s[k * v..(k + 1) * v]);
                let (f_i, f_j, f_k) = (&fov[i * v..(i + 1) * v], &fov[j * v..(j + 1) * v], &fov[k * v..(k + 1) * v]);
                let y = s;
                for a in 0..v {
                    for b in 0..v {
                        let ab = a * v + b;
                        let (kab, tab) = (k_ij[ab], t_ij[ab]);
                        let (t1jb, fjb, t1ia, fia) = (t1_j[b], f_j[b], t1_i[a], f_i[a]);
                        let line = &mut y[ab * v..(ab + 1) * v];
                        let w_line = &w[ab * v..(ab + 1) * v];
                        let (kac, tac) = (&k_ik[a * v..(a + 1) * v], &t_ik[a * v..(a + 1) * v]);
                        let (kbc, tbc) = (&k_jk[b * v..(b + 1) * v], &t_jk[b * v..(b + 1) * v]);
                        for c in 0..v {
                            line[c] = w_line[c] + kab * t1_k[c] + tab * f_k[c] + kac[c] * t1jb + tac[c] * fjb
                                + kbc[c] * t1ia + tbc[c] * fia;
                        }
                    }
                }
                prof[1] += lap(&mut clock);
                let e_ijk = e_o[i] + e_o[j] + e_o[k];
                let mut energy = 0.0;
                for a in 0..v {
                    for b in 0..=a {
                        for c in 0..=b {
                            // Orderings abc, bca, cab (even); acb, bac, cba (odd).
                            let at = |x: usize, y: usize, z: usize| w[(x * v + y) * v + z];
                            let ws = [at(a, b, c), at(b, c, a), at(c, a, b), at(a, c, b), at(b, a, c), at(c, b, a)];
                            let yt = |x: usize, p: usize, q: usize| y[(x * v + p) * v + q];
                            let ys = [yt(a, b, c), yt(b, c, a), yt(c, a, b), yt(a, c, b), yt(b, a, c), yt(c, b, a)];
                            let diagonal: f64 = ws.iter().zip(&ys).map(|(x, y)| x * y).sum();
                            let (even_w, odd_w) = (ws[0] + ws[1] + ws[2], ws[3] + ws[4] + ws[5]);
                            let (even_y, odd_y) = (ys[0] + ys[1] + ys[2], ys[3] + ys[4] + ys[5]);
                            let contraction = 3.0 * diagonal
                                + even_w * (even_y - 2.0 * odd_y)
                                + odd_w * (odd_y - 2.0 * even_y);
                            let repeats = if a == c {
                                6.0
                            } else if a == b || b == c {
                                2.0
                            } else {
                                1.0
                            };
                            energy += contraction / (repeats * (e_ijk - e_v[a] - e_v[b] - e_v[c]));
                        }
                    }
                }
                let orderings = if i == k {
                    1.0
                } else if i == j || j == k {
                    3.0
                } else {
                    6.0
                };
                prof[2] += lap(&mut clock);
                (orderings * energy / 3.0, prof)
            },
        )
        .collect();
    contributions.iter().fold((0.0, [0.0; 3]), |(sum, total), (energy, prof)| {
        (sum + energy, [total[0] + prof[0], total[1] + prof[1], total[2] + prof[2]])
    })
}
