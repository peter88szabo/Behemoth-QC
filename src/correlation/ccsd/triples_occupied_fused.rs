//! The perturbative triples correction (T), closed shell: occupied-triple
//! loop with fused particle/hole GEMMs.
//!
//! The ordering of MRCC's default `talg=occ` (Gyevi-Nagy, Kállay, Nagy,
//! JCTC 16, 366 (2020)): every occupied triple `i >= j >= k` builds the full
//! `v^3` block of
//!
//! ```text
//! W_ijk^abc = P [ sum_f (ia|bf) t_kj^cf - sum_m (ia|jm) t_mk^bc ]
//! ```
//!
//! (`P`: the six simultaneous permutations of `(ia, jb, kc)`) from large
//! GEMMs. Each particle term is fused with the hole term that writes the same
//! layout into one GEMM over the combined inner index `f|m` (`v + o` long),
//! through the stored operands
//!
//! ```text
//! C_p[(x,y), f|m] = [ (px|yf) | t_pm^xy ]        D_p[(x,y), :] = C_p[(y,x), :]
//! A_pq[x, f|m]    = [ t_pq^xf | -(px|qm) ]
//! ```
//!
//! so a triple costs six `v x v^2 x (v+o)` GEMMs instead of the six particle
//! and six hole GEMMs of `triples_occupied.rs`: the same flops, half the
//! passes over the `v^3` output and no `K = o` GEMMs. With two equal indices
//! `W` is symmetric in a virtual pair (`i = j`: `a <-> b`, `j = k`: `b <-> c`),
//! so three GEMMs and one symmetrisation suffice; `i = j = k` contributes
//! nothing, because the `r3` contraction of a fully symmetric block vanishes.
//! `V` and the energy are those of `triples_occupied.rs` (cache tiles for the
//! energy step's six permuted reads were measured slower on benzene, 1.68 s
//! against 1.43 s on one core).

use ndarray::{Array2, Array4};
use rayon::prelude::*;
use std::time::Instant;

use super::integrals::{axes, CcsdIntegrals};
use super::tensor_ops::{flat, permuted};
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::tensor_contractions::row_major_gemm;

/// Doubles held while the correction runs: `C`, `D`, `A` and two `v^3`
/// blocks per worker.
pub(super) fn required_doubles(nocc: usize, nvir: usize, workers: usize) -> usize {
    let (o, v) = (nocc, nvir);
    2 * o * v * v * (v + o) + o * o * v * (v + o) + 2 * workers * v.pow(3)
}

fn lap(clock: &mut Instant) -> f64 {
    let now = Instant::now();
    let seconds = now.duration_since(*clock).as_secs_f64();
    *clock = now;
    seconds
}

/// `out[x, (y,z)] (+)= sum_K a[x, K] b[(y,z), K]`.
fn wide(v: usize, kk: usize, beta: f64, a: &[f64], b: &[f64], out: &mut [f64]) {
    row_major_gemm(false, true, v, v * v, kk, 1.0, a, kk, b, kk, beta, out, v * v);
}

/// `out[(x,y), z] += sum_K b[(x,y), K] a[z, K]`.
fn tall(v: usize, kk: usize, b: &[f64], a: &[f64], out: &mut [f64]) {
    row_major_gemm(false, true, v * v, v, kk, 1.0, b, kk, a, kk, 1.0, out, v);
}

/// Doubles of the output chunk a pair of GEMMs works through together. The
/// second product then finds its part of the output in cache, and so does
/// OpenBLAS's second pass when the inner index `v + o` is split (257..512):
/// on benzene/cc-pVTZ (v + o = 258) the unchunked pair made about 22 passes
/// over the 115 MB `v^3` blocks per triple.
const OUTPUT_CHUNK_DOUBLES: usize = 128 * 1024;

/// `out[x, (y,z)] (+)= a1[x,:] b1[(y,z),:] + a2[x,:] b2[(y,z),:]`, one column
/// chunk at a time.
#[allow(clippy::too_many_arguments)]
fn wide_pair(v: usize, kk: usize, beta: f64, a1: &[f64], b1: &[f64], a2: &[f64], b2: &[f64], out: &mut [f64]) {
    let v2 = v * v;
    let chunk = (OUTPUT_CHUNK_DOUBLES / v.max(1)).clamp(1, v2.max(1));
    for n0 in (0..v2).step_by(chunk) {
        let n = chunk.min(v2 - n0);
        row_major_gemm(false, true, v, n, kk, 1.0, a1, kk, &b1[n0 * kk..], kk, beta, &mut out[n0..], v2);
        row_major_gemm(false, true, v, n, kk, 1.0, a2, kk, &b2[n0 * kk..], kk, 1.0, &mut out[n0..], v2);
    }
}

/// `out[(x,y), z] += b1[(x,y),:] a1[z,:] + b2[(x,y),:] a2[z,:]`, one row chunk
/// at a time.
fn tall_pair(v: usize, kk: usize, b1: &[f64], a1: &[f64], b2: &[f64], a2: &[f64], out: &mut [f64]) {
    let v2 = v * v;
    let chunk = (OUTPUT_CHUNK_DOUBLES / v.max(1)).clamp(1, v2.max(1));
    for r0 in (0..v2).step_by(chunk) {
        let m = chunk.min(v2 - r0);
        row_major_gemm(false, true, m, v, kk, 1.0, &b1[r0 * kk..], kk, a1, kk, 1.0, &mut out[r0 * v..], v);
        row_major_gemm(false, true, m, v, kk, 1.0, &b2[r0 * kk..], kk, a2, kk, 1.0, &mut out[r0 * v..], v);
    }
}

/// `W[a,b,c] <- W[a,b,c] + W[b,a,c]`, in place.
fn symmetrise_ab(w: &mut [f64], v: usize) {
    for a in 0..v {
        for b in 0..a {
            let (low, high) = w.split_at_mut((a * v + b) * v);
            let ba = &mut low[(b * v + a) * v..(b * v + a + 1) * v];
            let ab = &mut high[..v];
            ab.iter_mut().zip(ba.iter_mut()).for_each(|(x, y)| {
                *x += *y;
                *y = *x;
            });
        }
        w[(a * v + a) * v..(a * v + a + 1) * v].iter_mut().for_each(|x| *x *= 2.0);
    }
}

/// `W[a,b,c] <- W[a,b,c] + W[a,c,b]`, in place.
fn symmetrise_bc(w: &mut [f64], v: usize) {
    for block in w.chunks_mut(v * v) {
        for b in 0..v {
            for c in 0..b {
                let sum = block[b * v + c] + block[c * v + b];
                block[b * v + c] = sum;
                block[c * v + b] = sum;
            }
            block[b * v + b] *= 2.0;
        }
    }
}

/// `E(T)` from converged closed-shell CCSD amplitudes, and the seconds spent
/// in GEMMs, `W`/`Y` assembly and the energy step, summed over workers.
pub(super) fn triples_correction(ints: &CcsdIntegrals, t1: &Array2<f64>, t2: &Array4<f64>) -> (f64, [f64; 3]) {
    let (o, v) = (ints.nocc, ints.nvir);
    let (v2, v3, kk) = (v * v, v * v * v, v + o);
    let t2s = flat(t2);
    let ovoo = flat(&ints.ovoo);

    // C_p and D_p, [o][(x,y)][f|m].
    let (mut c_ops, mut d_ops) = (vec![0.0; o * v2 * kk], vec![0.0; o * v2 * kk]);
    {
        // (ia|bf) as [i,a,b,f]
        let ovvv = permuted(&ints.vovv, axes("kcab", "ckab"));
        let ovvv = flat(&ovvv);
        c_ops.par_chunks_mut(kk).zip(d_ops.par_chunks_mut(kk)).enumerate().for_each(|(row, (c_row, d_row))| {
            let (p, x, y) = (row / v2, (row % v2) / v, row % v);
            c_row[..v].copy_from_slice(&ovvv[((p * v + x) * v + y) * v..((p * v + x) * v + y + 1) * v]);
            d_row[..v].copy_from_slice(&ovvv[((p * v + y) * v + x) * v..((p * v + y) * v + x + 1) * v]);
            for m in 0..o {
                c_row[v + m] = t2s[((p * o + m) * v + x) * v + y];
                d_row[v + m] = t2s[((p * o + m) * v + y) * v + x];
            }
        });
    }
    // A_pq, [o][o][x][f|m].
    let mut a_ops = vec![0.0; o * o * v * kk];
    a_ops.par_chunks_mut(kk).enumerate().for_each(|(row, a_row)| {
        let (p, q, x) = (row / (o * v), (row / v) % o, row % v);
        a_row[..v].copy_from_slice(&t2s[((p * o + q) * v + x) * v..((p * o + q) * v + x + 1) * v]);
        let integrals = &ovoo[((p * v + x) * o + q) * o..((p * v + x) * o + q + 1) * o];
        a_row[v..].iter_mut().zip(integrals).for_each(|(target, value)| *target = -value);
    });
    let c_op = |p: usize| &c_ops[p * v2 * kk..(p + 1) * v2 * kk];
    let d_op = |p: usize| &d_ops[p * v2 * kk..(p + 1) * v2 * kk];
    let a_op = |p: usize, q: usize| &a_ops[(p * o + q) * v * kk..(p * o + q + 1) * v * kk];

    let exchange = flat(&ints.exchange);
    let t1s = t1.as_slice().expect("standard layout");
    let fov = ints.fov.as_slice().expect("standard layout");
    let (e_o, e_v) = (&ints.e_occ, &ints.e_vir);
    let k_pair = |p: usize, q: usize| &exchange[(p * o + q) * v2..(p * o + q + 1) * v2];
    let t2_pair = |p: usize, q: usize| &t2s[(p * o + q) * v2..(p * o + q + 1) * v2];

    // i = j = k contributes nothing.
    let triples: Vec<(usize, usize, usize)> = (0..o)
        .flat_map(|i| (0..=i).flat_map(move |j| (0..=j).map(move |k| (i, j, k))))
        .filter(|&(i, _, k)| i != k)
        .collect();

    let _single = SingleThreadedBlas::acquire();
    let contributions: Vec<(f64, [f64; 3])> = triples
        .par_iter()
        .map_init(
            || (vec![0.0; v3], vec![0.0; v3]),
            |(w, s), &(i, j, k)| {
                let mut prof = [0.0; 3];
                let mut clock = Instant::now();
                if i == j {
                    // W = U + U^{bac}
                    wide_pair(v, kk, 0.0, a_op(i, k), c_op(i), a_op(i, i), d_op(k), w);
                    tall(v, kk, c_op(i), a_op(k, i), w);
                    prof[0] += lap(&mut clock);
                    symmetrise_ab(w, v);
                } else if j == k {
                    // W = U + U^{acb}
                    wide(v, kk, 0.0, a_op(i, j), c_op(j), w);
                    tall_pair(v, kk, c_op(i), a_op(j, j), d_op(j), a_op(j, i), w);
                    prof[0] += lap(&mut clock);
                    symmetrise_bc(w, v);
                } else {
                    wide_pair(v, kk, 0.0, a_op(i, k), c_op(j), a_op(i, j), d_op(k), w);
                    tall_pair(v, kk, c_op(i), a_op(k, j), d_op(j), a_op(k, i), w);
                    // The last two land as S[b,a,c].
                    wide_pair(v, kk, 0.0, a_op(j, k), c_op(i), a_op(j, i), d_op(k), s);
                    prof[0] += lap(&mut clock);
                    for a in 0..v {
                        for b in 0..v {
                            let target = &mut w[(a * v + b) * v..(a * v + b + 1) * v];
                            let source = &s[(b * v + a) * v..(b * v + a + 1) * v];
                            target.iter_mut().zip(source).for_each(|(x, y)| *x += y);
                        }
                    }
                }
                // Y = W + V/2 in S's storage, contiguous in c:
                // V/2 = K_ij[a,b] t1_k[c] + t_ij[a,b] f_k[c] + K_ik[a,c] t1_j[b]
                //     + t_ik[a,c] f_j[b] + K_jk[b,c] t1_i[a] + t_jk[b,c] f_i[a].
                let (k_ij, k_ik, k_jk) = (k_pair(i, j), k_pair(i, k), k_pair(j, k));
                let (t_ij, t_ik, t_jk) = (t2_pair(i, j), t2_pair(i, k), t2_pair(j, k));
                let (t1_i, t1_j, t1_k) = (&t1s[i * v..(i + 1) * v], &t1s[j * v..(j + 1) * v], &t1s[k * v..(k + 1) * v]);
                let (f_i, f_j, f_k) = (&fov[i * v..(i + 1) * v], &fov[j * v..(j + 1) * v], &fov[k * v..(k + 1) * v]);
                let y = &mut s[..];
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
                let at = |x: usize, p: usize, q: usize| (x * v + p) * v + q;
                let mut energy = 0.0;
                for a in 0..v {
                    for b in 0..=a {
                        let e_ab = e_ijk - e_v[a] - e_v[b];
                        // Three equal spatial indices would require three
                        // electrons in one orbital. Omit a = b = c before
                        // division, just as for i = j = k above.
                        for c in 0..(b + 1).min(a) {
                            // Orderings abc, bca, cab (even); acb, bac, cba (odd).
                            let index = [at(a, b, c), at(b, c, a), at(c, a, b), at(a, c, b), at(b, a, c), at(c, b, a)];
                            let ws = index.map(|n| w[n]);
                            let ys = index.map(|n| y[n]);
                            let diagonal: f64 = ws.iter().zip(&ys).map(|(x, y)| x * y).sum();
                            let (even_w, odd_w) = (ws[0] + ws[1] + ws[2], ws[3] + ws[4] + ws[5]);
                            let (even_y, odd_y) = (ys[0] + ys[1] + ys[2], ys[3] + ys[4] + ys[5]);
                            let contraction =
                                3.0 * diagonal + even_w * (even_y - 2.0 * odd_y) + odd_w * (odd_y - 2.0 * even_y);
                            let repeats = if a == b || b == c { 2.0 } else { 1.0 };
                            energy += contraction / (repeats * (e_ab - e_v[c]));
                        }
                    }
                }
                prof[2] += lap(&mut clock);
                let orderings = if i == j || j == k { 3.0 } else { 6.0 };
                (orderings * energy / 3.0, prof)
            },
        )
        .collect();
    contributions.iter().fold((0.0, [0.0; 3]), |(sum, total), (energy, prof)| {
        (sum + energy, [total[0] + prof[0], total[1] + prof[1], total[2] + prof[2]])
    })
}
