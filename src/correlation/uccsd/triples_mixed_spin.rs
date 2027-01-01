//! (T), the mixed-spin triples: a same-spin pair `i > j`, `a > b` of spin
//! `s` and one orbital `K`, `C` of the other spin `u`.
//!
//! The spin-orbital `P(i/jK) P(a/bC)` reduces, for this spin case, to
//!
//! ```text
//! W = P(ij) P(ab) A + P(ij) B + P(ab) G
//! A(i,j)[a,b,C] = -sum_E tm[j,K,a,E] (ib|EC) + sum_M tm[i,M,b,C] (MK|aj)
//! B(i,j)[a,b,C] =  sum_e tm[j,K,e,C] <ei||ba> - sum_m t_im^ab (mj|CK)
//! G[a,b,C]      =  sum_e t_ij^ae (eb|KC) + sum_m tm[m,K,b,C] <ma||ij>
//! V = P(ij) P(ab) [t_i^a (jb|KC) + f_ia tm[j,K,b,C]] + t_K^C <ij||ab> + f_KC t_ij^ab
//! ```
//!
//! computed as `U = L_jK P_i - L_iK P_j + A_ij O_K` (three GEMMs into the full
//! `[a, (b,C)]` block) and `Bp = -S_i R_jK + S_j R_iK` (two GEMMs into the
//! packed `[(a>b), C]` block, `B` being antisymmetric in `a, b`), then
//! `W[(a>b), C] = U[a,b,C] - U[b,a,C] + Bp[(ab), C]`. The triples come in
//! batches whose `S_i`, `P_i` and `O_K` are held (`triples.rs`). With
//! `chunk > 0` the GEMMs that accumulate into one output run block by block
//! of about `chunk` doubles, so that the block stays in cache between them.

use std::time::Instant;

use ndarray::{Array2, Array4};
use rayon::prelude::*;

use super::triples_operands::{holding, pair, MixedPairs, OccupiedBatch, OddBatch, SameSpinPairs};
use super::triples_same_spin::SpinData;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::tensor_contractions::row_major_gemm;

/// The mixed-spin `E(T)` of `triples` (`i > j` of pair spin `s`, `K` of
/// odd spin `u`; `S_i`, `P_i` held in `batches`, `O_K` in `odd`), and the
/// seconds in GEMMs and in the energy step.
#[allow(clippy::too_many_arguments)]
pub(super) fn mixed_spin_triples(
    same: &SameSpinPairs,
    mixed: &MixedPairs,
    batches: &[&OccupiedBatch],
    odd: &OddBatch,
    triples: &[(usize, usize, usize)],
    pair_spin: &SpinData,
    odd_spin: &SpinData,
    tm: &Array4<f64>,
    coulomb: &Array2<f64>,
    chunk: usize,
) -> (f64, [f64; 2]) {
    let (ou, v, vu) = (odd_spin.o, pair_spin.v, odd_spin.v);
    let (kk_s, kk_u) = (mixed.kk[0], mixed.kk[1]);
    let np = v * (v.max(1) - 1) / 2;
    if triples.is_empty() || v < 2 || vu == 0 {
        return (0.0, [0.0; 2]);
    }
    let s_op = |p: usize| holding(batches, p).s_op(p);
    let p_op = |p: usize| holding(batches, p).p_op(p);
    let (t1s, fs) = (pair_spin.t1.as_slice().expect("standard layout"), pair_spin.fov.as_slice().expect("standard layout"));
    let (t1u, fu) = (odd_spin.t1.as_slice().expect("standard layout"), odd_spin.fov.as_slice().expect("standard layout"));
    let tm = tm.as_slice().expect("standard layout");
    let (off_s, off_u) = (pair_spin.off, odd_spin.off);
    let block = v * vu;
    let (columns, rows) = if chunk == 0 { (block, np) } else { ((chunk / v).clamp(1, block), (chunk / vu).clamp(1, np)) };

    let _single = SingleThreadedBlas::acquire();
    let parts: Vec<(f64, [f64; 2])> = triples
        .par_iter()
        .map_init(
            || (vec![0.0; v * block], vec![0.0; np * vu], vec![0.0; v * v + 2 * block]),
            |(u, bp, small), &(i, j, k)| {
                let clock = Instant::now();
                let (p_i, p_j, o_k) = (p_op(i), p_op(j), odd.o_op(k));
                for n0 in (0..block).step_by(columns) {
                    let n = columns.min(block - n0);
                    let out = &mut u[n0..];
                    row_major_gemm(false, true, v, n, kk_u, 1.0, mixed.left_op(j, k), kk_u, &p_i[n0 * kk_u..], kk_u, 0.0, out, block);
                    row_major_gemm(false, true, v, n, kk_u, -1.0, mixed.left_op(i, k), kk_u, &p_j[n0 * kk_u..], kk_u, 1.0, out, block);
                    row_major_gemm(false, true, v, n, kk_s, 1.0, same.a_op(i, j), kk_s, &o_k[n0 * kk_s..], kk_s, 1.0, out, block);
                }
                let (s_i, s_j) = (s_op(i), s_op(j));
                for r0 in (0..np).step_by(rows) {
                    let m = rows.min(np - r0);
                    let out = &mut bp[r0 * vu..];
                    row_major_gemm(false, true, m, vu, kk_s, -1.0, &s_i[r0 * kk_s..], kk_s, mixed.right_op(j, k), kk_s, 0.0, out, vu);
                    row_major_gemm(false, true, m, vu, kk_s, 1.0, &s_j[r0 * kk_s..], kk_s, mixed.right_op(i, k), kk_s, 1.0, out, vu);
                }
                let gemm = clock.elapsed().as_secs_f64();

                let clock = Instant::now();
                // <ij||ab>, and (xb|KC) for x = i, j.
                let (k_ij, rest) = small.split_at_mut(v * v);
                let (x_i, x_j) = rest.split_at_mut(block);
                pair_spin.antisymmetrised(coulomb, i, j, k_ij);
                for b in 0..v {
                    for c in 0..vu {
                        x_i[b * vu + c] = coulomb[[off_s + i * v + b, off_u + k * vu + c]];
                        x_j[b * vu + c] = coulomb[[off_s + j * v + b, off_u + k * vu + c]];
                    }
                }
                let (k_ij, x_i, x_j) = (&*k_ij, &*x_i, &*x_j);
                let t_ij = pair_spin.t2_pair(i, j);
                let (tm_i, tm_j) = (&tm[(i * ou + k) * block..(i * ou + k + 1) * block], &tm[(j * ou + k) * block..(j * ou + k + 1) * block]);
                let (t1_k, f_k) = (&t1u[k * vu..(k + 1) * vu], &fu[k * vu..(k + 1) * vu]);
                let e_ijk = pair_spin.e_occ[i] + pair_spin.e_occ[j] + odd_spin.e_occ[k];
                let mut energy = 0.0;
                for a in 1..v {
                    let (t1ia, t1ja, fia, fja) = (t1s[i * v + a], t1s[j * v + a], fs[i * v + a], fs[j * v + a]);
                    let (xia, xja, tia, tja) = (&x_i[a * vu..(a + 1) * vu], &x_j[a * vu..(a + 1) * vu], &tm_i[a * vu..(a + 1) * vu], &tm_j[a * vu..(a + 1) * vu]);
                    for b in 0..a {
                        let (t1ib, t1jb, fib, fjb) = (t1s[i * v + b], t1s[j * v + b], fs[i * v + b], fs[j * v + b]);
                        let (xib, xjb, tib, tjb) = (&x_i[b * vu..(b + 1) * vu], &x_j[b * vu..(b + 1) * vu], &tm_i[b * vu..(b + 1) * vu], &tm_j[b * vu..(b + 1) * vu]);
                        let (u_ab, u_ba) = (&u[a * block + b * vu..a * block + (b + 1) * vu], &u[b * block + a * vu..b * block + (a + 1) * vu]);
                        let bp_ab = &bp[pair(a, b) * vu..(pair(a, b) + 1) * vu];
                        let (kab, tab) = (k_ij[a * v + b], t_ij[a * v + b]);
                        let e_ab = e_ijk - pair_spin.e_vir[a] - pair_spin.e_vir[b];
                        for c in 0..vu {
                            let w = u_ab[c] - u_ba[c] + bp_ab[c];
                            let disconnected = t1ia * xjb[c] + fia * tjb[c] - t1ja * xib[c] - fja * tib[c] - t1ib * xja[c] - fib * tja[c]
                                + t1jb * xia[c]
                                + fjb * tia[c]
                                + t1_k[c] * kab
                                + f_k[c] * tab;
                            energy += w * (w + disconnected) / (e_ab - odd_spin.e_vir[c]);
                        }
                    }
                }
                (energy, [gemm, clock.elapsed().as_secs_f64()])
            },
        )
        .collect();
    parts.iter().fold((0.0, [0.0; 2]), |(sum, t), (e, p)| (sum + e, [t[0] + p[0], t[1] + p[1]]))
}
