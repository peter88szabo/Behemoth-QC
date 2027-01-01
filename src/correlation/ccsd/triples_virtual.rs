//! The perturbative triples correction (T), closed shell: virtual-triple loop
//! with every GEMM over the combined inner index `f | m`.
//!
//! The two odd GEMMs of the first version (git history) are merged: the
//! particle terms `1p + 3p` (a `2o x cb o^2 x v` product, only `2o` rows) and
//! the hole terms `5h + 6h` (inner index `o`) write the same `W` patterns,
//! `1p` with `6h` and `3p` with `5h`, and the stored `lead[c]` already holds
//! `[t_kx^cf | -(kc|xm)]` for every `c` of the block. One `cb o^2 x 2o x (v+o)`
//! GEMM against a small per-`(a,b)` operand replaces both, and one assembly
//! loop replaces two: on benzene/cc-pVDZ W assembly fell by 35-40 % and the
//! correction by 7-10 % at 1 and 8 cores. The fused occupied loop
//! (`triples_occupied_fused.rs`) is still faster there.
//!
//! Janowski and Pulay, JCTC 4, 1585 (2008), section 4: loop over virtual
//! triples `a >= b >= c` so that the triples amplitude `W^abc_ijk` is an
//! `o^3` array that stays in cache, instead of the `v^3` array of an
//! occupied-triple loop (`triples_occupied.rs`), whose working set per worker
//! outgrows the shared L3 once every core runs. Equations as in PySCF's
//! reference (`cc/ccsd_t_slow.py`):
//!
//! ```text
//! X^xyz_pqr = sum_f (px|fy) t_rq^zf - sum_m (px|qm) t_mr^yz
//! W^abc_ijk = X^abc_ijk + X^acb_ikj + X^bac_jik + X^bca_jki + X^cab_kij + X^cba_kji
//! V^abc_ijk / 2 = (ia|jb) t_k^c + t_ij^ab f_kc + (ia|kc) t_j^b + t_ik^ac f_jb
//!               + (jb|kc) t_i^a + t_jk^bc f_ia
//! E(T) = 1/3 sum_{a>=b>=c} n_abc sum_ijk W r3(W + V/2) / D
//! ```
//!
//! with `r3(Y)_ijk = 4Y_ijk + Y_jki + Y_kij - 2Y_kji - 2Y_ikj - 2Y_jik` and
//! `n_abc` the number of distinct orderings (6 or 3 for the nonzero
//! triples). Work is batched as
//! `(a, b, block of c)`: the twelve contributions to `W` become three GEMMs
//! whose `c` index runs over the block, each operand a contiguous slice of a
//! layout prepared once. Tasks run in parallel with single-threaded BLAS.

use std::time::Instant;

use ndarray::{Array2, Array4};
use rayon::prelude::*;

use super::integrals::{axes, CcsdIntegrals};
use super::tensor_ops::{flat, permuted};
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::tensor_contractions::row_major_gemm;

/// Doubles of one worker's `W` block (`c_block * o^3`): about 0.4 MB, so
/// that W and the GEMM outputs of every worker stay in its share of the
/// cache. A fixed block of 16 was tuned for o = 11 and thrashed at o = 24.
const W_BLOCK_DOUBLES: usize = 48 * 1024;

/// Doubles the virtual-triple loop allocates on top of the integrals it
/// reads: `vvov`, `combo` and `lead`, the `[v,v,o,o]` copies of `(ia|jb)` and
/// `t2`, and each worker's `W`, GEMM and scratch buffers.
pub(super) fn required_doubles(nocc: usize, nvir: usize, workers: usize) -> usize {
    let (o, v) = (nocc, nvir);
    let width = v + o;
    let per_worker = 3 * c_block(o) * o.pow(3) + o.pow(3) + 2 * o * width + 2 * o;
    o * v.pow(3) + 2 * o * v * v * width + v * o * o * width + 2 * o * o * v * v + o.pow(3) * 4
        + workers * per_worker
}

/// Virtual orbitals `c` per task for `o` correlated occupied orbitals.
fn c_block(o: usize) -> usize {
    (W_BLOCK_DOUBLES / (o * o * o).max(1)).clamp(1, 16)
}

/// `out = alpha op(A) op(B)` on sub-slices with explicit leading dimensions.
#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_into(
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
    out: &mut [f64],
) {
    row_major_gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, 0.0, out, n);
}

/// Which occupied indices a `[pair, (c, x)]` product carries.
#[derive(Clone, Copy)]
enum PairPattern {
    IjCk,
    JiCk,
    IkCj,
    JkCi,
}

/// `W[c,i,j,k] += out[(p,q),(c,s,x)]` for one half `s` of a paired product,
/// with `(p,q,x)` a permutation of `(i,j,k)`.
fn scatter(w: &mut [f64], out: &[f64], o: usize, cb: usize, s: usize, pattern: PairPattern) {
    let ncok = cb * 2 * o;
    let column = |c: usize| (c * 2 + s) * o;
    let w_at = |c: usize, i: usize, j: usize| ((c * o + i) * o + j) * o;
    match pattern {
        PairPattern::IjCk | PairPattern::JiCk => {
            for c in 0..cb {
                for i in 0..o {
                    for j in 0..o {
                        let (p, q) = if matches!(pattern, PairPattern::IjCk) {
                            (i, j)
                        } else {
                            (j, i)
                        };
                        let source = &out[(p * o + q) * ncok + column(c)..][..o];
                        let target = &mut w[w_at(c, i, j)..][..o];
                        target.iter_mut().zip(source).for_each(|(t, s)| *t += s);
                    }
                }
            }
        }
        PairPattern::IkCj => {
            for c in 0..cb {
                for i in 0..o {
                    for k in 0..o {
                        let source = &out[(i * o + k) * ncok + column(c)..][..o];
                        for (j, s) in source.iter().enumerate() {
                            w[w_at(c, i, j) + k] += s;
                        }
                    }
                }
            }
        }
        PairPattern::JkCi => {
            for c in 0..cb {
                for j in 0..o {
                    for k in 0..o {
                        let source = &out[(j * o + k) * ncok + column(c)..][..o];
                        for (i, s) in source.iter().enumerate() {
                            w[w_at(c, i, j) + k] += s;
                        }
                    }
                }
            }
        }
    }
}

/// One unordered occupied triple of the energy loop.
struct OccupiedTriple {
    offsets: [usize; 6],
    repeats: f64,
    energy: f64,
}

/// Seconds since `clock`, restarting it.
fn lap(clock: &mut Instant) -> f64 {
    let elapsed = clock.elapsed().as_secs_f64();
    *clock = Instant::now();
    elapsed
}

/// `E(T)` and the worker-summed seconds of its GEMMs, W assembly and energy.
pub(super) fn triples_correction(
    ints: &CcsdIntegrals,
    t1: &Array2<f64>,
    t2: &Array4<f64>,
) -> (f64, [f64; 3]) {
    let (o, v) = (ints.nocc, ints.nvir);
    let (o2, o3, ov) = (o * o, o * o * o, o * v);

    // Layouts prepared once; every GEMM operand below is a contiguous slice.
    // `vovv[c,k,a,b] = (kc|ab)` already holds both `combo` rows contiguously
    // in their last index, so `combo` is filled from it directly; only `vvov`
    // needs its own copy (one o v^3 block instead of three at the peak).
    let vovv = flat(&ints.vovv);
    let k_vv = permuted(&ints.exchange, axes("abij", "ijab")); // (ia|jb)
    let t2_vv = permuted(t2, axes("abij", "ijab")); // t_ij^ab
                                                    // Merged operands: the particle and hole parts of two X terms share one
                                                    // GEMM over a combined inner index (f | m), length v + o:
                                                    // lead[x][(p,q)] = [t_pq^xf | -(px|qm)]
                                                    // combo[y][c][s][z] = s=0: [(zc|fy) | t_mz^yc],  s=1: [(zy|fc) | t_mz^cy]
    let width = v + o;
    let mut lead = vec![0.0; v * o2 * width];
    lead.par_chunks_mut(o2 * width)
        .enumerate()
        .for_each(|(x, slab)| {
            for p in 0..o {
                for q in 0..o {
                    let row = &mut slab[(p * o + q) * width..(p * o + q + 1) * width];
                    for f in 0..v {
                        row[f] = t2[[p, q, x, f]];
                    }
                    for m in 0..o {
                        row[v + m] = -ints.vooo[[x, p, q, m]];
                    }
                }
            }
        });
    let mut combo = vec![0.0; v * v * 2 * o * width];
    // The `f` run of `vovv[c, k, a, :]`, i.e. `(kc|a f)` for f = 0..v.
    let vovv_run = |c: usize, k: usize, a: usize| &vovv[((c * o + k) * v + a) * v..((c * o + k) * v + a + 1) * v];
    combo
        .par_chunks_mut(2 * o * width)
        .enumerate()
        .for_each(|(yc, slab)| {
            let (y, c) = (yc / v, yc % v);
            for z in 0..o {
                // (zc|fy) = (zc|yf)
                let first = &mut slab[z * width..(z + 1) * width];
                first[..v].copy_from_slice(vovv_run(c, z, y));
                for m in 0..o {
                    first[v + m] = t2[[m, z, y, c]];
                }
                // (zy|fc) = (zy|cf)
                let second = &mut slab[(o + z) * width..(o + z + 1) * width];
                second[..v].copy_from_slice(vovv_run(y, z, c));
                for m in 0..o {
                    second[v + m] = t2[[m, z, c, y]];
                }
            }
        });
    let vvov = permuted(&ints.vovv, axes("abif", "aibf")); // [a,b,i,f] = (ia|bf) = (ia|fb)
    let vvov = flat(&vvov);
    let (k_vv, t2_vv, t2s) = (flat(&k_vv), flat(&t2_vv), flat(t2));
    let t1s = t1.as_slice().expect("standard layout");
    let fov = ints.fov.as_slice().expect("standard layout");
    let (e_o, e_v) = (&ints.e_occ, &ints.e_vir);

    // The o x o slab [x, y, :, :] of a [v, v, o, o] layout.
    let pair_slab = |x: usize, y: usize| (x * v + y) * o2..(x * v + y + 1) * o2;

    // One task per (a, block of c); b runs inside, so the operands that
    // depend on a or on the c block stay in cache while b streams.
    // Unordered occupied triples i >= j >= k: flat offsets of the orderings
    // ijk, jki, kij (even) and ikj, jik, kji (odd), the repeat count of
    // equal indices, and e_i + e_j + e_k.
    let occupied_triples: Vec<OccupiedTriple> = (0..o)
        .flat_map(|i| (0..=i).flat_map(move |j| (0..=j).map(move |k| (i, j, k))))
        // A spatial orbital can supply at most two spin orbitals.
        .filter(|&(i, _, k)| i != k)
        .map(|(i, j, k)| {
            let at = |p: usize, q: usize, r: usize| (p * o + q) * o + r;
            OccupiedTriple {
                offsets: [at(i, j, k), at(j, k, i), at(k, i, j), at(i, k, j), at(j, i, k), at(k, j, i)],
                repeats: if i == j || j == k { 2.0 } else { 1.0 },
                energy: e_o[i] + e_o[j] + e_o[k],
            }
        })
        .collect();
    let cblock = c_block(o);
    let mut tasks: Vec<(usize, usize)> = (0..v)
        .flat_map(|a| (0..=a).step_by(cblock).map(move |c0| (a, c0)))
        .collect();
    tasks.sort_by_key(|&(a, c0)| std::cmp::Reverse(a - c0));

    let _single = SingleThreadedBlas::acquire();
    let contributions: Vec<(f64, [f64; 3])> = tasks
        .par_iter()
        .map_init(
            || {
                (
                    vec![0.0; cblock * o3],
                    vec![0.0; 2 * cblock * o3],
                    vec![0.0; 2 * o * width],
                    vec![0.0; o3],
                    (vec![0.0; o], vec![0.0; o]),
                )
            },
            |(w, out, paired, y, (t1_c, f_c)), &(a, c0)| {
                let mut task_energy = 0.0;
                let mut prof = [0.0f64; 3];
                let mut clock = Instant::now();
                for b in c0..=a {
                    let c1 = (c0 + cblock).min(b + 1);
                    let cb = c1 - c0;
                    let w = &mut w[..cb * o3]; // [c][i][j][k]
                    w.fill(0.0);
                    let ncok = cb * o; // columns (c, x) of the [pair, (c, x)] products

                    // 1p + 6h and 3p + 5h in one GEMM over f | m:
                    // [(c,k,x), r] = lead[c][(k,x)] . paired[r], with
                    // paired[i] = [(ia|fb) | t_mi^ba] and paired[o+j] = [(jb|fa) | t_mj^ab].
                    for r in 0..o {
                        let (first, second) = paired.split_at_mut(o * width);
                        let row = &mut first[r * width..(r + 1) * width];
                        row[..v].copy_from_slice(&vvov[((a * v + b) * o + r) * v..((a * v + b) * o + r + 1) * v]);
                        for m in 0..o {
                            row[v + m] = t2s[((m * o + r) * v + b) * v + a];
                        }
                        let row = &mut second[r * width..(r + 1) * width];
                        row[..v].copy_from_slice(&vvov[((b * v + a) * o + r) * v..((b * v + a) * o + r + 1) * v]);
                        for m in 0..o {
                            row[v + m] = t2s[((m * o + r) * v + a) * v + b];
                        }
                    }
                    let two_o = 2 * o;
                    let out_paired = &mut out[..cb * o2 * two_o];
                    gemm_into(
                        false,
                        true,
                        cb * o2,
                        two_o,
                        width,
                        1.0,
                        &lead[c0 * o2 * width..],
                        width,
                        paired,
                        width,
                        out_paired,
                    );
                    prof[0] += lap(&mut clock);
                    // W[c,i,j,k] += out[(c,k,j), i] + out[(c,k,i), o + j]
                    for c in 0..cb {
                        let wc = &mut w[c * o3..(c + 1) * o3];
                        for k in 0..o {
                            let tile = &out_paired[(c * o + k) * o * two_o..(c * o + k + 1) * o * two_o];
                            for j in 0..o {
                                let row = &tile[j * two_o..(j + 1) * two_o];
                                for i in 0..o {
                                    wc[(i * o + j) * o + k] += row[i] + tile[i * two_o + o + j];
                                }
                            }
                        }
                    }
                    prof[1] += lap(&mut clock);
                    // [pair, (c,x)] products, scattered into W by `scatter`.
                    let n2 = 2 * ncok; // columns (c, s, x)
                    let out_pc = &mut out[..o2 * n2];
                    let combo_rows = |y: usize| (y * v + c0) * 2 * o * width;
                    // 6p + 1h [s=0, (i,j)(c,k)] and 4p + 2h [s=1, (i,k)(c,j)]
                    gemm_into(
                        false,
                        true,
                        o2,
                        n2,
                        width,
                        1.0,
                        &lead[a * o2 * width..],
                        width,
                        &combo[combo_rows(b)..],
                        width,
                        out_pc,
                    );
                    prof[0] += lap(&mut clock);
                    scatter(w, out_pc, o, cb, 0, PairPattern::IjCk);
                    prof[1] += lap(&mut clock);
                    scatter(w, out_pc, o, cb, 1, PairPattern::IkCj);
                    prof[1] += lap(&mut clock);
                    // 5p + 3h [s=0, (j,i)(c,k)] and 2p + 4h [s=1, (j,k)(c,i)]
                    gemm_into(
                        false,
                        true,
                        o2,
                        n2,
                        width,
                        1.0,
                        &lead[b * o2 * width..],
                        width,
                        &combo[combo_rows(a)..],
                        width,
                        out_pc,
                    );
                    prof[0] += lap(&mut clock);
                    scatter(w, out_pc, o, cb, 0, PairPattern::JiCk);
                    prof[1] += lap(&mut clock);
                    scatter(w, out_pc, o, cb, 1, PairPattern::JkCi);
                    prof[1] += lap(&mut clock);
                    // Energy of each (a, b, c) in the block.
                    let mut energy = 0.0;
                    // Exclude the Pauli-forbidden a = b = c term before
                    // division. Its formal zero numerator cannot rescue 0/0.
                    for c in c0..c1.min(a) {
                        let wc = &w[(c - c0) * o3..(c - c0 + 1) * o3];
                        let (k_ab, t_ab) = (&k_vv[pair_slab(a, b)], &t2_vv[pair_slab(a, b)]);
                        let (k_ac, t_ac) = (&k_vv[pair_slab(a, c)], &t2_vv[pair_slab(a, c)]);
                        let (k_bc, t_bc) = (&k_vv[pair_slab(b, c)], &t2_vv[pair_slab(b, c)]);
                        // Columns c of t1 and f_ov, contiguous for the k loop.
                        for k in 0..o {
                            t1_c[k] = t1s[k * v + c];
                            f_c[k] = fov[k * v + c];
                        }
                        for i in 0..o {
                            let (t1_ia, f_ia) = (t1s[i * v + a], fov[i * v + a]);
                            let (k_ac_i, t_ac_i) = (&k_ac[i * o..(i + 1) * o], &t_ac[i * o..(i + 1) * o]);
                            for j in 0..o {
                                let (t1_jb, f_jb) = (t1s[j * v + b], fov[j * v + b]);
                                let (kab, tab) = (k_ab[i * o + j], t_ab[i * o + j]);
                                let (k_bc_j, t_bc_j) = (&k_bc[j * o..(j + 1) * o], &t_bc[j * o..(j + 1) * o]);
                                let row = (i * o + j) * o;
                                let (y_row, w_row) = (&mut y[row..row + o], &wc[row..row + o]);
                                for k in 0..o {
                                    y_row[k] = w_row[k]
                                        + kab * t1_c[k]
                                        + tab * f_c[k]
                                        + k_ac_i[k] * t1_jb
                                        + t_ac_i[k] * f_jb
                                        + k_bc_j[k] * t1_ia
                                        + t_bc_j[k] * f_ia;
                                }
                            }
                        }
                        // r3 from even/odd sums over the six orderings of each
                        // unordered occupied triple (D is the same for all six).
                        let e_abc = e_v[a] + e_v[b] + e_v[c];
                        let mut sum = 0.0;
                        for triple in &occupied_triples {
                            let p = &triple.offsets;
                            let ws = [wc[p[0]], wc[p[1]], wc[p[2]], wc[p[3]], wc[p[4]], wc[p[5]]];
                            let ys = [y[p[0]], y[p[1]], y[p[2]], y[p[3]], y[p[4]], y[p[5]]];
                            let diagonal: f64 = ws.iter().zip(&ys).map(|(p, q)| p * q).sum();
                            let (even_w, odd_w) = (ws[0] + ws[1] + ws[2], ws[3] + ws[4] + ws[5]);
                            let (even_y, odd_y) = (ys[0] + ys[1] + ys[2], ys[3] + ys[4] + ys[5]);
                            let contraction = 3.0 * diagonal
                                + even_w * (even_y - 2.0 * odd_y)
                                + odd_w * (odd_y - 2.0 * even_y);
                            sum += contraction / (triple.repeats * (triple.energy - e_abc));
                        }
                        let orderings = if a == b || b == c { 3.0 } else { 6.0 };
                        energy += orderings * sum / 3.0;
                    }
                    prof[2] += lap(&mut clock);
                    task_energy += energy;
                }
                (task_energy, prof)
            },
        )
        .collect();
    let mut profile = [0.0; 3];
    for (_, task) in &contributions {
        for (total, part) in profile.iter_mut().zip(task) {
            *total += part;
        }
    }
    (contributions.iter().map(|(energy, _)| energy).sum(), profile)
}
