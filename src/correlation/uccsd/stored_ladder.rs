//! The particle-particle ladder with the undressed integrals stored once and
//! the T1 dressing added as corrections.
//!
//! The dressed virtual rows `B~[Q,a,e] = B[Q,a,e] - sum_m t_m^a B[Q,m,e]` give
//!
//! ```text
//! (ae|bf)~ = (ae|bf) - t_m^a (me|bf) - t_n^b (ae|nf) + t_m^a t_n^b (me|nf)
//! L_ij^ab  = sum_ef t_ij^ef (ae|bf)~
//!          = L0 - t_m^a X_ij^mb - t_n^b X'_ij^an + t_m^a t_n^b Z_ij^mn
//! ```
//!
//! with `X_ij^mb = sum_ef t_ij^ef (me|bf)`, `X'_ij^an = sum_ef t_ij^ef (ae|nf)`
//! (o^3 v^3 GEMMs on stored `ovvv` blocks) and `Z_ij^mn = sum_ef t_ij^ef (me|nf)`,
//! the product `W_mnij` needs anyway. `L0` contracts with integrals stored
//! once, in lower-triangular row blocks (`ladder_triangle.rs` of the
//! closed-shell code): for a same-spin block only
//! `V-_(ab),(ef) = (ae|bf) - (af|be)` over pairs `a > b`, `e > f` (the
//! amplitudes are antisymmetric), for the alpha-beta block the symmetric
//! matrix `V_(aB),(eF) = (ae|BF)`. This replaces the `rank * v^4` rebuild of
//! `ladder.rs` in every iteration by `o^2 v^4`-type contractions only.

use ndarray::{Array2, Array3, Array4};
use rayon::prelude::*;

use super::residual::mm;
use crate::correlation::ccsd::TriangleBlocks;
use crate::numeric::tensor_contractions::row_major_gemm;

/// Virtual rows `a` per row block of the stored matrices.
const ROWS_PER_BLOCK: usize = 4;

fn pair_gt(a: usize, b: usize) -> usize {
    a * (a - 1) / 2 + b
}

/// Block starts `a = 0, rows, 2 rows, ..., v`.
fn starts(v: usize) -> Vec<usize> {
    (0..v).step_by(ROWS_PER_BLOCK).chain(std::iter::once(v)).collect()
}

/// Doubles of the stored ladders and `ovvv` blocks for occupied `o` and
/// virtual `v` of both spins.
pub(super) fn stored_doubles(o: [usize; 2], v: [usize; 2]) -> usize {
    let same: usize = (0..2)
        .map(|s| TriangleBlocks::doubles(&starts(v[s]).iter().map(|&a| a * a.saturating_sub(1) / 2).collect::<Vec<_>>()))
        .sum();
    let opposite = TriangleBlocks::doubles(&starts(v[0]).iter().map(|&a| a * v[1]).collect::<Vec<_>>());
    let ovvv = o[0] * v[0] * v[0] * v[0] + o[1] * v[1] * v[1] * v[1] + o[0] * v[0] * v[1] * v[1] + o[1] * v[1] * v[0] * v[0];
    same + opposite + ovvv + ROWS_PER_BLOCK * v[0].max(v[1]).pow(3)
}

pub(super) struct StoredLadder {
    /// `V-` per spin over pairs `a > b`.
    same: [TriangleBlocks; 2],
    /// `V_(aB),(eF)` over `a * v_beta + B`.
    opposite: TriangleBlocks,
    /// `(me|bf)` as `[(m,b),(e,f)]`, all of spin `s`.
    ovvv_same: [Array2<f64>; 2],
    /// `(me|BF)` as `[(m,B),(e,F)]`, `m, e` alpha.
    ovvv_alpha_beta: Array2<f64>,
    /// `(NF|ae)` as `[(N,a),(e,F)]`, `N, F` beta.
    ovvv_beta_alpha: Array2<f64>,
}

impl StoredLadder {
    /// From the undressed virtual factors `b_vv[s]` as `[Q, (a,e)]` and the
    /// stored `(me|bf)` blocks `ovvv[u]` as `[SC, (b,f)]` (`stored_blocks.rs`),
    /// whose rows of spin `s` are the `(m,e)` of that spin.
    pub fn new(b_vv: &[Array2<f64>; 2], ovvv: &[Array2<f64>; 2], o: [usize; 2], v: [usize; 2]) -> Self {
        let off = [0, o[0] * v[0]];
        let gram = |s: usize, u: usize| ovvv[u].slice(ndarray::s![off[s]..off[s] + o[s] * v[s], ..]).to_owned();
        let same = [0, 1].map(|s| same_spin(&b_vv[s], v[s]));
        let opposite = opposite_spin(&b_vv[0], &b_vv[1], v[0], v[1]);
        // (me|bf) as [(m,e),(b,f)], regrouped to [(m,b),(e,f)].
        let regroup = |gram: Array2<f64>, om: usize, ve: usize, vb: usize, vf: usize| {
            Array2::from_shape_fn((om * vb, ve * vf), |(mb, ef)| {
                let (m, b) = (mb / vb, mb % vb);
                let (e, f) = (ef / vf, ef % vf);
                gram[[m * ve + e, b * vf + f]]
            })
        };
        let ovvv_same = [0, 1].map(|s| regroup(gram(s, s), o[s], v[s], v[s], v[s]));
        let ovvv_alpha_beta = regroup(gram(0, 1), o[0], v[0], v[1], v[1]);
        // (NF|ae) as [(N,F),(a,e)], regrouped to [(N,a),(e,F)].
        let gram = gram(1, 0);
        let ovvv_beta_alpha = Array2::from_shape_fn((o[1] * v[0], v[0] * v[1]), |(na, ef)| {
            let (n, a) = (na / v[0], na % v[0]);
            let (e, f) = (ef / v[1], ef % v[1]);
            gram[[n * v[1] + f, a * v[0] + e]]
        });
        Self { same, opposite, ovvv_same, ovvv_alpha_beta, ovvv_beta_alpha }
    }

    /// The same-spin ladder of spin `s` for antisymmetric `t` (`[o,o,v,v]`),
    /// singles `t1` and `z[(m,n),(i,j)] = sum_ef t_ij^ef (me|nf)`.
    pub fn same_spin(&self, s: usize, t: &Array4<f64>, t1: &Array2<f64>, z: &Array2<f64>) -> Array4<f64> {
        let (o, _, v, _) = t.dim();
        let (np, nq) = (o * o.saturating_sub(1) / 2, v * v.saturating_sub(1) / 2);
        let mut packed = vec![0.0; np * nq];
        packed.par_chunks_mut(nq.max(1)).enumerate().for_each(|(ij, row)| {
            let (i, j) = unpair(ij);
            for e in 1..v {
                for f in 0..e {
                    row[pair_gt(e, f)] = t[[i, j, e, f]];
                }
            }
        });
        let mut product = vec![0.0; np * nq];
        if np > 0 && nq > 0 {
            self.same[s].multiply(np, &packed, &mut product);
        }
        let mut out = Array4::<f64>::zeros((o, o, v, v));
        for i in 1..o {
            for j in 0..i {
                let row = &product[pair_gt(i, j) * nq..(pair_gt(i, j) + 1) * nq];
                for a in 1..v {
                    for b in 0..a {
                        let x = row[pair_gt(a, b)];
                        out[[i, j, a, b]] = x;
                        out[[j, i, a, b]] = -x;
                        out[[i, j, b, a]] = -x;
                        out[[j, i, b, a]] = x;
                    }
                }
            }
        }
        // -P(ab) t_m^a X_ij^mb + t_m^a t_n^b Z_ij^mn (X' = -X^T for same spin).
        let x = mm(false, &self.ovvv_same[s], true, &t.clone().into_shape((o * o, v * v)).unwrap()); // [(m,b),(i,j)]
        let tx = mm(true, t1, false, &x.into_shape((o, v * o * o)).unwrap()).into_shape((v, v, o * o)).unwrap(); // [a,b,(ij)]
        let tz = dress_both(t1, t1, z, o, o, v, v); // [a,b,(ij)]
        out.indexed_iter_mut().for_each(|((i, j, a, b), value)| {
            let ij = i * o + j;
            *value += -tx[[a, b, ij]] + tx[[b, a, ij]] + tz[[a, b, ij]];
        });
        out
    }

    /// The alpha-beta ladder for `t[i,J,e,F]`, singles of both spins and
    /// `z[(m,N),(i,J)] = sum_eF t_iJ^eF (me|NF)`.
    pub fn opposite_spin(&self, t: &Array4<f64>, t1: &[Array2<f64>; 2], z: &Array2<f64>) -> Array4<f64> {
        let (oa, ob, va, vb) = t.dim();
        let flat = t.as_slice().expect("standard layout");
        let mut out = Array4::<f64>::zeros((oa, ob, va, vb));
        if oa * ob > 0 && va * vb > 0 {
            self.opposite.multiply(oa * ob, flat, out.as_slice_mut().unwrap());
        }
        let t2 = t.clone().into_shape((oa * ob, va * vb)).unwrap();
        let x = mm(false, &self.ovvv_alpha_beta, true, &t2); // [(m,B),(iJ)]
        let tx = mm(true, &t1[0], false, &x.into_shape((oa, vb * oa * ob)).unwrap()).into_shape((va, vb, oa * ob)).unwrap(); // [a,B,(iJ)]
        let xp = mm(false, &self.ovvv_beta_alpha, true, &t2); // [(N,a),(iJ)]
        let txp = mm(true, &t1[1], false, &xp.into_shape((ob, va * oa * ob)).unwrap()).into_shape((vb, va, oa * ob)).unwrap(); // [B,a,(iJ)]
        let tz = dress_both(&t1[0], &t1[1], z, oa, ob, va, vb); // [a,B,(iJ)]
        out.indexed_iter_mut().for_each(|((i, j, a, b), value)| {
            let ij = i * ob + j;
            *value += -tx[[a, b, ij]] - txp[[b, a, ij]] + tz[[a, b, ij]];
        });
        out
    }
}

/// `(i, j)` of the pair index `i > j`.
fn unpair(index: usize) -> (usize, usize) {
    let mut i = ((((8 * index + 1) as f64).sqrt() + 1.0) / 2.0) as usize;
    while i * (i - 1) / 2 > index {
        i -= 1;
    }
    while (i + 1) * i / 2 <= index {
        i += 1;
    }
    (i, index - i * (i - 1) / 2)
}

/// `[a, b, (ij)] = sum_mn t1a[m,a] t1b[n,b] z[(m,n),(ij)]`.
fn dress_both(t1a: &Array2<f64>, t1b: &Array2<f64>, z: &Array2<f64>, o1: usize, o2: usize, v1: usize, v2: usize) -> Array3<f64> {
    let pairs = z.ncols();
    // sum_n t1b[n,b] z[(m,n),(ij)] -> [b, (m, ij)]
    let z_n = Array2::from_shape_fn((o2, o1 * pairs), |(n, m_ij)| z[[(m_ij / pairs) * o2 + n, m_ij % pairs]]);
    let u = mm(true, t1b, false, &z_n);
    // sum_m t1a[m,a] u[b,(m,ij)] -> [a, (b, ij)]
    let u_m = Array2::from_shape_fn((o1, v2 * pairs), |(m, b_ij)| u[[b_ij / pairs, m * pairs + b_ij % pairs]]);
    mm(true, t1a, false, &u_m).into_shape((v1, v2, pairs)).expect("shape")
}

/// `V-` of one spin over pairs `a > b`, built from `B[Q,(a,e)]` block by
/// block: the rows of a block stop at columns `e < a1`, so one GEMM giving
/// `(ae|bf)` for `a` in the block and `e, b, f < a1` holds what they need.
fn same_spin(b_vv: &Array2<f64>, v: usize) -> TriangleBlocks {
    let rank = b_vv.nrows();
    let bounds: Vec<usize> = starts(v).iter().map(|&a| a * a.saturating_sub(1) / 2).collect();
    let mut blocks = TriangleBlocks::zeros(bounds);
    let factors = b_vv.as_slice().expect("standard layout");
    for k in 0..blocks.block_count() {
        let (a0, a1) = (k * ROWS_PER_BLOCK, ((k + 1) * ROWS_PER_BLOCK).min(v));
        let r1 = blocks.rows(k).1;
        if r1 == 0 || blocks.rows(k).0 == r1 {
            continue;
        }
        let na = a1 - a0;
        let mut left = vec![0.0; rank * na * a1];
        let mut right = vec![0.0; rank * a1 * a1];
        left.par_chunks_mut(na * a1).zip(right.par_chunks_mut(a1 * a1)).zip(factors.par_chunks(v * v)).for_each(|((l, r), b)| {
            for a in a0..a1 {
                l[(a - a0) * a1..(a - a0 + 1) * a1].copy_from_slice(&b[a * v..a * v + a1]);
            }
            for x in 0..a1 {
                r[x * a1..(x + 1) * a1].copy_from_slice(&b[x * v..x * v + a1]);
            }
        });
        let mut m = vec![0.0; na * a1 * a1 * a1];
        row_major_gemm(true, false, na * a1, a1 * a1, rank, 1.0, &left, na * a1, &right, a1 * a1, 0.0, &mut m, a1 * a1);
        let at = |a: usize, e: usize, b: usize, f: usize| m[(((a - a0) * a1 + e) * a1 + b) * a1 + f];
        let rows: Vec<(usize, usize)> = (a0..a1).flat_map(|a| (0..a).map(move |b| (a, b))).collect();
        blocks.block_mut(k).par_chunks_mut(r1).zip(rows.par_iter()).for_each(|(row, &(a, b))| {
            for e in 1..a1 {
                for f in 0..e {
                    row[pair_gt(e, f)] = at(a, e, b, f) - at(a, f, b, e);
                }
            }
        });
    }
    blocks
}

/// `V_(aB),(eF) = (ae|BF)` over `a * v_beta + B`, block by block in `a`.
fn opposite_spin(b_alpha: &Array2<f64>, b_beta: &Array2<f64>, va: usize, vb: usize) -> TriangleBlocks {
    let rank = b_alpha.nrows();
    let bounds: Vec<usize> = starts(va).iter().map(|&a| a * vb).collect();
    let mut blocks = TriangleBlocks::zeros(bounds);
    let (alpha, beta) = (b_alpha.as_slice().expect("standard layout"), b_beta.as_slice().expect("standard layout"));
    for k in 0..blocks.block_count() {
        let (a0, a1) = (k * ROWS_PER_BLOCK, ((k + 1) * ROWS_PER_BLOCK).min(va));
        let r1 = blocks.rows(k).1;
        let na = a1 - a0;
        // left[Q, (a, e)] for a in the block, e < a1.
        let mut left = vec![0.0; rank * na * a1];
        left.par_chunks_mut(na * a1).zip(alpha.par_chunks(va * va)).for_each(|(l, b)| {
            for a in a0..a1 {
                l[(a - a0) * a1..(a - a0 + 1) * a1].copy_from_slice(&b[a * va..a * va + a1]);
            }
        });
        let mut m = vec![0.0; na * a1 * vb * vb]; // [(a,e),(B,F)]
        row_major_gemm(true, false, na * a1, vb * vb, rank, 1.0, &left, na * a1, beta, vb * vb, 0.0, &mut m, vb * vb);
        blocks.block_mut(k).par_chunks_mut(r1).enumerate().for_each(|(local, row)| {
            let (a, big_b) = (a0 + local / vb, local % vb);
            for e in 0..a1 {
                let source = &m[((a - a0) * a1 + e) * vb * vb + big_b * vb..][..vb];
                row[e * vb..(e + 1) * vb].copy_from_slice(source);
            }
        });
    }
    blocks
}
