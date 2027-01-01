//! The GEMM operands of the unrestricted (T), built per batch of occupied
//! orbitals.
//!
//! Every connected-triples term is a particle contraction over a virtual `e`
//! plus a hole contraction over an occupied `m` that writes the same layout,
//! so each pair runs as one GEMM over the combined inner index `e|m`
//! (`v + o` long), as in the closed-shell `ccsd/triples_occupied_fused.rs`.
//! Same-spin virtual pairs are packed, `b > c`.
//!
//! `s` is the spin of the same-spin pairs and `u` the other spin; `tm` is
//! the mixed doubles block `tm[i, M, b, C]` with `i, b` of spin `s` and
//! `M, C` of spin `u`:
//!
//! ```text
//! S_p[(b>c), e|m] = [ <ep||bc>      | t_pm^bc      ]   per occupied p, batched
//! P_i[(b,C), E|M] = [ (ib|EC)       | tm[i,M,b,C]  ]   per occupied i, batched
//! O_K[(b,C), e|m] = [ (eb|KC)       | -tm[m,K,b,C] ]   per occupied K, batched
//! A_qr[a, e|m]    = [ t_qr^ae       | -<ma||qr>    ]   per pair, all held (o^2 v)
//! L_jK[a, E|M]    = [ -tm[j,K,a,E]  | (MK|aj)      ]   per pair, all held
//! R_jK[C, e|m]    = [ tm[j,K,e,C]   | (mj|CK)      ]   per pair, all held
//! ```
//!
//! The `o v^3`-sized ones (`S`, `P`, `O`) come from the slabs `(px|yz)` of a
//! batch of occupied `p`: a view of the rank-free CCSD's stored `(me|bc)`
//! blocks when they exist, otherwise one GEMM over the factor index.

use std::ops::Range;

use ndarray::{s, Array2, Array4, ArrayView2, CowArray, Ix2};
use rayon::prelude::*;

use super::residual::mm;

/// `b (b - 1) / 2 + c`, the packed index of the pair `b > c`.
#[inline]
pub(super) fn pair(b: usize, c: usize) -> usize {
    b * (b.max(1) - 1) / 2 + c
}

/// Row `index` of a row-major block with `ncols` columns.
fn row(block: &[f64], ncols: usize, index: usize) -> &[f64] {
    &block[index * ncols..(index + 1) * ncols]
}

/// Orbital dimensions of both spins and the offsets of their `(i a)` rows in
/// the spin-conserving compound space SC.
#[derive(Clone, Copy, Debug)]
pub(super) struct Dims {
    pub o: [usize; 2],
    pub v: [usize; 2],
    pub off: [usize; 2],
}

impl Dims {
    pub fn kk(&self, s: usize) -> usize {
        self.v[s] + self.o[s]
    }

    pub fn npair(&self, s: usize) -> usize {
        self.v[s] * (self.v[s].max(1) - 1) / 2
    }
}

/// Where the slabs `(px|yz)` (`p` occupied and `x` virtual of spin `s`,
/// `y, z` virtual of spin `t`) come from.
pub(super) enum SlabSource<'a> {
    /// The rank-free CCSD's `(me|bc)` blocks, `[SC, (b,c)]` with `b, c` of
    /// spin `t`.
    Stored(&'a [Array2<f64>; 2]),
    /// `B_ov^s[Q, (p,x)]` and `B_vv^t[Q, (y,z)]`.
    Factors { b_ov: &'a [Array2<f64>; 2], b_vv: [Array2<f64>; 2] },
}

impl SlabSource<'_> {
    /// `(px|yz)` for `p` in `occ` of spin `s`, as `[(p,x), (y,z)]` with `y, z`
    /// of spin `t`; a view of the stored blocks or a new product.
    pub fn slab(&self, d: &Dims, s: usize, t: usize, occ: &Range<usize>) -> CowArray<'_, f64, Ix2> {
        let rows = d.off[s] + occ.start * d.v[s]..d.off[s] + occ.end * d.v[s];
        match self {
            SlabSource::Stored(ovvv) => CowArray::from(ovvv[t].slice(s![rows, ..])),
            SlabSource::Factors { b_ov, b_vv } => {
                let local = occ.start * d.v[s]..occ.end * d.v[s];
                let columns: ArrayView2<f64> = b_ov[s].slice(s![.., local]);
                CowArray::from(mm(true, &columns, false, &b_vv[t]))
            }
        }
    }

    /// Doubles of the largest temporary slab for `n` occupied orbitals.
    pub fn temporary_doubles(&self, d: &Dims, n: usize) -> usize {
        match self {
            SlabSource::Stored(_) => 0,
            SlabSource::Factors { .. } => {
                let v = d.v[0].max(d.v[1]);
                n * v * v * v
            }
        }
    }
}

/// `A_qr` of one spin: every same-spin occupied pair.
pub(super) struct SameSpinPairs {
    pub o: usize,
    pub v: usize,
    pub kk: usize,
    /// `[o][o][v][kk]`.
    a_ops: Vec<f64>,
}

impl SameSpinPairs {
    pub fn doubles(d: &Dims, s: usize) -> usize {
        d.o[s] * d.o[s] * d.v[s] * d.kk(s)
    }

    /// `ovoo[s] = (me|kj)` as `[SC, (k,j)]` with `k, j` of spin `s`.
    pub fn new(d: &Dims, s: usize, ovoo: &Array2<f64>, t2: &Array4<f64>) -> Self {
        let (o, v, off, kk) = (d.o[s], d.v[s], d.off[s], d.kk(s));
        let (ovoo, t2) = (ovoo.as_slice().expect("standard layout"), t2.as_slice().expect("standard layout"));
        let mut a_ops = vec![0.0; o * o * v * kk];
        a_ops.par_chunks_mut(kk.max(1)).enumerate().for_each(|(index, out)| {
            let (q, r, a) = (index / (o * v), (index / v) % o, index % v);
            out[..v].copy_from_slice(&t2[((q * o + r) * v + a) * v..((q * o + r) * v + a + 1) * v]);
            // -<ma||qr> = -(ra|mq) + (qa|mr)
            let (ra, qa) = (row(ovoo, o * o, off + r * v + a), row(ovoo, o * o, off + q * v + a));
            for m in 0..o {
                out[v + m] = qa[m * o + r] - ra[m * o + q];
            }
        });
        Self { o, v, kk, a_ops }
    }

    pub fn a_op(&self, q: usize, r: usize) -> &[f64] {
        let n = self.v * self.kk;
        let index = q * self.o + r;
        &self.a_ops[index * n..(index + 1) * n]
    }
}

/// `L_jK` and `R_jK` of one mixed spin case: every (pair-spin, odd-spin)
/// occupied pair.
pub(super) struct MixedPairs {
    o: [usize; 2],
    v: [usize; 2],
    pub kk: [usize; 2],
    /// `[o_s][o_u][v_s][kk_u]`.
    left: Vec<f64>,
    /// `[o_s][o_u][v_u][kk_s]`.
    right: Vec<f64>,
}

impl MixedPairs {
    pub fn doubles(d: &Dims, s: usize) -> usize {
        let u = 1 - s;
        d.o[s] * d.o[u] * (d.v[s] * d.kk(u) + d.v[u] * d.kk(s))
    }

    /// `ovoo[x]` the `[SC, (k,j)]` blocks with `k, j` of spin `x`.
    pub fn new(d: &Dims, s: usize, ovoo: &[Array2<f64>; 2], tm: &Array4<f64>) -> Self {
        let u = 1 - s;
        let (os, ou, vs, vu) = (d.o[s], d.o[u], d.v[s], d.v[u]);
        let kk = [d.kk(s), d.kk(u)];
        let tm = tm.as_slice().expect("standard layout");
        let at = |i: usize, m: usize, b: usize, c: usize| tm[((i * ou + m) * vs + b) * vu + c];
        let (voo_s, voo_u) = (ovoo[s].as_slice().expect("standard layout"), ovoo[u].as_slice().expect("standard layout"));
        let mut left = vec![0.0; os * ou * vs * kk[1]];
        left.par_chunks_mut(kk[1].max(1)).enumerate().for_each(|(index, out)| {
            let (j, k, a) = (index / (ou * vs), (index / vs) % ou, index % vs);
            for e in 0..vu {
                out[e] = -at(j, k, a, e);
            }
            // (MK|aj) = (ja|MK)
            let ja = row(voo_u, ou * ou, d.off[s] + j * vs + a);
            for m in 0..ou {
                out[vu + m] = ja[m * ou + k];
            }
        });
        let mut right = vec![0.0; os * ou * vu * kk[0]];
        right.par_chunks_mut(kk[0].max(1)).enumerate().for_each(|(index, out)| {
            let (j, k, c) = (index / (ou * vu), (index / vu) % ou, index % vu);
            for e in 0..vs {
                out[e] = at(j, k, e, c);
            }
            // (mj|CK) = (KC|mj)
            let kc = row(voo_s, os * os, d.off[u] + k * vu + c);
            for m in 0..os {
                out[vs + m] = kc[m * os + j];
            }
        });
        Self { o: [os, ou], v: [vs, vu], kk, left, right }
    }

    pub fn left_op(&self, j: usize, k: usize) -> &[f64] {
        let n = self.v[0] * self.kk[1];
        let index = j * self.o[1] + k;
        &self.left[index * n..(index + 1) * n]
    }

    pub fn right_op(&self, j: usize, k: usize) -> &[f64] {
        let n = self.v[1] * self.kk[0];
        let index = j * self.o[1] + k;
        &self.right[index * n..(index + 1) * n]
    }
}

/// `S_p`, and for a mixed pass `P_p`, of a batch of occupied orbitals `p`
/// of spin `s`.
pub(super) struct OccupiedBatch {
    pub range: Range<usize>,
    s_len: usize,
    p_len: usize,
    /// `[p][npair][kk_s]`.
    s_ops: Vec<f64>,
    /// `[p][(b,C)][kk_u]`, empty for a same-spin pass.
    p_ops: Vec<f64>,
}

impl OccupiedBatch {
    /// Doubles per occupied orbital of `S` and of `P`.
    pub fn doubles_per_orbital(d: &Dims, s: usize) -> [usize; 2] {
        let u = 1 - s;
        [d.npair(s) * d.kk(s), d.v[s] * d.v[u] * d.kk(u)]
    }

    /// `t2` the same-spin doubles of spin `s`; `tm` the mixed doubles with
    /// pair spin `s` when `P` is wanted.
    pub fn new(d: &Dims, s: usize, range: Range<usize>, source: &SlabSource, t2: &Array4<f64>, tm: Option<&Array4<f64>>) -> Self {
        let u = 1 - s;
        let (o, v, kk, npair) = (d.o[s], d.v[s], d.kk(s), d.npair(s));
        let [s_len, p_len] = Self::doubles_per_orbital(d, s);
        let t2 = t2.as_slice().expect("standard layout");
        let pairs: Vec<(usize, usize)> = (1..v).flat_map(|b| (0..b).map(move |c| (b, c))).collect();
        let start = range.start;
        let mut s_ops = vec![0.0; range.len() * s_len];
        {
            // (pc|eb) as [(p,c), (e,b)]
            let slab = source.slab(d, s, s, &range);
            let slab = slab.as_slice().expect("standard layout");
            s_ops.par_chunks_mut(kk.max(1)).enumerate().for_each(|(index, out)| {
                let (local, (b, c)) = (index / npair, pairs[index % npair]);
                let p = start + local;
                // <ep||bc> = (pc|eb) - (pb|ec)
                let (pc, pb) = (row(slab, v * v, local * v + c), row(slab, v * v, local * v + b));
                for e in 0..v {
                    out[e] = pc[e * v + b] - pb[e * v + c];
                }
                for m in 0..o {
                    out[v + m] = t2[((p * o + m) * v + b) * v + c];
                }
            });
        }
        let p_ops = match tm {
            None => Vec::new(),
            Some(tm) => {
                let (ou, vu, kk_u) = (d.o[u], d.v[u], d.kk(u));
                let tm = tm.as_slice().expect("standard layout");
                let mut p_ops = vec![0.0; range.len() * p_len];
                // (ib|EC) as [(i,b), (E,C)]
                let slab = source.slab(d, s, u, &range);
                let slab = slab.as_slice().expect("standard layout");
                p_ops.par_chunks_mut(kk_u.max(1)).enumerate().for_each(|(index, out)| {
                    let (local, b, c) = (index / (v * vu), (index / vu) % v, index % vu);
                    let i = start + local;
                    let ib = row(slab, vu * vu, local * v + b);
                    for e in 0..vu {
                        out[e] = ib[e * vu + c];
                    }
                    for m in 0..ou {
                        out[vu + m] = tm[((i * ou + m) * v + b) * vu + c];
                    }
                });
                p_ops
            }
        };
        Self { range, s_len, p_len, s_ops, p_ops }
    }

    pub fn s_op(&self, p: usize) -> &[f64] {
        let local = p - self.range.start;
        &self.s_ops[local * self.s_len..(local + 1) * self.s_len]
    }

    pub fn p_op(&self, p: usize) -> &[f64] {
        let local = p - self.range.start;
        &self.p_ops[local * self.p_len..(local + 1) * self.p_len]
    }
}

/// The batch among `batches` that holds occupied orbital `p`.
pub(super) fn holding<'a>(batches: &[&'a OccupiedBatch], p: usize) -> &'a OccupiedBatch {
    batches.iter().find(|batch| batch.range.contains(&p)).expect("occupied orbital outside the held batches")
}

/// `O_K` of a batch of occupied orbitals `K` of the odd spin `u`, for pair
/// spin `s`.
pub(super) struct OddBatch {
    pub range: Range<usize>,
    o_len: usize,
    /// `[K][(b,C)][kk_s]`.
    o_ops: Vec<f64>,
}

impl OddBatch {
    pub fn doubles_per_orbital(d: &Dims, s: usize) -> usize {
        d.v[s] * d.v[1 - s] * d.kk(s)
    }

    /// `tm` the mixed doubles with pair spin `s`.
    pub fn new(d: &Dims, s: usize, range: Range<usize>, source: &SlabSource, tm: &Array4<f64>) -> Self {
        let u = 1 - s;
        let (os, ou, vs, vu, kk_s) = (d.o[s], d.o[u], d.v[s], d.v[u], d.kk(s));
        let o_len = Self::doubles_per_orbital(d, s);
        let tm = tm.as_slice().expect("standard layout");
        let start = range.start;
        let mut o_ops = vec![0.0; range.len() * o_len];
        // (KC|eb) as [(K,C), (e,b)]
        let slab = source.slab(d, u, s, &range);
        let slab = slab.as_slice().expect("standard layout");
        o_ops.par_chunks_mut(kk_s.max(1)).enumerate().for_each(|(index, out)| {
            let (local, b, c) = (index / (vs * vu), (index / vu) % vs, index % vu);
            let k = start + local;
            let kc = row(slab, vs * vs, local * vu + c);
            for e in 0..vs {
                out[e] = kc[e * vs + b];
            }
            for m in 0..os {
                out[vs + m] = -tm[((m * ou + k) * vs + b) * vu + c];
            }
        });
        Self { range, o_len, o_ops }
    }

    pub fn o_op(&self, k: usize) -> &[f64] {
        let local = k - self.range.start;
        &self.o_ops[local * self.o_len..(local + 1) * self.o_len]
    }
}
