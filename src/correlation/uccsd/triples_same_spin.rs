//! (T), the same-spin triples of one spin: occupied `i < j < k`, virtual
//! `a > b > c`.
//!
//! ```text
//! Z[a, (b>c)] = sum over (p; q,r) = (i; j,k), (j; k,i), (k; i,j) of A_qr[a,:] . S_p[(bc),:]
//!             = sum_e t_qr^ae <ep||bc> - sum_m t_pm^bc <ma||qr>
//! W_abc       = Z[a,bc] - Z[b,ac] + Z[c,ab]                          (P(a/bc) Z)
//! V_abc       = sum over cyclic (p; q,r) and (x; y,z) of t_p^x <qr||yz> + f_px t_qr^yz
//! E           = sum W (W + V) / D
//! ```
//!
//! Three `v x v(v-1)/2 x (v+o)` GEMMs per triple; the cyclic sums are the
//! antisymmetrisers `P(i/jk)`, `P(a/bc)` of the spin-orbital equations
//! applied to terms already antisymmetric in `q, r` and `b, c`. The triples
//! come in batches whose `S_p` are held (`triples.rs`). With `chunk > 0` the
//! three GEMMs run column block by column block of `Z`, each block of about
//! `chunk` doubles, so that the block stays in cache between them.

use std::time::Instant;

use ndarray::{Array2, Array4};
use rayon::prelude::*;

use super::triples_operands::{holding, pair, OccupiedBatch, SameSpinPairs};
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::tensor_contractions::row_major_gemm;

/// One spin's orbital energies, `f_ov`, singles and same-spin doubles.
pub(super) struct SpinData<'a> {
    pub o: usize,
    pub v: usize,
    /// Offset of this spin's `(i a)` rows in SC.
    pub off: usize,
    pub e_occ: Vec<f64>,
    pub e_vir: Vec<f64>,
    /// `f_ia`, `[o, v]`.
    pub fov: Array2<f64>,
    pub t1: &'a Array2<f64>,
    pub t2: &'a Array4<f64>,
}

impl SpinData<'_> {
    /// `<qr||yz> = (qy|rz) - (qz|ry)` as `[y, z]`, from `(ia|jb)` over SC.
    pub fn antisymmetrised(&self, coulomb: &Array2<f64>, q: usize, r: usize, out: &mut [f64]) {
        let (v, off) = (self.v, self.off);
        for y in 0..v {
            for z in 0..v {
                out[y * v + z] = coulomb[[off + q * v + y, off + r * v + z]] - coulomb[[off + q * v + z, off + r * v + y]];
            }
        }
    }

    pub fn t2_pair(&self, q: usize, r: usize) -> &[f64] {
        let n = self.v * self.v;
        let index = q * self.o + r;
        &self.t2.as_slice().expect("standard layout")[index * n..(index + 1) * n]
    }
}

/// The same-spin `E(T)` of `triples` (`i < j < k`, all held in `batches`)
/// and the seconds spent in GEMMs and in the energy step, summed over
/// workers.
pub(super) fn same_spin_triples(
    pairs: &SameSpinPairs,
    batches: &[&OccupiedBatch],
    triples: &[(usize, usize, usize)],
    d: &SpinData,
    coulomb: &Array2<f64>,
    chunk: usize,
) -> (f64, [f64; 2]) {
    let (v, kk) = (pairs.v, pairs.kk);
    let np = v * (v.max(1) - 1) / 2;
    if triples.is_empty() || v < 3 {
        return (0.0, [0.0; 2]);
    }
    let columns = if chunk == 0 { np } else { (chunk / v).clamp(1, np) };
    let s_op = |p: usize| holding(batches, p).s_op(p);
    let (t1, fov) = (d.t1.as_slice().expect("standard layout"), d.fov.as_slice().expect("standard layout"));
    let tri: Vec<usize> = (0..v).map(|b| pair(b, 0)).collect();

    let _single = SingleThreadedBlas::acquire();
    let parts: Vec<(f64, [f64; 2])> = triples
        .par_iter()
        .map_init(
            || (vec![0.0; v * np], vec![0.0; 3 * v * v]),
            |(z, kq), &(i, j, k)| {
                let clock = Instant::now();
                for n0 in (0..np).step_by(columns) {
                    let n = columns.min(np - n0);
                    for (t, &(p, q, r)) in [(i, j, k), (j, k, i), (k, i, j)].iter().enumerate() {
                        let beta = if t == 0 { 0.0 } else { 1.0 };
                        row_major_gemm(false, true, v, n, kk, 1.0, pairs.a_op(q, r), kk, &s_op(p)[n0 * kk..], kk, beta, &mut z[n0..], np);
                    }
                }
                let gemm = clock.elapsed().as_secs_f64();

                let clock = Instant::now();
                // The cyclic terms (p; q,r) of V: t1_p, f_p, <qr||..>, t_qr.
                let cyclic = [(i, j, k), (j, k, i), (k, i, j)];
                for (n, &(_, q, r)) in cyclic.iter().enumerate() {
                    d.antisymmetrised(coulomb, q, r, &mut kq[n * v * v..(n + 1) * v * v]);
                }
                let terms: [(&[f64], &[f64], &[f64], &[f64]); 3] = [0, 1, 2].map(|n| {
                    let (p, q, r) = cyclic[n];
                    (&t1[p * v..(p + 1) * v], &fov[p * v..(p + 1) * v], &kq[n * v * v..(n + 1) * v * v], d.t2_pair(q, r))
                });
                let e_ijk = d.e_occ[i] + d.e_occ[j] + d.e_occ[k];
                let mut energy = 0.0;
                for a in 2..v {
                    for b in 1..a {
                        let (row_a, row_b) = (&z[a * np + tri[b]..a * np + tri[b] + b], &z[b * np + tri[a]..b * np + tri[a] + b]);
                        let e_ab = e_ijk - d.e_vir[a] - d.e_vir[b];
                        for c in 0..b {
                            let w = row_a[c] - row_b[c] + z[c * np + tri[a] + b];
                            let mut disconnected = 0.0;
                            for &(t1p, fp, kqr, tqr) in &terms {
                                disconnected += t1p[a] * kqr[b * v + c] + t1p[b] * kqr[c * v + a] + t1p[c] * kqr[a * v + b]
                                    + fp[a] * tqr[b * v + c]
                                    + fp[b] * tqr[c * v + a]
                                    + fp[c] * tqr[a * v + b];
                            }
                            energy += w * (w + disconnected) / (e_ab - d.e_vir[c]);
                        }
                    }
                }
                (energy, [gemm, clock.elapsed().as_secs_f64()])
            },
        )
        .collect();
    parts.iter().fold((0.0, [0.0; 2]), |(sum, t), (e, p)| (sum + e, [t[0] + p[0], t[1] + p[1]]))
}
