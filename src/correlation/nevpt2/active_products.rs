//! Active-space density matrices for SC-NEVPT2, from one CI vector.
//!
//! Plain operator products, spin-summed, in the index order the working
//! equations use:
//!
//! ```text
//! gamma[p,q]         = <E_pq>
//! t2[p,q,r,s]        = <E_pq E_rs>        = (E_qp Psi) . (E_rs Psi)
//! t3[p,q,r,s,t,u]    = <E_pq E_rs E_tu>   = (E_qp Psi) . (E_rs E_tu Psi)
//! ```
//!
//! and from them the normal-ordered densities
//!
//! ```text
//! gam  = t2 - d_qr gamma_ps                                          <a+p a+r a_s a_q>
//! gam3 = t3 - d_qr gam_ps,tu - d_qt gam_pu,rs - d_st gam_pq,ru - d_qr d_st gamma_pu
//! ```
//!
//! and the hole densities, through `E~_pq = 2 d_pq - E_qp` and the same
//! reduction formulas:
//!
//! ```text
//! r1t[p,q]            = 2 d_pq - gamma_qp
//! gam~[p,q,r,s]       = <E~_pq E~_rs> - d_qr r1t_ps
//! gam3~               = <E~ E~ E~> - (the gam3 terms with ~)
//! r2t[x,y,u,v] = gam~[x,u,y,v],   r3t[x,y,z,u,v,w] = gam3~[x,u,y,v,z,w]
//! ```
//!
//! `t3` is assembled one `(t,u)` slice at a time: `E_tu Psi` once, then
//! `E_rs` of it for every `(r,s)` and one GEMM against the `E_qp Psi` block,
//! so no `n^4 x N_det` intermediate is ever stored. No 4-body quantity is
//! built at all; the two classes that would need one use explicit
//! (N+-1)-electron vectors instead ([`super::class_single_external`]).

use anyhow::{ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::correlation::casscf::strings::ExcitationTable;
use crate::numeric::tensor_contractions::row_major_matrix_product_right_transposed;

/// `E_pq c`, both spin channels, through the per-pair excitation lists.
pub(crate) fn apply_excitation(
    vector: &[f64],
    alpha: &ExcitationTable,
    beta: &ExcitationTable,
    p: usize,
    q: usize,
    out: &mut [f64],
) {
    let n_beta = beta.len();
    out.iter_mut().for_each(|value| *value = 0.0);
    for &(from, to, phase) in alpha.pair(p, q) {
        let (from, to, phase) = (from as usize * n_beta, to as usize * n_beta, phase as f64);
        for b in 0..n_beta {
            out[to + b] += phase * vector[from + b];
        }
    }
    for &(from, to, phase) in beta.pair(p, q) {
        let (from, to, phase) = (from as usize, to as usize, phase as f64);
        for a in 0..alpha.len() {
            out[a * n_beta + to] += phase * vector[a * n_beta + from];
        }
    }
}

/// Seconds per stage of [`ActiveTensors::build`]; the apply and GEMM times
/// are summed over threads, the others are wall time.
#[derive(Debug, Clone, Copy, Default)]
pub struct DensityTimings {
    pub single_excitations: f64,
    pub double_excitations_thread_sum: f64,
    pub gemm_thread_sum: f64,
    pub assembly: f64,
    pub derived_densities: f64,
}

pub struct ActiveTensors {
    pub timings: DensityTimings,
    pub n: usize,
    /// `<bra|ket>`: 1 for a state's own densities, 0 between different roots
    /// ([`super::active_transition`]). The pure-delta terms of the hole
    /// densities carry it.
    pub overlap: f64,
    pub gamma: Vec<f64>,
    pub t2: Vec<f64>,
    pub t3: Vec<f64>,
    pub gam: Vec<f64>,
    pub gam3: Vec<f64>,
    pub r1t: Vec<f64>,
    pub r2t: Vec<f64>,
    pub r3t: Vec<f64>,
    /// `r2p[a,b,c,d] = gam[a,c,b,d]`.
    pub r2p: Vec<f64>,
}

impl ActiveTensors {
    #[inline]
    pub fn i2(&self, a: usize, b: usize) -> usize {
        a * self.n + b
    }
    #[inline]
    pub fn i4(&self, a: usize, b: usize, c: usize, d: usize) -> usize {
        ((a * self.n + b) * self.n + c) * self.n + d
    }
    #[inline]
    pub fn i6(&self, a: usize, b: usize, c: usize, d: usize, e: usize, f: usize) -> usize {
        ((((a * self.n + b) * self.n + c) * self.n + d) * self.n + e) * self.n + f
    }

    /// `low_memory` selects [`super::active_products_blocked`] (determinant
    /// blocks, nothing full-length but `Psi`); otherwise the full `E_pq Psi`
    /// build below.
    pub fn build(
        psi: &[f64],
        n: usize,
        n_alpha: usize,
        n_beta: usize,
        max_memory_mb: usize,
        low_memory: bool,
    ) -> Result<Self> {
        let alpha = ExcitationTable::build(n, n_alpha)?;
        let beta = ExcitationTable::build(n, n_beta)?;
        let n_det = alpha.len() * beta.len();
        ensure!(psi.len() == n_det, "CI vector does not match the ({n_alpha},{n_beta}) space");
        let n2 = n * n;

        let mut timings = DensityTimings::default();
        let n4 = n2 * n2;
        // Only rows with rs <= tu are computed; the rest follow from the
        // commutator [E_rs, E_tu] = d_st E_ru - d_ru E_ts (PySCF does the same):
        // <E_pq E_rs E_tu> = <E_pq E_tu E_rs> + d_st <E_pq E_ru> - d_ru <E_pq E_ts>.
        let rows: Vec<(usize, usize)> = (0..n2).flat_map(|tu| (0..=tu).map(move |rs| (tu, rs))).collect();
        let (gamma, t2, blocks) = if low_memory {
            let stage = std::time::Instant::now();
            let products = super::active_products_blocked::blocked_products(psi, &alpha, &beta, n, &rows)?;
            timings.single_excitations = stage.elapsed().as_secs_f64();
            let mut t2 = vec![0.0; n4];
            for p in 0..n {
                for q in 0..n {
                    for r in 0..n {
                        for s in 0..n {
                            t2[((p * n + q) * n + r) * n + s] = products.overlap[(q * n + p) * n2 + r * n + s];
                        }
                    }
                }
            }
            let blocks = vec![(0, products.upper, products.gather_thread_sum, products.gemm_thread_sum)];
            (products.gamma, t2, blocks)
        } else {
            let stage = std::time::Instant::now();
            // e1[(p,q), :] = E_pq Psi
            let mut e1 = Array2::<f64>::zeros((n2, n_det));
            for p in 0..n {
                for q in 0..n {
                    let mut out = vec![0.0; n_det];
                    apply_excitation(psi, &alpha, &beta, p, q, &mut out);
                    e1.row_mut(p * n + q).assign(&ndarray::ArrayView1::from(&out));
                }
            }
            timings.single_excitations = stage.elapsed().as_secs_f64();
            let psi_view = ndarray::ArrayView1::from(psi);
            let mut gamma = vec![0.0; n2];
            for pq in 0..n2 {
                gamma[pq] = e1.row(pq).dot(&psi_view);
            }
            // overlap[(a,b),(c,d)] = (E_ab Psi).(E_cd Psi); t2[p,q,r,s] = overlap[(q,p),(r,s)]
            // Direct OpenBLAS dgemm: ndarray's `.dot` is the pure-Rust
            // matrixmultiply crate here (~5 GFLOP/s per core on these shapes).
            let e1_flat = e1.as_slice().expect("e1 is contiguous");
            let mut overlap_flat = vec![0.0; n2 * n2];
            row_major_matrix_product_right_transposed(n2, n_det, n2, e1_flat, e1_flat, &mut overlap_flat);
            let overlap = Array2::from_shape_vec((n2, n2), overlap_flat)?;
            let mut t2 = vec![0.0; n2 * n2];
            for p in 0..n {
                for q in 0..n {
                    for r in 0..n {
                        for s in 0..n {
                            t2[((p * n + q) * n + r) * n + s] = overlap[(q * n + p, r * n + s)];
                        }
                    }
                }
            }
            // t3 from the double excitations W[(r,s,t,u)] = E_rs E_tu Psi, taken in
            // row chunks over the flattened (t,u,r,s) index, one GEMM against e1
            // per chunk: m = e1 W_chunk^T. A chunk may span several (t,u), so e1
            // is re-read n^4/chunk times rather than n^2 times -- with one (t,u)
            // per task the GEMM was memory-bound. The chunk is as large as the
            // memory budget allows while leaving at least four tasks per thread.
            let threads = rayon::current_num_threads().max(1);
            let n4 = n2 * n2;
            let e1_bytes = n2 * n_det * 8;
            let budget = (max_memory_mb * 1024 * 1024).saturating_sub(e1_bytes);
            let by_memory = (budget / (threads * n_det * 8).max(1)).max(16);
            let by_balance = (n4 / (4 * threads)).max(16);
            // Only rows with rs <= tu are computed; the rest follow from the
            // commutator [E_rs, E_tu] = d_st E_ru - d_ru E_ts (PySCF does the same):
            // <E_pq E_rs E_tu> = <E_pq E_tu E_rs> + d_st <E_pq E_ru> - d_ru <E_pq E_ts>.
            let n_rows = rows.len();
            let chunk = by_memory.min(by_balance / 2).max(16).min(n_rows);
            // Each task calls GEMM; pin BLAS to one thread so the Rayon workers do
            // not each start a BLAS thread pool on the same cores.
            let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
            let blocks: Vec<(usize, Vec<f64>, f64, f64)> = (0..n_rows)
                .step_by(chunk)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|start| {
                    let apply_start = std::time::Instant::now();
                    let end = (start + chunk).min(n_rows);
                    let width = end - start;
                    let mut z = vec![0.0; width * n_det];
                    for (k, row) in z.chunks_mut(n_det).enumerate() {
                        let (tu, rs) = rows[start + k];
                        let source = e1.row(tu);
                        let source = source.as_slice().expect("e1 rows are contiguous");
                        apply_excitation(source, &alpha, &beta, rs / n, rs % n, row);
                    }
                    let apply_seconds = apply_start.elapsed().as_secs_f64();
                    let gemm_start = std::time::Instant::now();
                    let mut m = vec![0.0; n2 * width];
                    row_major_matrix_product_right_transposed(n2, n_det, width, e1_flat, &z, &mut m);
                    (start, m, apply_seconds, gemm_start.elapsed().as_secs_f64())
                })
                .collect();
            (gamma, t2, blocks)
        };
        let assembly_start = std::time::Instant::now();
        let mut t3 = vec![0.0; n4 * n2];
        for (start, m, apply_seconds, gemm_seconds) in blocks {
            timings.double_excitations_thread_sum += apply_seconds;
            timings.gemm_thread_sum += gemm_seconds;
            let width = m.len() / n2;
            for k in 0..width {
                let (tu, rs) = rows[start + k];
                for p in 0..n {
                    for q in 0..n {
                        // t3[p,q,r,s,t,u] = (E_qp Psi).(E_rs E_tu Psi)
                        t3[((p * n + q) * n2 + rs) * n2 + tu] = m[(q * n + p) * width + k];
                    }
                }
            }
        }
        // Complete rs > tu from the computed rs < tu entries.
        let t2_ref = &t2;
        for tu in 0..n2 {
            let (t, u) = (tu / n, tu % n);
            for rs in (tu + 1)..n2 {
                let (r, s_) = (rs / n, rs % n);
                for p in 0..n {
                    for q in 0..n {
                        let pq = (p * n + q) * n2;
                        let mut value = t3[(pq + tu) * n2 + rs];
                        if s_ == t {
                            value += t2_ref[((p * n + q) * n + r) * n + u];
                        }
                        if r == u {
                            value -= t2_ref[((p * n + q) * n + t) * n + s_];
                        }
                        t3[(pq + rs) * n2 + tu] = value;
                    }
                }
            }
        }
        timings.assembly = assembly_start.elapsed().as_secs_f64();
        let mut tensors = Self {
            timings,
            n,
            overlap: 1.0,
            gamma,
            t2,
            t3,
            gam: vec![0.0; n4],
            gam3: vec![0.0; n4 * n2],
            r1t: vec![0.0; n2],
            r2t: vec![0.0; n4],
            r3t: vec![0.0; n4 * n2],
            r2p: vec![0.0; n4],
        };
        let derive_start = std::time::Instant::now();
        let gam_t = tensors.derive_two_body();
        tensors.derive_three_body(&gam_t);
        tensors.timings.derived_densities = derive_start.elapsed().as_secs_f64();
        Ok(tensors)
    }

    /// `gam`, `r2p`, `r1t`, `r2t` from `gamma` and `t2`; returns `gam~` for
    /// [`Self::derive_three_body`]. Pure-delta terms carry `self.overlap`.
    pub(crate) fn derive_two_body(&mut self) -> Vec<f64> {
        let n = self.n;
        let overlap = self.overlap;
        let d = |a: usize, b: usize| if a == b { 1.0 } else { 0.0 };
        // Normal-ordered 2-body.
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let value = self.t2[self.i4(p, q, r, s)] - d(q, r) * self.gamma[self.i2(p, s)];
                        let index = self.i4(p, q, r, s);
                        self.gam[index] = value;
                    }
                }
            }
        }
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    for e in 0..n {
                        let index = self.i4(a, b, c, e);
                        self.r2p[index] = self.gam[self.i4(a, c, b, e)];
                    }
                }
            }
        }
        // Hole densities.
        for p in 0..n {
            for q in 0..n {
                let index = self.i2(p, q);
                self.r1t[index] = 2.0 * d(p, q) * overlap - self.gamma[self.i2(q, p)];
            }
        }
        // <E~_pq E~_rs> and gam~.
        let mut gam_t = vec![0.0; n * n * n * n];
        let ee_t = |s: &Self, p: usize, q: usize, r: usize, t: usize| -> f64 {
            4.0 * d(p, q) * d(r, t) * overlap - 2.0 * d(p, q) * s.gamma[s.i2(t, r)] - 2.0 * d(r, t) * s.gamma[s.i2(q, p)]
                + s.t2[s.i4(q, p, t, r)]
        };
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        gam_t[self.i4(p, q, r, s)] = ee_t(self, p, q, r, s) - d(q, r) * self.r1t[self.i2(p, s)];
                    }
                }
            }
        }
        for x in 0..n {
            for y in 0..n {
                for u in 0..n {
                    for v in 0..n {
                        let index = self.i4(x, y, u, v);
                        self.r2t[index] = gam_t[self.i4(x, u, y, v)];
                    }
                }
            }
        }
        gam_t
    }

    /// `gam3` and `r3t` from `t3`, `gam` and `gam~` (one state only).
    pub(crate) fn derive_three_body(&mut self, gam_t: &[f64]) {
        let n = self.n;
        let d = |a: usize, b: usize| if a == b { 1.0 } else { 0.0 };
        // Normal-ordered 3-body.
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        for t in 0..n {
                            for u in 0..n {
                                let value = self.t3[self.i6(p, q, r, s, t, u)]
                                    - d(q, r) * self.gam[self.i4(p, s, t, u)]
                                    - d(q, t) * self.gam[self.i4(p, u, r, s)]
                                    - d(s, t) * self.gam[self.i4(p, q, r, u)]
                                    - d(q, r) * d(s, t) * self.gamma[self.i2(p, u)];
                                let index = self.i6(p, q, r, s, t, u);
                                self.gam3[index] = value;
                            }
                        }
                    }
                }
            }
        }
        // <E~_pq E~_rs E~_tu> and gam3~.
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        for t in 0..n {
                            for u in 0..n {
                                let eee = 8.0 * d(p, q) * d(r, s) * d(t, u)
                                    - 4.0 * d(p, q) * d(r, s) * self.gamma[self.i2(u, t)]
                                    - 4.0 * d(p, q) * d(t, u) * self.gamma[self.i2(s, r)]
                                    - 4.0 * d(r, s) * d(t, u) * self.gamma[self.i2(q, p)]
                                    + 2.0 * d(p, q) * self.t2[self.i4(s, r, u, t)]
                                    + 2.0 * d(r, s) * self.t2[self.i4(q, p, u, t)]
                                    + 2.0 * d(t, u) * self.t2[self.i4(q, p, s, r)]
                                    - self.t3[self.i6(q, p, s, r, u, t)];
                                let value = eee
                                    - d(q, r) * gam_t[self.i4(p, s, t, u)]
                                    - d(q, t) * gam_t[self.i4(p, u, r, s)]
                                    - d(s, t) * gam_t[self.i4(p, q, r, u)]
                                    - d(q, r) * d(s, t) * self.r1t[self.i2(p, u)];
                                // r3t[x,y,z,u,v,w] = gam3~[x,u,y,v,z,w]: p=x,q=u,r=y,s=v,t=z,u=w
                                let index = self.i6(p, r, t, q, s, u);
                                self.r3t[index] = value;
                            }
                        }
                    }
                }
            }
        }
    }
}
