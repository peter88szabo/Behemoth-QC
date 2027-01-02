//! First derivative of a fitted PT2 Lagrangian in occupied-orbital panels.
//!
//! The conventions agree with amplitudes.rs. C = (ia|Q) L^{-T} in a
//! full-rank Coulomb metric V = L L^T. A rank-reduced fit uses its own
//! retained square root. In both cases G = C C^T in hartree. For fixed
//! occupied orbital j a worker forms just the columns (jb) of G, T and H.
//! No four-index array survives that task. The densities are dimensionless
//! and the derivatives are for a fixed choice of occupied and virtual spaces.
//!
//! The stationary contraction is the same one as in the fitted MP2
//! gradient of Hättig, Hellweg and Köhn, PCCP 8, 1159 (2006),
//! doi:10.1039/B515355G. The spin factors also cover signed double hybrids.

use super::super::{sym, Mat, Model, Spin};
use crate::numeric::{blas_threads::SingleThreadedBlas, tensor_contractions::row_major_gemm};
use anyhow::{ensure, Result};
use rayon::prelude::*;

/// Energy components in hartree, unrelaxed MO densities and Z = 2 H U,
/// where U is the metric solution in original or retained coordinates.
pub(super) struct Moments {
    pub os: f64,
    pub ss: f64,
    pub density: Vec<Mat>,
    pub z: Mat,
}

/// Only immutable orbital data cross the thread boundary. The containing
/// reference and XC model can own thread-local integral objects.
pub(super) struct Panels<'a> {
    spins: &'a [Spin],
    gaps: Vec<f64>,
    c: &'a Mat,
    os: f64,
    ss: f64,
}

/// Count two m by nv scratch matrices per simultaneous occupied task.
/// The metric, panel outputs and MO densities are charged separately by
/// the first-derivative planner. An empty channel never issues a task.
pub(super) fn scratch(spins: &[Spin]) -> u128 {
    let count = spins
        .iter()
        .filter(|s| s.nv > 0)
        .map(|s| s.active.len())
        .sum::<usize>();
    let cols = spins
        .iter()
        .filter(|s| s.len() > 0)
        .map(|s| s.nv)
        .max()
        .unwrap_or(0);
    let rows = spins.iter().map(Spin::len).sum::<usize>();
    2 * rows as u128 * cols as u128 * count.min(rayon::current_num_threads()) as u128
}

impl<'a> Panels<'a> {
    /// Build the positive virtual-minus-occupied gaps (hartree) in the
    /// exact active order of C. Reject the same intruder states as the
    /// unblocked stationary equations before entering any worker.
    pub fn new(spins: &'a [Spin], model: &Model, c: &'a Mat) -> Result<Self> {
        let mut gaps = Vec::with_capacity(c.nrows());
        for s in spins {
            for &i in &s.active {
                gaps.extend(s.eps[s.o..s.n].iter().map(|&e| e - s.eps[i]));
            }
        }
        ensure!(
            gaps.iter().all(|d| d.is_finite() && 2. * d > model.tol),
            "PT2 derivatives need a finite positive active gap and denominators above {:.3e} Eh",
            model.tol
        );
        ensure!(
            c.nrows() == gaps.len() && c.is_standard_layout(),
            "inconsistent fitted PT2 transition factors"
        );
        Ok(Self {
            spins,
            gaps,
            c,
            os: model.os,
            ss: model.ss,
        })
    }

    /// The order of the reduction is fixed by spin and occupied index.
    /// A wave holds at most one result per worker. No parallel BLAS team
    /// is started under the parallel loop.
    pub fn evaluate(&self, u: &Mat) -> Moments {
        assert_eq!(self.c.dim(), u.dim());
        let u = u.as_standard_layout();
        let _guard = SingleThreadedBlas::acquire();
        let mut z = Mat::zeros(u.dim());
        let mut density: Vec<_> = self.spins.iter().map(|s| Mat::zeros((s.n, s.n))).collect();
        let mut total = 0.;
        let mut os = 0.;
        for (k, s) in self.spins.iter().enumerate() {
            if s.len() == 0 {
                continue;
            }
            let n = s.active.len();
            let workers = rayon::current_num_threads();
            for start in (0..n).step_by(workers) {
                let panels: Vec<_> = (start..(start + workers).min(n))
                    .into_par_iter()
                    .map(|j| self.panel(k, s.start + j * s.nv, u.as_slice().unwrap()))
                    .collect();
                for (idx, part) in panels.into_iter().enumerate() {
                    let p = s.start + (start + idx) * s.nv;
                    z.slice_mut(ndarray::s![p..p + s.nv, ..]).assign(&part.z);
                    total += part.os + part.ss;
                    os += part.os;
                    for (dst, src) in density.iter_mut().zip(part.density) {
                        *dst += &src;
                    }
                }
            }
        }
        Moments {
            os,
            ss: total - os,
            density: density.iter().map(sym).collect(),
            z,
        }
    }

    /// Process all p=(i,a) and one group q=(j,b). The first product
    /// forms G_pq, then T_pq = -G_pq/(d_p+d_q). Overwrite G with H
    /// only after using its contribution to the ordered-pair energy.
    fn panel(&self, k: usize, q: usize, u: &[f64]) -> Moments {
        let (m, r) = self.c.dim();
        let w = self.spins[k].nv;
        let c = self.c.as_slice().unwrap();
        let mut h = vec![0.; m * w];
        row_major_gemm(
            false,
            true,
            m,
            w,
            r,
            1.,
            c,
            r,
            &c[q * r..],
            r,
            0.,
            &mut h,
            w,
        );
        let mut t = vec![0.; m * w];
        for (p, (src, dst)) in h.chunks_exact(w).zip(t.chunks_exact_mut(w)).enumerate() {
            let dp = self.gaps[p];
            for ((x, &g), &dq) in dst.iter_mut().zip(src).zip(&self.gaps[q..q + w]) {
                *x = -g / (dp + dq);
            }
        }
        let restricted = self.spins.len() == 1;
        let mut os = 0.;
        let mut total = 0.;
        let mut density = Vec::with_capacity(self.spins.len());
        for (l, s) in self.spins.iter().enumerate() {
            let mut d = Mat::zeros((s.n, s.n));
            if s.len() > 0 {
                let range = s.start * w..(s.start + s.len()) * w;
                let hs = &mut h[range.clone()];
                let ts = &t[range];
                let width = s.nv * w;
                // Within an equal-spin tile P_ab is the transpose of
                // the virtual square. Unequal spins have no exchange.
                // Count alpha-beta once in the OS diagnostic, while the
                // total uses both orders with its usual factor one half.
                for (g, tile) in hs.chunks_exact_mut(width).zip(ts.chunks_exact(width)) {
                    let mut e = 0.;
                    let mut opposite = 0.;
                    if l == k {
                        let os_scale = if restricted { self.os } else { 0. };
                        let mult = if restricted { 2. } else { 1. };
                        for a in 0..w {
                            for b in 0..w {
                                let ab = a * w + b;
                                let val = mult
                                    * (os_scale * tile[ab]
                                        + self.ss * (tile[ab] - tile[b * w + a]));
                                e += val * g[ab];
                                opposite += tile[ab] * g[ab];
                                g[ab] = val;
                            }
                        }
                    } else {
                        for (x, &tval) in g.iter_mut().zip(tile) {
                            let val = self.os * tval;
                            opposite += tval * *x;
                            e += val * *x;
                            *x = val;
                        }
                    }
                    total += 0.5 * e;
                    if restricted || (l == 0 && k == 1) {
                        os += self.os * opposite;
                    }
                }
                partial_traces(s, w, hs, ts, &mut d);
            }
            density.push(d);
        }
        // H is symmetric under (ia) <-> (jb). The transpose product
        // writes the entire disjoint (jb) row range of Z in one GEMM.
        let mut z = Mat::zeros((w, r));
        row_major_gemm(
            true,
            false,
            w,
            r,
            m,
            2.,
            &h,
            w,
            u,
            r,
            0.,
            z.as_slice_mut().unwrap(),
            r,
        );
        Moments {
            os,
            ss: total - os,
            density,
            z,
        }
    }
}

/// For fixed j trace over b and the other shared orbital. The occupied
/// block enters the gap with a minus sign. Scatter to the actual MO
/// indices so non-contiguous frozen shells stay empty. The virtual sum
/// updates the output submatrix directly with its original leading dimension.
fn partial_traces(s: &Spin, w: usize, h: &[f64], t: &[f64], d: &mut Mat) {
    let width = s.nv * w;
    let n = s.active.len();
    let mut occ = vec![0.; n * n];
    row_major_gemm(
        false, true, n, n, width, -1., h, width, t, width, 0., &mut occ, n,
    );
    for (i, &oi) in s.active.iter().enumerate() {
        for (j, &oj) in s.active.iter().enumerate() {
            d[(oi, oj)] = occ[i * n + j];
        }
    }
    let vv = &mut d.as_slice_mut().unwrap()[s.o * s.n + s.o..];
    for (a, b) in h.chunks_exact(width).zip(t.chunks_exact(width)) {
        row_major_gemm(false, true, s.nv, s.nv, w, 1., a, w, b, w, 1., vv, s.n);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{amplitudes::Doubles, Model};
    use super::*;

    /// Compare panel sums, all density elements, and the factor adjoint to
    /// the dense ordered-pair Lagrangian used for analytical Hessians. The
    /// second UHF channel has a distinct virtual dimension and a different
    /// core. This also covers a channel with no active occupied orbitals.
    #[test]
    fn fitted_panels_match_dense_for_spin_weights_and_noncontiguous_cores() -> Result<()> {
        let spin = |start, o, nv, active: Vec<usize>| Spin {
            n: o + nv,
            o,
            nv,
            start,
            eps: (0..o + nv).map(|p| -1.5 + 0.27 * p as f64).collect(),
            frozen: (0..o).filter(|i| !active.contains(i)).collect(),
            active,
        };
        for spins in [
            vec![spin(0, 4, 3, vec![1, 3])],
            vec![spin(0, 4, 3, vec![1, 3]), spin(6, 3, 4, vec![0, 2])],
            vec![spin(0, 3, 4, vec![]), spin(0, 4, 3, vec![0, 1, 2])],
        ] {
            let m = spins.iter().map(Spin::len).sum();
            let c = Mat::from_shape_fn((m, 5), |(i, j)| {
                (((i * 41 + j * 17 + 2) % 53) as f64 - 24.) / 180.
            });
            let v = Mat::from_shape_fn((m, 5), |(i, j)| {
                (((i * 19 + j * 59 + 8) % 29) as f64 - 17.) / 66.
            });
            let g = c.dot(&c.t());
            for (os, ss) in [(1., 1.), (0.27, 0.27), (0.7, 0.), (0.47, -0.21), (0., 0.9)] {
                let model = Model {
                    os,
                    ss,
                    ax: 0.5,
                    range: None,
                    tol: 1e-10,
                    memory: 4096,
                    frozen: spins.iter().map(|s| s.frozen.clone()).collect(),
                    auxiliary: None,
                    xc: None,
                };
                let full = Doubles::new(&spins, &model, &g)?;
                let batches = Panels::new(&spins, &model, &c)?;
                let parts = batches.evaluate(&v);
                let test =
                    |x: f64, y: f64| assert!((x - y).abs() < 2e-13, "{x} vs {y}, os {os}, ss {ss}");
                test(parts.os, full.os);
                test(parts.ss, full.ss);
                let z = full.h.dot(&v) * 2.;
                for (i, &x) in z.indexed_iter() {
                    test(x, parts.z[i]);
                }
                for (s, d) in spins.iter().zip(&parts.density) {
                    let mut expect = Mat::zeros(d.dim());
                    for (i, &oi) in s.active.iter().enumerate() {
                        let p = s.start + i * s.nv;
                        for a in 0..s.nv {
                            for (j, &oj) in s.active.iter().enumerate() {
                                expect[(oi, oj)] -=
                                    full.h.row(p + a).dot(&full.t.row(s.start + j * s.nv + a));
                            }
                            for b in 0..s.nv {
                                expect[(s.o + a, s.o + b)] +=
                                    full.h.row(p + a).dot(&full.t.row(p + b));
                            }
                        }
                    }
                    for (i, &x) in sym(&expect).indexed_iter() {
                        test(x, d[i]);
                    }
                }
            }
        }
        Ok(())
    }
}
