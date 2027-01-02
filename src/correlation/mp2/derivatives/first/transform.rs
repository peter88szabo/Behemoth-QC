//! Implicit occupied-virtual transition products for the PT2 gradient.
//!
//! M maps (spin,i,a) to an unordered AO pair. Do not materialize M.
//! Expanding one symmetric potential B and evaluating C_o^t B C_v
//! costs O(n^3) per potential rather than multiplying by a flattened
//! O(n^4) table. In all three operations the original AO basis (spherical
//! or Cartesian) and the original active occupied indices are preserved.

use super::super::{pairs::pair, Mat, Reference, Spin};
use crate::numeric::{blas_threads::SingleThreadedBlas, linalg::LinAlg};
use ndarray::{s, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

/// Selected columns in the same order as in the doubles amplitudes.
/// Even frozen occupied columns contribute to the final C^t projection.
struct Channel<'a> {
    space: &'a Spin,
    all: &'a Mat,
    occupied: Mat,
    virtuals: Mat,
}

/// Orbital and integral matrices are real. Spin channels share potentials
/// but have separate orbital coefficients and separate coefficient adjoints.
pub(in super::super) struct Transform<'a> {
    l: &'a LinAlg,
    channels: Vec<Channel<'a>>,
    n: usize,
    pub m: usize,
    pub p: usize,
}

impl<'a> Transform<'a> {
    /// Select only the correlated occupied orbitals, in canonical order.
    pub fn new(r: &'a Reference, spins: &'a [Spin]) -> Self {
        Self::with_leg(r, spins, None)
    }

    /// Use the optional coefficient variation on the uncontracted MO
    /// leg of an orbital adjoint. The final projection is always by C^t,
    /// including when the other leg carries C_X. The variation is in
    /// inverse bohr or inverse field units and has one matrix per spin.
    pub fn with_leg(r: &'a Reference, spins: &'a [Spin], leg: Option<&[Mat]>) -> Self {
        let n = r.nao();
        let channels = spins
            .iter()
            .zip(&r.spins)
            .enumerate()
            .map(|(k, (s, reference))| {
                let all = reference.c;
                let other = leg.map_or(all, |v| &v[k]);
                Channel {
                    space: s,
                    all,
                    occupied: other.select(Axis(1), &s.active),
                    virtuals: other.slice(s![.., s.o..]).to_owned(),
                }
            })
            .collect();
        Self {
            l: &r.l,
            channels,
            n,
            m: spins.iter().map(Spin::len).sum(),
            p: pair(n, 0),
        }
    }

    /// The input contains each unique integral once. Expanding it to both
    /// AO permutations supplies the two terms in M without any extra factor.
    fn expand(&self, get: impl Fn(usize) -> f64) -> Mat {
        let mut b = Mat::zeros((self.n, self.n));
        for i in 0..self.n {
            for j in 0..=i {
                let v = get(pair(i, j));
                b[(i, j)] = v;
                b[(j, i)] = v;
            }
        }
        b
    }

    /// Return a row for each of the k potentials (in Eh). The first index
    /// of get is the potential number, the second is the packed AO pair.
    pub fn forward(&self, k: usize, get: impl Fn(usize, usize) -> f64 + Sync) -> Mat {
        let mut t = Mat::zeros((k, self.m));
        let _guard = SingleThreadedBlas::acquire();
        t.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(q, mut row)| {
                let b = self.expand(|ij| get(q, ij));
                for c in &self.channels {
                    let s = c.space;
                    if s.len() == 0 {
                        continue;
                    }
                    let bc = self.l.matmul(&b, &c.occupied);
                    let block = self.l.matmul_views(bc.t(), c.virtuals.view());
                    for (dest, &v) in row.slice_mut(s![s.range()]).iter_mut().zip(block.iter()) {
                        *dest = v;
                    }
                }
            });
        t
    }

    /// Orbitals alone contribute δT_Q = δC_o^t B_Q C_v + C_o^t B_Q δC_v.
    /// Contract each packed auxiliary column in a separate worker. No
    /// (AO pair,occupied-virtual pair) derivative table is needed.
    pub fn orbital_change(&self, leg: &Self, b: &Mat) -> Mat {
        debug_assert_eq!(b.nrows(), self.p);
        let mut t = Mat::zeros((b.ncols(), self.m));
        let _guard = SingleThreadedBlas::acquire();
        t.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(q, mut row)| {
                let v = self.expand(|ij| b[(ij, q)]);
                for (c, dc) in self.channels.iter().zip(&leg.channels) {
                    let s = c.space;
                    if s.len() == 0 {
                        continue;
                    }
                    let mut block = self
                        .l
                        .matmul_views(self.l.matmul(&v, &dc.occupied).t(), c.virtuals.view());
                    block += &self
                        .l
                        .matmul_views(self.l.matmul(&v, &c.occupied).t(), dc.virtuals.view());
                    for (dest, &x) in row.slice_mut(s![s.range()]).iter_mut().zip(block.iter()) {
                        *dest = x;
                    }
                }
            });
        t.reversed_axes()
    }

    /// Apply M to one column z of transition weights. The two AO
    /// permutations enter the off-diagonal rows only. This is the exact
    /// adjoint of forward for the ordinary Euclidean packed-pair product.
    fn reverse(&self, z: ArrayView1<'_, f64>) -> Vec<f64> {
        let mut out = vec![0.; self.p];
        for c in &self.channels {
            let s = c.space;
            if s.len() == 0 {
                continue;
            }
            crate::correlation::ri_mp2::factors::add_packed_transition_column(
                self.l,
                &c.occupied,
                &c.virtuals,
                z.slice(s![s.range()]),
                &mut out,
            );
        }
        out
    }

    /// Back-transform columns of spin-weighted transition densities to
    /// unique AO pairs, for either the RI or exact ERI derivative.
    pub fn reverse_columns(&self, z: &Mat) -> Mat {
        let mut out = Mat::zeros((self.p, z.ncols()));
        let _guard = SingleThreadedBlas::acquire();
        out.axis_iter_mut(Axis(1))
            .into_par_iter()
            .enumerate()
            .for_each(|(q, mut col)| {
                let values = self.reverse(z.column(q));
                for (dest, v) in col.iter_mut().zip(values) {
                    *dest = v;
                }
            });
        out
    }

    /// Occupied and virtual coefficient adjoints of sum_q Z_q:C_o^t B_q C_v.
    /// For symmetric B these are B C_v Z^t and B C_o Z. The output is
    /// C^t times the AO adjoint in each spin channel, in hartree. Use a
    /// fixed sequence of thread-local partial sums for reproducibility.
    pub fn pullback(&self, b: &Mat, z: ArrayView2<'_, f64>, scale: f64) -> Vec<Mat> {
        debug_assert_eq!(b.dim(), (self.p, z.nrows()));
        debug_assert_eq!(z.ncols(), self.m);
        let workers = rayon::current_num_threads().min(z.nrows()).max(1);
        let _guard = SingleThreadedBlas::acquire();
        let local: Vec<_> = (0..workers)
            .into_par_iter()
            .map(|w| {
                let mut grad = vec![Mat::zeros((self.n, self.n)); self.channels.len()];
                for q in w * z.nrows() / workers..(w + 1) * z.nrows() / workers {
                    let v = self.expand(|ij| b[(ij, q)]);
                    for (c, g) in self.channels.iter().zip(&mut grad) {
                        let s = c.space;
                        if s.len() == 0 {
                            continue;
                        }
                        let mut weights = z
                            .slice(s![q, s.range()])
                            .to_owned()
                            .into_shape((s.active.len(), s.nv))
                            .unwrap();
                        weights *= scale;
                        let vo = self.l.matmul(&v, &c.occupied);
                        let vz = self.l.matmul_views(c.virtuals.view(), weights.t());
                        let go = self.l.matmul(&v, &vz);
                        for (i, &oi) in s.active.iter().enumerate() {
                            let mut col = g.column_mut(oi);
                            col += &go.column(i);
                        }
                        let mut gv = g.slice_mut(s![.., s.o..]);
                        gv += &self.l.matmul(&vo, &weights);
                    }
                }
                grad
            })
            .collect();
        self.channels
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let mut g = Mat::zeros((self.n, self.n));
                for block in &local {
                    g += &block[k];
                }
                self.l.matmul_views(c.all.t(), g.view())
            })
            .collect()
    }

    /// Build only the lower triangle of M H M^t. H has been made
    /// symmetric before this point. Off-diagonal pair-pair coefficients
    /// therefore occur twice per unique shell integral. The intermediate
    /// has p*m entries and is discarded before the nuclear contraction.
    pub fn cumulant(&self, h: Mat) -> Vec<f64> {
        let mh = self.reverse_columns(&h);
        drop(h);
        let mut result = vec![0.; pair(self.p, 0)];
        let mut rest = result.as_mut_slice();
        let mut chunks = Vec::new();
        for start in (0..self.p).step_by(64) {
            let end = (start + 64).min(self.p);
            let (block, tail) = rest.split_at_mut(pair(end, 0) - pair(start, 0));
            chunks.push((start, end, block));
            rest = tail;
        }
        let _guard = SingleThreadedBlas::acquire();
        chunks.into_par_iter().for_each(|(start, end, block)| {
            for i in start..end {
                let y = self.reverse(mh.row(i));
                let base = pair(i, 0) - pair(start, 0);
                for j in 0..i {
                    block[base + j] = 2. * y[j];
                }
                block[base + i] = y[i];
            }
        });
        result
    }
}
