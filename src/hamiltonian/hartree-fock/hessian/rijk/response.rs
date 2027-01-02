//! CPHF and CPKS with exactly the same RI-JK interaction as the SCF.
//! Only the whitened packed AO factors survive the explicit-derivative
//! stage. Dense response projects small batches onto MO blocks. Large
//! response spaces can apply the signed AO kernel without four-centre ERIs.

use super::{pair, Reference};
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};
use anyhow::Result;
use ndarray::{Array2, ArrayView1};
use rayon::prelude::*;

/// Rows are unique AO pairs, columns run over retained metric directions.
pub(crate) struct Fitted {
    pub factors: Array2<f64>,
    /// Full-range exchange weight. Coulomb always uses unit weight.
    pub fraction: f64,
    /// Signed exchange weight and independently whitened erf or erfc
    /// factors. These factors never enter the direct response.
    pub screened: Option<(f64, Array2<f64>)>,
}

impl Fitted {
    /// Include the retained tensor in the response solver memory plan.
    pub fn bytes(&self) -> usize {
        let screened = self.screened.as_ref().map_or(0, |(_, b)| b.len());
        (self.factors.len() + screened) * std::mem::size_of::<f64>()
    }

    /// Apply J(sum_s dD_s)-a_x K(dD_s)/w to arbitrary symmetric signed
    /// perturbations. Pure functionals require just two packed products.
    /// Extra exchange workers may only use unreserved bytes. One AO
    /// contribution per spin and a bounded set of products per worker
    /// suffice, independent of the number of auxiliary functions.
    pub fn response(&self, p: &[Array2<f64>], available: usize) -> Result<Vec<Array2<f64>>> {
        let l = LinAlg::new(Backend::Auto)?;
        let n = p[0].nrows();
        let mut d = Array2::zeros((1, pair(n, 0)));
        for i in 0..n {
            for j in 0..=i {
                let v = p.iter().map(|s| s[(i, j)]).sum::<f64>();
                d[(0, pair(i, j))] = if i == j { v } else { 2. * v };
            }
        }
        let j = l.matmul_views(l.matmul(&d, &self.factors).view(), self.factors.t());
        let mut out = vec![unpack(n, j.row(0)); p.len()];
        let full = std::iter::once((self.fraction, &self.factors));
        for (fraction, factors) in full.chain(self.screened.iter().map(|(w, b)| (*w, b))) {
            if fraction == 0. {
                continue;
            }
            let weight = if p.len() == 1 {
                -0.5 * fraction
            } else {
                -fraction
            };
            let count = factors.ncols();
            let worker_bytes = (6 + p.len()) * n * n * 8;
            let workers = rayon::current_num_threads()
                .min(count)
                .min(available / worker_bytes.max(1));
            let accumulate = |cols: std::ops::Range<usize>, dest: &mut [Array2<f64>]| {
                for q in cols {
                    let b = unpack(n, factors.column(q));
                    for (g, s) in dest.iter_mut().zip(p) {
                        let k = l.matmul(&l.matmul(&b, s), &b);
                        g.scaled_add(weight, &k);
                    }
                }
            };
            if workers < 2 || n < 80 {
                accumulate(0..count, &mut out);
                continue;
            }
            // Disjoint metric directions give independent B_q D B_q
            // products. Merge contiguous ranges in a deterministic order.
            let _guard = SingleThreadedBlas::acquire();
            let blocks: Vec<_> = (0..workers)
                .into_par_iter()
                .map(|w| {
                    let mut local = vec![Array2::zeros((n, n)); p.len()];
                    accumulate(w * count / workers..(w + 1) * count / workers, &mut local);
                    local
                })
                .collect();
            for block in blocks {
                for (g, k) in out.iter_mut().zip(block) {
                    *g += &k;
                }
            }
        }
        Ok(out)
    }

    /// Build the direct block 2 w (ai|bj) in independent rotation order.
    /// Each same-spin exchange block subtracts a_x[(aj|bi)+(ab|ij)].
    /// Accumulation by metric panels bounds the extra workspace by O(n²)
    /// in addition to the orbital Hessian. No AO four-index array is made.
    pub fn dense(&self, r: &Reference, a: &mut Array2<f64>) {
        Self::add_component(r, &self.factors, self.fraction, true, a);
        if let Some((weight, factors)) = &self.screened {
            Self::add_component(r, factors, *weight, false, a);
        }
    }

    /// Project a single radial interaction into the orbital Hessian. Mixing
    /// is linear in fitted ERIs, so there are no cross-products between
    /// the factors for different radial kernels or different metric ranks.
    fn add_component(
        r: &Reference,
        factors: &Array2<f64>,
        fraction: f64,
        include_j: bool,
        a: &mut Array2<f64>,
    ) {
        let n = r.nao();
        let l = &r.l;
        const PANEL: usize = 8;
        for start in (0..factors.ncols()).step_by(PANEL) {
            let count = PANEL.min(factors.ncols() - start);
            let mut direct = Array2::zeros((r.nrot, count));
            for s in &r.spins {
                if s.map.is_empty() {
                    continue;
                }
                let (v, o) = s.map.dim();
                let mut oo = Array2::zeros((o * o, count));
                let mut vv = Array2::zeros((v * v, count));
                let mut vo = Array2::zeros((v * o, count));
                for k in 0..count {
                    let b = unpack(n, factors.column(start + k));
                    let right = l.matmul_views(b.view(), s.occupied());
                    let half = l.matmul_views(s.c.t(), right.view());
                    for ((b, i), &idx) in s.map.indexed_iter() {
                        let element = half[(b + o, i)];
                        direct[(idx, k)] += element;
                        vo[(b * o + i, k)] = element;
                    }
                    if fraction != 0. {
                        let virt = l.matmul_views(
                            s.virtuals().t(),
                            l.matmul_views(b.view(), s.virtuals()).view(),
                        );
                        for i in 0..o {
                            for j in 0..o {
                                oo[(i * o + j, k)] = half[(i, j)]
                            }
                        }
                        for i in 0..v {
                            for j in 0..v {
                                vv[(i * v + j, k)] = virt[(i, j)]
                            }
                        }
                    }
                }
                if fraction != 0. {
                    let perm = l.matmul_views(vo.view(), vo.t());
                    let cross = l.matmul_views(vv.view(), oo.t());
                    for ((b, i), &p) in s.map.indexed_iter() {
                        for ((c, j), &q) in s.map.indexed_iter() {
                            a[(p, q)] -= fraction
                                * (perm[(b * o + j, c * o + i)] + cross[(b * v + c, i * o + j)]);
                        }
                    }
                }
            }
            if include_j {
                a.scaled_add(2. * r.weight(), &l.matmul_views(direct.view(), direct.t()));
            }
        }
    }
}

/// Expand a unique AO triangle. Coulomb projection, not unpacking, carries
/// the off-diagonal factor of two.
pub(super) fn unpack(n: usize, row: ArrayView1<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| row[pair(i, j)])
}
