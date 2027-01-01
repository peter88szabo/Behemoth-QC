//! AO prefactor derivatives at fixed density and local GGA or tau-meta-GGA potentials.
//!
//! For U=(phi,grad phi), define g(V,U)=V_rho phi/2+V_grad.grad phi.
//! U^T L(V) W = g(V,U) W_0 + U_0 g(V,W). Stack U, d_x U, d_y U,
//! d_z U along the AO index. One matrix multiplication and its transpose
//! then supply all nine first-times-first AO derivatives and all three
//! one-leg derivatives of each potential on a grid segment. No pointwise
//! AO-pair loop, gradient screening threshold or frozen-grid terms.
//! With tau, append the gradient to the right leg and V_tau grad phi/4
//! to the left leg. Symmetrizing restores V_tau grad phi.grad psi/2.
//! See the TDDFT Hessian derivation, moving-grid XC contraction.

use super::{scatter, Jet, LinAlg, Mat};
use ndarray::s;

/// Unweighted value panel and three quadrature-weighted semilocal panels for
/// v=e', a=e''P+e'''[Q,Q]/2 and t=e''Q. Only one grid batch is held.
pub(super) struct Panels {
    width: usize,
    value: Mat,
    half: [Mat; 3],
}

impl Panels {
    /// Each row index is (AO, value or one relative-coordinate derivative).
    /// Grid points are contiguous along the second axis for the BLAS call.
    pub(super) fn new<const N: usize>(n: usize, len: usize) -> Self {
        let width = if N == 5 { 4 } else { 1 };
        let len = len * width;
        Self {
            width,
            value: Mat::zeros((4 * n, len)),
            half: std::array::from_fn(|_| Mat::zeros((4 * n, len))),
        }
    }

    /// Store U and the three half-potentials, with just the scalar column
    /// on the right for GGA. N counts descriptors, not AO components.
    /// The nuclear sign for basis translation is applied only on scatter.
    #[inline]
    pub(super) fn set<const N: usize>(
        &mut self,
        i: usize,
        k: usize,
        p: usize,
        u: Jet,
        w: f64,
        coeff: &[[f64; N]; 3],
    ) {
        let row = 4 * i + k;
        let p = p * self.width;
        self.value[(row, p)] = u[0];
        if N == 5 {
            for k in 1..4 {
                self.value[(row, p + k)] = u[k];
            }
        }
        for (m, v) in self.half.iter_mut().zip(coeff) {
            m[(row, p)] = w * (0.5 * v[0] * u[0] + v[1] * u[1] + v[2] * u[2] + v[3] * u[3]);
            if N == 5 {
                for k in 1..4 {
                    m[(row, p + k)] = 0.25 * w * v[4] * u[k];
                }
            }
        }
    }

    /// Project the differentiated AO legs in Eh/bohr, plus their mutual
    /// curvature in Eh/bohr². All AOs on the grid owner have zero relative
    /// motion. An undifferentiated partner on that atom still contributes.
    /// The factor two counts the two assignments of derivative legs to
    /// a symmetric density. A batch may straddle more than one atom.
    pub(super) fn project(
        &self,
        l: &LinAlg,
        owners: &[usize],
        centers: &[usize],
        densities: [&Mat; 3],
        out: &mut [Vec<Mat>; 3],
        h: &mut Mat,
    ) {
        let mut start = 0;
        while start < owners.len() {
            let owner = owners[start];
            let mut end = start + 1;
            while end < owners.len() && owners[end] == owner {
                end += 1;
            }
            let o = 3 * owner;
            let right = self
                .value
                .slice(s![.., start * self.width..end * self.width]);
            for ((half, d), f) in self.half.iter().zip(densities).zip(out.iter_mut()) {
                let z = l.matmul_views(
                    half.slice(s![.., start * self.width..end * self.width]),
                    right.t(),
                );
                for (i, &ai) in centers.iter().enumerate() {
                    if ai == owner {
                        continue;
                    }
                    let ci = 3 * ai;
                    for (j, &aj) in centers.iter().enumerate() {
                        let j0 = 4 * j;
                        let scale = 2. * d[(i, j)];
                        for x in 0..3 {
                            let ix = 4 * i + 1 + x;
                            let a = z[(ix, j0)] + z[(j0, ix)];
                            for index in [(i, j), (j, i)] {
                                f[o + x][index] += a;
                                f[ci + x][index] -= a;
                            }
                            if aj != owner {
                                for y in 0..3 {
                                    let jy = j0 + 1 + y;
                                    let v = scale * (z[(ix, jy)] + z[(jy, ix)]);
                                    scatter(h, o, ci, 3 * aj, x, y, v);
                                }
                            }
                        }
                    }
                }
            }
            start = end;
        }
    }
}
