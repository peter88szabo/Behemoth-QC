//! Tiled RI particle-particle contraction for the differentiated CCSD graph.
//!
//! With occupied pair h=(i,j), the real scalar behind this operation is
//!
//!   sum_{h,a,b,c,d,P} Z[h,ab] D[h,cd] X[ac,P] Y[bd,P].
//!
//! X is the unwhitened three-centre integral and Y = X V^+ where V is the
//! Coulomb metric. The two are independent leaves here. The orbital response
//! supplies their actual tangents, including metric motion. Antisymmetry and
//! the spin prefactors belong to the caller. In atomic units the product XY
//! has energy units. The same four-legged scalar gives every transpose.
//!
//! Restricting the first virtual index to a tile avoids any persistent v^4
//! tensor in right and left products or in the nuclear gradient. The transpose
//! does not assume equality of X and Y, or permutational symmetry of a tangent.

use super::{Id, Panels};
use ndarray::{linalg::general_mat_mul, s, ArrayView2, ArrayViewMut2};

/// Panel indices for X, Y and D. All axes use occupied-major or
/// virtual-major order within a pair, and the auxiliary index runs fastest.
#[derive(Clone, Copy, Debug)]
pub(in crate::correlation) struct RiLadder {
    pub left: Id,
    pub right: Id,
    pub doubles: Id,
    pub v: usize,
    pub holes: usize,
    pub aux: usize,
}

/// Which of the four factors has been removed from the scalar contraction.
#[derive(Clone, Copy)]
enum Output {
    Left,
    Right,
    Doubles,
    Image,
}

impl RiLadder {
    /// Cap each workspace at 4 MiB whenever one virtual slice fits. A
    /// larger slice needs two v³ buffers, independent of occupied count.
    fn rows(v: usize) -> usize {
        (524_288 / v.pow(3)).clamp(1, v.div_ceil(2))
    }

    /// Maximum number of additional f64 elements used by one tiled action.
    pub fn scratch(v: usize) -> u128 {
        2 * Self::rows(v) as u128 * (v as u128).pow(3)
    }

    /// Accumulate the derivative of the scalar with respect to the missing
    /// leg. Empty inputs represent identically zero derivatives. Loop over
    /// tiles serially so the scratch bound is independent of thread count.
    fn contract(
        &self,
        out: &mut Vec<f64>,
        kind: Output,
        x: &[f64],
        y: &[f64],
        d: &[f64],
        z: &[f64],
    ) {
        use Output::*;
        let (v, h, k) = (self.v, self.holes, self.aux);
        let vv = v * v;
        if (x.is_empty() && !matches!(kind, Left))
            || (y.is_empty() && !matches!(kind, Right))
            || (d.is_empty() && !matches!(kind, Doubles))
            || (z.is_empty() && !matches!(kind, Image))
        {
            return;
        }
        let shape = match kind {
            Left | Right => (vv, k),
            Doubles | Image => (h, vv),
        };
        if out.is_empty() {
            out.resize(shape.0 * shape.1, 0.);
        }
        let mut dest = ArrayViewMut2::from_shape(shape, out).unwrap();
        let tile = Self::rows(v);
        let mut a = vec![0.; tile * v * vv];
        let mut b = vec![0.; a.len()];
        for first in (0..v).step_by(tile) {
            let begin = first * v;
            let end = (first + tile).min(v) * v;
            let m = end - begin;
            let mut raw = ArrayViewMut2::from_shape((m, vv), &mut a[..m * vv]).unwrap();
            let xt = || ArrayView2::from_shape((m, k), &x[begin * k..end * k]).unwrap();
            let y = || ArrayView2::from_shape((vv, k), y).unwrap();
            let d = || ArrayView2::from_shape((h, vv), d).unwrap();
            let zt = || {
                ArrayView2::from_shape((h, vv), z)
                    .unwrap()
                    .slice_move(s![.., begin..end])
            };
            match kind {
                Image | Doubles => general_mat_mul(1., &xt(), &y().t(), 0., &mut raw),
                Left | Right => general_mat_mul(1., &zt().t(), &d(), 0., &mut raw),
            }
            // (ac,bd) <-> (ab,cd) is its own inverse. Axis d is contiguous.
            for (src, dst) in a[..m * vv]
                .chunks_exact(v * vv)
                .zip(b.chunks_exact_mut(v * vv))
            {
                for (i, plane) in src.chunks_exact(vv).enumerate() {
                    for (j, row) in plane.chunks_exact(v).enumerate() {
                        let p = j * vv + i * v;
                        dst[p..p + v].copy_from_slice(row);
                    }
                }
            }
            let block = ArrayView2::from_shape((m, vv), &b[..m * vv]).unwrap();
            match kind {
                Image => general_mat_mul(
                    1.,
                    &d(),
                    &block.t(),
                    1.,
                    &mut dest.slice_mut(s![.., begin..end]),
                ),
                Doubles => general_mat_mul(1., &zt(), &block, 1., &mut dest),
                Left => general_mat_mul(
                    1.,
                    &block,
                    &y(),
                    1.,
                    &mut dest.slice_mut(s![begin..end, ..]),
                ),
                Right => general_mat_mul(1., &block.t(), &xt(), 1., &mut dest),
            }
        }
    }

    /// Apply the ladder to a doubles vector, or its transpose to a covector.
    /// Both Davidson and the amplitude response hold X and Y fixed.
    pub fn action(self, z: &Panels, vector: &[f64], out: &mut Vec<f64>, transpose: bool) {
        let (x, y) = (&z[self.left], &z[self.right]);
        if transpose {
            self.contract(out, Output::Doubles, x, y, &[], vector);
        } else {
            self.contract(out, Output::Image, x, y, vector, &[]);
        }
    }

    /// Product rule for an arbitrary (nuclear or field) tangent.
    pub fn forward(self, z: &Panels, d: &Panels, out: &mut Vec<f64>) {
        let (x, y, u) = (self.left, self.right, self.doubles);
        self.action(z, &d[u], out, false);
        self.contract(out, Output::Image, &d[x], &z[y], &z[u], &[]);
        self.contract(out, Output::Image, &z[x], &d[y], &z[u], &[]);
    }

    /// Accumulate the three primitive adjoints of the scalar product
    /// with the output weight w at fixed geometry.
    pub fn reverse(self, bar: &mut [Vec<f64>], z: &Panels, w: &[f64]) {
        let (x, y, u) = (self.left, self.right, self.doubles);
        self.action(z, w, &mut bar[u], true);
        self.contract(&mut bar[x], Output::Left, &[], &z[y], &z[u], w);
        self.contract(&mut bar[y], Output::Right, &z[x], &[], &z[u], w);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::cc2::plan::dot;

    // Deterministic nonsymmetric panels expose a misplaced transpose even
    // when the physical integrals happen to have eightfold symmetry.
    fn sample(n: usize, seed: usize) -> Vec<f64> {
        (0..n)
            .map(|i| ((i * 13 + seed) % 29) as f64 / 19. - 0.6)
            .collect()
    }

    /// Check the defining sum and the adjoint of the trilinear product.
    #[test]
    fn tiled_ladder_product_adjoint() {
        let (h, v, k) = (4, 5, 7);
        let op = RiLadder {
            left: 0,
            right: 1,
            doubles: 2,
            v,
            holes: h,
            aux: k,
        };
        let panels = |j: usize| {
            vec![
                sample(v * v * k, j + 1),
                sample(v * v * k, j + 9),
                sample(h * v * v, j + 5),
            ]
        };
        let z = panels(0);
        let dz = panels(8);
        let w = sample(h * v * v, 11);
        let mut y = vec![];
        op.action(&z, &z[2], &mut y, false);
        for i in 0..h {
            for a in 0..v {
                for b in 0..v {
                    let mut sum = 0.;
                    for c in 0..v {
                        for d in 0..v {
                            for p in 0..k {
                                sum += z[0][(a * v + c) * k + p]
                                    * z[1][(b * v + d) * k + p]
                                    * z[2][(i * v + c) * v + d];
                            }
                        }
                    }
                    assert!((y[(i * v + a) * v + b] - sum).abs() < 2e-13);
                }
            }
        }
        let mut dy = vec![];
        op.forward(&z, &dz, &mut dy);
        let mut bar = vec![vec![]; 3];
        op.reverse(&mut bar, &z, &w);
        let lhs = dot(&w, &dy);
        let rhs = (0..3).map(|i| dot(&bar[i], &dz[i])).sum::<f64>();
        assert!((lhs - rhs).abs() < 2e-11, "{lhs} {rhs}");
    }
}
