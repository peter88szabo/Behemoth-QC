//! Exact differentiation of the CC2 contraction plan at a canonical point.
//!
//! A missing panel denotes a structural zero. The pairs are eliminated
//! algebraically, NOT by freezing their amplitudes or differentiating
//! only the orbital eigenvalues. In a moving orthonormal frame the doubles
//! operator K acts as D X + X D^T - w X. The tangents of the *full* blocks
//! F_oo and F_vv, and of the frequency w, are therefore essential. Leaving
//! these terms out breaks the orbital gauge invariance of the Hessian.
use super::{axpy, dot, gaps, gemm, permute, resolve, view, Id, Op, Panels, Plan, View};
use anyhow::Result;

/// The scalar element of a frequency or norm panel. A zero direction
/// need not allocate a single element.
fn scalar(x: &[f64]) -> f64 {
    x.first().copied().unwrap_or(0.)
}

/// Pair resolvent K = D (x) I + I (x) D - omega, with
/// D = I_o (x) F_vv - F_oo (x) I_v, in an active occupied-major
/// basis. Apply the two one-body operators to each pair index.
/// The cost per direction is O(o^2 v^2 (o+v)), avoiding a dense
/// (ov)^3 product for this part of the RI-CC2 derivative.
#[derive(Clone, Copy)]
struct PairGap {
    oo: Id,
    vv: Id,
    o: usize,
    v: usize,
}
impl PairGap {
    /// Recover the two independent Fock blocks behind a gap panel.
    fn new(op: &Op) -> Self {
        let Op::Gap(oo, vv, o, v) = *op else {
            unreachable!("doubles require a one-body gap")
        };
        Self { oo, vv, o, v }
    }
    /// Accumulate -D_X A (or -D_X^T A) in the first two indices of
    /// A_ia,jb. Contract occupied rows as one matrix and virtual rows
    /// as one contiguous block per occupied orbital.
    fn left(self, out: &mut Vec<f64>, a: &[f64], d: &Panels, trans: bool) {
        let Self { oo, vv, o, v } = self;
        let q = o * v;
        let op = |n| {
            let f = view(0, n, n);
            if trans {
                f.t()
            } else {
                f
            }
        };
        gemm(op(o), &d[oo], view(0, o, v * q), a, out, false, 1.);
        if !d[vv].is_empty() {
            if out.is_empty() {
                out.resize(a.len(), 0.);
            }
            let mut work = Vec::with_capacity(v * q);
            for (dst, src) in out.chunks_exact_mut(v * q).zip(a.chunks_exact(v * q)) {
                work.clear();
                gemm(op(v), &d[vv], view(0, v, q), src, &mut work, false, -1.);
                for (y, x) in dst.iter_mut().zip(&work) {
                    *y += x;
                }
            }
        }
    }
    /// Transpose whole excitation indices. A triplet doubles panel
    /// need not be symmetric, so the two legs are evaluated separately.
    fn transpose(self, out: &mut Vec<f64>, a: &[f64]) {
        let q = self.o * self.v;
        permute(out, a, [q, q, 1, 1], [1, 0, 2, 3], false);
    }
    /// Forward (or transposed) derivative of the moving doubles
    /// denominator. A pure amplitude variation skips all orbital work.
    fn minus_dk(self, out: &mut Vec<f64>, a: &[f64], d: &Panels, dw: f64, trans: bool) {
        if a.is_empty() {
            return;
        }
        axpy(out, dw, a);
        if d[self.oo].is_empty() && d[self.vv].is_empty() {
            return;
        }
        self.left(out, a, d, trans);
        let (mut at, mut y) = (vec![], vec![]);
        self.transpose(&mut at, a);
        self.left(&mut y, &at, d, trans);
        self.transpose(out, &y);
    }
    /// Reverse of -D_X A, contracted with Z. Restrict the adjoint
    /// directly to the occupied and virtual Fock blocks. No gap-sized
    /// density and no derivatives of canonical eigenvectors are needed.
    fn left_back(self, bar: &mut [Vec<f64>], z: &[f64], a: &[f64]) {
        let Self { oo, vv, o, v } = self;
        let q = o * v;
        let u = view(0, o, v * q);
        gemm(u, z, u.t(), a, &mut bar[oo], false, 1.);
        let w = view(0, v, q);
        for (x, y) in z.chunks_exact(v * q).zip(a.chunks_exact(v * q)) {
            gemm(w, x, w.t(), y, &mut bar[vv], false, -1.);
        }
    }
    /// Reverse of X=K^{-1}N, Z=K^{-T}bar(X). Together the two
    /// contractions project -(Z X^T + Z^T X) onto the two Fock blocks.
    /// The frequency weight is + Z:X. The mixed sweep varies both Z and X.
    fn pair_back(self, bar: &mut [Vec<f64>], omega: Option<Id>, z: &[f64], x: &[f64]) {
        if z.is_empty() || x.is_empty() {
            return;
        }
        self.left_back(bar, z, x);
        let (mut zt, mut xt) = (vec![], vec![]);
        self.transpose(&mut zt, z);
        self.transpose(&mut xt, x);
        self.left_back(bar, &zt, &xt);
        if let Some(i) = omega {
            axpy(&mut bar[i], 1., &[dot(z, x)]);
        }
    }
}

/// For Y = A B, the reverse products are W B^T and A^T W. Handle
/// transposed input views *after* taking the product. This is also the
/// bilinear part of the second derivative on passing the varied inputs.
pub(in crate::correlation) fn product_back(
    bar: &mut [Vec<f64>],
    a: View,
    b: View,
    z: &Panels,
    w: &[f64],
) {
    let m = view(0, a.m(), b.n());
    gemm(m, w, b.t(), &z[b.id], &mut bar[a.id], a.trans, 1.);
    gemm(a.t(), &z[a.id], m, w, &mut bar[b.id], b.trans, 1.);
}

/// Adjoint of the scalar product with the frequency in the folded
/// singles equation. Its mixed derivative is part of the state Hessian.
fn scale_back(bar: &mut [Vec<f64>], s: Id, x: Id, z: &Panels, w: &[f64]) {
    axpy(&mut bar[s], 1., &[dot(&z[x], w)]);
    axpy(&mut bar[x], scalar(&z[s]), w);
}

/// Transpose of D_ia,jb = delta_ij F_ab - F_ij delta_ab. The final
/// pullback to symmetric MO Fock matrices is taken after all contributions.
fn gap_back(bar: &mut [Vec<f64>], oo: Id, vv: Id, o: usize, v: usize, w: &[f64]) {
    if w.is_empty() {
        return;
    }
    bar[oo].resize(o * o, 0.);
    bar[vv].resize(v * v, 0.);
    for (ia, row) in w.chunks_exact(o * v).enumerate() {
        let (i, a) = (ia / v, ia % v);
        for j in 0..o {
            bar[oo][i * o + j] -= row[j * v + a];
        }
        for b in 0..v {
            bar[vv][a * v + b] += row[i * v + b];
        }
    }
}

impl Plan {
    /// Allocate only the panel labels. Tangents are supplied on leaves.
    pub(in crate::correlation) fn empty(&self) -> Panels {
        vec![vec![]; self.ops.len()]
    }

    /// Push one orbital/integral or amplitude direction to the residuals.
    /// The derivative of X=K^{-1} N is K^{-1} (N_X - K_X X).
    pub(in crate::correlation) fn forward(&self, d: Panels) -> Result<Panels> {
        self.forward_to(d, self.ops.len())
    }

    /// Differentiate the prefix ending just before end. A CCSD response
    /// solve on the ground residual skips the appended excited equations.
    pub(in crate::correlation) fn forward_to(&self, d: Panels, end: usize) -> Result<Panels> {
        self.forward_range(d, 0..end)
    }

    /// Update a contiguous range in topological order, retaining the
    /// incoming tangent on all earlier nodes. When only R changes,
    /// the CCSD amplitude and Hamiltonian tangents can be reused.
    pub(in crate::correlation) fn forward_range(
        &self,
        mut d: Panels,
        range: std::ops::Range<usize>,
    ) -> Result<Panels> {
        let z = &self.data;
        for i in range {
            let op = &self.ops[i];
            let mut y = vec![];
            match op {
                Op::Leaf => continue,
                Op::Sum(terms) => {
                    for &(c, j) in terms {
                        axpy(&mut y, c, &d[j]);
                    }
                }
                Op::Perm(x, dim, p) => permute(&mut y, &d[*x], *dim, *p, false),
                Op::Pair(x, map) => map.apply(&mut y, &d[*x], false),
                Op::Ladder(op) => op.forward(z, &d, &mut y),
                Op::Scale(s, x) => {
                    axpy(&mut y, scalar(&d[*s]), &z[*x]);
                    axpy(&mut y, scalar(&z[*s]), &d[*x]);
                }
                Op::Mul(a, b) => {
                    gemm(*a, &d[a.id], *b, &z[b.id], &mut y, false, 1.);
                    gemm(*a, &z[a.id], *b, &d[b.id], &mut y, false, 1.);
                }
                Op::Gap(oo, vv, o, v) => y = gaps(&d[*oo], &d[*vv], *o, *v),
                Op::Doubles { rhs, gap, omega } => {
                    y = d[*rhs].clone();
                    PairGap::new(&self.ops[*gap]).minus_dk(
                        &mut y,
                        &z[i],
                        &d,
                        omega.map_or(0., |j| scalar(&d[j])),
                        false,
                    );
                    resolve(
                        &mut y,
                        &z[*gap],
                        omega.map_or(0., |j| scalar(&z[j])),
                        self.pole,
                    )?;
                }
            }
            d[i] = y;
        }
        Ok(d)
    }

    /// Pull an objective or residual seed back to all inputs. With mixed
    /// data (forward variation, unperturbed adjoint), return the directional
    /// derivative of the pullback instead. Multipliers stay fixed. Only
    /// products and resolvents have explicit second partial derivatives.
    pub(in crate::correlation) fn reverse(
        &self,
        seed: Panels,
        mixed: Option<(&Panels, &Panels)>,
    ) -> Result<Panels> {
        self.pullback(seed, mixed, 0..self.ops.len(), |_| true)
    }

    /// Pull back exactly one contiguous part of the contraction graph.
    /// Internal adjoints have no further consumers after their reverse
    /// operation. Keep the requested outputs and all primitive inputs.
    /// The ordinary reverse sweep keeps everything for subsequent HVPs.
    pub(in crate::correlation) fn pullback(
        &self,
        mut seed: Panels,
        mixed: Option<(&Panels, &Panels)>,
        range: std::ops::Range<usize>,
        keep: impl Fn(Id) -> bool,
    ) -> Result<Panels> {
        let z = &self.data;
        for i in range.rev() {
            let op = &self.ops[i];
            let (bar, here) = seed.split_at_mut(i);
            let w = here[0].as_slice();
            if w.is_empty() && mixed.map_or(true, |(_, base)| base[i].is_empty()) {
                continue;
            }
            match op {
                Op::Leaf => continue,
                Op::Sum(terms) => {
                    for &(c, j) in terms {
                        axpy(&mut bar[j], c, w);
                    }
                }
                Op::Perm(x, d, p) => permute(&mut bar[*x], w, *d, *p, true),
                Op::Pair(x, map) => map.apply(&mut bar[*x], w, true),
                Op::Ladder(op) => {
                    // This primitive occurs only on the compact RI gradient path.
                    anyhow::ensure!(mixed.is_none(), "unsupported mixed RI ladder derivative");
                    op.reverse(bar, z, w);
                }
                Op::Gap(oo, vv, o, v) => gap_back(bar, *oo, *vv, *o, *v, w),
                Op::Mul(a, b) => {
                    product_back(bar, *a, *b, z, w);
                    if let Some((d, base)) = mixed {
                        product_back(bar, *a, *b, d, &base[i]);
                    }
                }
                Op::Scale(s, x) => {
                    scale_back(bar, *s, *x, z, w);
                    if let Some((d, base)) = mixed {
                        scale_back(bar, *s, *x, d, &base[i]);
                    }
                }
                Op::Doubles { rhs, gap, omega } => {
                    let solve = |b: &mut [f64]| {
                        resolve(b, &z[*gap], omega.map_or(0., |j| scalar(&z[j])), self.pole)
                    };
                    let mut t = w.to_vec();
                    if let Some((d, base)) = mixed {
                        let mut u = base[i].clone();
                        solve(&mut u)?;
                        // dZ=K^{-T}(dbar(X) - dK^T Z)
                        PairGap::new(&self.ops[*gap]).minus_dk(
                            &mut t,
                            &u,
                            d,
                            omega.map_or(0., |j| scalar(&d[j])),
                            true,
                        );
                        PairGap::new(&self.ops[*gap]).pair_back(bar, *omega, &u, &d[i]);
                    }
                    solve(&mut t)?;
                    axpy(&mut bar[*rhs], 1., &t);
                    PairGap::new(&self.ops[*gap]).pair_back(bar, *omega, &t, &z[i]);
                }
            }
            if !keep(i) {
                here[0] = Vec::new();
            }
        }
        Ok(seed)
    }
}

/// Compare all four orbital legs and both orientations with the dense
/// Kronecker-sum expression, using nonsymmetric trial matrices so an
/// accidental transpose cannot be hidden by a physical Fock matrix.
#[cfg(test)]
#[test]
fn pair_action_and_adjoint_agree_with_dense_oracle() {
    let (o, v) = (3, 4);
    let q = o * v;
    let values = |n: usize, phase: f64| {
        (0..n)
            .map(|i| (1.134 * i as f64 + phase).sin())
            .collect::<Vec<_>>()
    };
    let f = vec![values(o * o, 0.31), values(v * v, 0.18)];
    let d = gaps(&f[0], &f[1], o, v);
    let a = values(q * q, 0.71);
    let z = values(q * q, 1.71);
    let g = PairGap { oo: 0, vv: 1, o, v };
    for tr in [false, true] {
        let m = view(0, q, q);
        let l = if tr { m.t() } else { m };
        let mut reference = vec![];
        gemm(l, &d, m, &a, &mut reference, false, -1.);
        gemm(m, &a, l.t(), &d, &mut reference, false, -1.);
        axpy(&mut reference, 0.23, &a);
        let mut y = vec![];
        g.minus_dk(&mut y, &a, &f, 0.23, tr);
        for (p, r) in y.iter().zip(&reference) {
            assert!((p - r).abs() < 2e-13);
        }
        if !tr {
            let mut bar = vec![vec![]; 3];
            g.pair_back(&mut bar, Some(2), &z, &a);
            let dual = dot(&f[0], &bar[0]) + dot(&f[1], &bar[1]) + 0.23 * bar[2][0];
            assert!((dual - dot(&y, &z)).abs() < 2e-12);
        }
    }
}
