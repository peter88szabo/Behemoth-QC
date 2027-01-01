//! Matrix contractions and derivative rules shared with EOM-CCSD.
//!
//! The plan is recorded once for the molecular dimensions. Only nodes depending
//! on a changed amplitude need reevaluation. Each product is one matrix multiply,
//! never a graph of scalar operations. Nuclear derivatives use the *same* plan.
//! This keeps the derivative of the omega-dependent folded doubles and the
//! triplet signs together with the energy model.

mod diff;
mod ladder;
mod pairs;
pub(in crate::correlation) use ladder::RiLadder;
pub(in crate::correlation) use diff::product_back;
pub(in crate::correlation) use pairs::PairMap;

use anyhow::{ensure, Result};
use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayView4, ArrayViewMut2, ArrayViewMut4, Zip};
use std::ops::Range;

/// Source flags for updating a ground-state iterate or a response vector.
pub(super) const T: u8 = 1;
pub(in crate::correlation) const R: u8 = 2;
pub(in crate::correlation) const FIXED: u8 = 4;
pub(in crate::correlation) type Id = usize;
pub(in crate::correlation) type Panels = Vec<Vec<f64>>;

/// One logical view of a contiguous row-major tensor. No data are moved
/// when combining adjacent indices or transposing the two matrix axes.
#[derive(Clone, Copy, Debug)]
pub(in crate::correlation) struct View {
    pub id: Id,
    rows: usize,
    cols: usize,
    pub(in crate::correlation) trans: bool,
}
impl View {
    pub fn t(self) -> Self {
        Self {
            trans: !self.trans,
            ..self
        }
    }
    pub(in crate::correlation) fn m(self) -> usize {
        if self.trans {
            self.cols
        } else {
            self.rows
        }
    }
    pub(in crate::correlation) fn n(self) -> usize {
        if self.trans {
            self.rows
        } else {
            self.cols
        }
    }
    fn as_matrix(self, x: &[f64]) -> ArrayView2<'_, f64> {
        let a = ArrayView2::from_shape((self.rows, self.cols), x).unwrap();
        if self.trans {
            a.reversed_axes()
        } else {
            a
        }
    }
}

/// Make a two-index view of a contiguous panel.
pub(in crate::correlation) fn view(id: Id, rows: usize, cols: usize) -> View {
    View {
        id,
        rows,
        cols,
        trans: false,
    }
}

/// Add op(A) op(B) to a possibly transposed accumulator. The transposed
/// output is useful for pulling a product back to its original tensor layout.
pub(in crate::correlation) fn gemm(
    a: View,
    x: &[f64],
    b: View,
    y: &[f64],
    out: &mut Vec<f64>,
    trans: bool,
    scale: f64,
) {
    if x.is_empty() || y.is_empty() {
        return;
    }
    let (m, n) = (a.m(), b.n());
    debug_assert_eq!(a.n(), b.m());
    if out.is_empty() {
        out.resize(m * n, 0.);
    }
    let mut c = ArrayViewMut2::from_shape(if trans { (n, m) } else { (m, n) }, out).unwrap();
    if trans {
        c.swap_axes(0, 1)
    }
    general_mat_mul(scale, &a.as_matrix(x), &b.as_matrix(y), 1., &mut c);
}

/// An empty panel in a derivative sweep denotes an identically zero derivative.
pub(in crate::correlation) fn axpy(dst: &mut Vec<f64>, c: f64, src: &[f64]) {
    if src.is_empty() || c == 0. {
        return;
    }
    if dst.is_empty() {
        dst.extend(src.iter().map(|x| x * c));
        return;
    }
    assert_eq!(dst.len(), src.len());
    for (v, w) in dst.iter_mut().zip(src) {
        *v += c * w
    }
}

/// Frobenius contraction. The zero-panel convention also applies here.
pub(in crate::correlation) fn dot(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.;
    }
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Reorder up to four contiguous indices, adding into a fresh or existing
/// panel. The pullback uses precisely the inverse permutation.
pub(in crate::correlation) fn permute(
    dst: &mut Vec<f64>,
    src: &[f64],
    dim: [usize; 4],
    order: [usize; 4],
    reverse: bool,
) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.resize(src.len(), 0.)
    }
    let d = order.map(|i| dim[i]);
    if reverse {
        let mut v = ArrayViewMut4::from_shape(dim, dst)
            .unwrap()
            .permuted_axes(order);
        let u = ArrayView4::from_shape(d, src).unwrap();
        Zip::from(&mut v).and(u).for_each(|y, &x| *y += x);
    } else {
        let u = ArrayView4::from_shape(dim, src)
            .unwrap()
            .permuted_axes(order);
        let mut v = ArrayViewMut4::from_shape(d, dst).unwrap();
        Zip::from(&mut v).and(u).for_each(|y, &x| *y += x);
    }
}

/// CC2 needs only linear maps, products, scalar multiplication and the
/// independent-pair resolvent. The latter is diagonal at the reference.
/// Its response includes the full occupied and virtual Fock blocks.
#[derive(Clone, Debug)]
pub(in crate::correlation) enum Op {
    Leaf,
    Sum(Vec<(f64, Id)>),
    Mul(View, View),
    /// CCSD-only trilinear product. X and Y are fixed for dΩ/dT.
    Ladder(RiLadder),
    Scale(Id, Id),
    Perm(Id, [usize; 4], [usize; 4]),
    Pair(Id, PairMap),
    Gap(Id, Id, usize, usize),
    Doubles { rhs: Id, gap: Id, omega: Option<Id> },
}

/// A single-excitation gap operator acting on vec(x_ia) in occupied-major
/// order. D x = x F_vv^T - F_oo x. Kinematic orbital rotations within a
/// subspace need no canonical denominators in this representation.
pub(super) fn gaps(oo: &[f64], vv: &[f64], o: usize, v: usize) -> Vec<f64> {
    if oo.is_empty() && vv.is_empty() {
        return vec![];
    }
    let m = o * v;
    let mut d = vec![0.; m * m];
    for i in 0..o {
        for a in 0..v {
            let row = &mut d[(i * v + a) * m..(i * v + a + 1) * m];
            if !oo.is_empty() {
                for k in 0..o {
                    row[k * v + a] -= oo[i * o + k];
                }
            }
            if !vv.is_empty() {
                for b in 0..v {
                    row[i * v + b] += vv[a * v + b];
                }
            }
        }
    }
    d
}

/// Solve (D X + X D^T - omega X) = rhs at the diagonal reference.
/// A pole cannot be regularized without changing the model.
pub(super) fn resolve(rhs: &mut [f64], gap: &[f64], omega: f64, tol: f64) -> Result<()> {
    if rhs.is_empty() {
        return Ok(());
    }
    let n = (gap.len() as f64).sqrt() as usize;
    assert_eq!(n * n, rhs.len());
    for (i, row) in rhs.chunks_exact_mut(n).enumerate() {
        let e = gap[i * n + i] - omega;
        for (j, a) in row.iter_mut().enumerate() {
            let denom = e + gap[j * n + j];
            ensure!(denom.abs()>tol && denom.is_finite(),"second-order doubles pole for transitions {} and {} at omega={omega:.12} Eh (denominator {denom:.3e} Eh)",i+1,j+1);
            *a /= denom;
        }
    }
    Ok(())
}

pub(in crate::correlation) struct Plan {
    pub ops: Vec<Op>,
    pub data: Panels,
    depends: Vec<u8>,
    pub pole: f64,
}

impl Plan {
    /// Whether a polynomial panel depends on the ground cluster.
    /// The fixed-geometry EOM sigma operation only needs these panels.
    pub(in crate::correlation) fn cluster_dependent(&self, id: Id) -> bool {
        self.depends[id] & T != 0
    }

    /// Discard the response suffix without changing any ground-state labels.
    pub fn truncate(&mut self, n: usize) {
        self.ops.truncate(n);
        self.data.truncate(n);
        self.depends.truncate(n);
    }

    /// Create an empty, geometry-local set of contraction rules. Energies and
    /// the minimum absolute doubles denominator are in hartree.
    pub fn new(pole: f64) -> Self {
        Self {
            ops: vec![],
            data: vec![],
            depends: vec![],
            pole,
        }
    }
    /// Append a topologically ordered operation, its dependency mask
    /// and initial numerical values. Indices remain valid until truncation.
    fn push(&mut self, op: Op, mask: u8, values: Vec<f64>) -> Id {
        let id = self.ops.len();
        self.ops.push(op);
        self.depends.push(mask);
        self.data.push(values);
        id
    }
    /// An independent tensor in the primitive, cluster or response block.
    pub fn input(&mut self, values: Vec<f64>, mask: u8) -> Id {
        self.push(Op::Leaf, mask, values)
    }
    /// Fixed linear combination of panels with a common tensor shape.
    pub fn sum(&mut self, terms: &[(f64, Id)]) -> Id {
        let mask = terms.iter().fold(0, |m, &(_, i)| m | self.depends[i]);
        self.push(Op::Sum(terms.to_vec()), mask, vec![])
    }
    /// Record a tiled RI ladder. Only its doubles panel can depend on
    /// amplitudes, so a response-vector product varies that input alone.
    pub(in crate::correlation) fn ri_ladder(&mut self, op: RiLadder) -> Id {
        assert_eq!(self.depends[op.left], FIXED);
        assert_eq!(self.depends[op.right], FIXED);
        self.push(Op::Ladder(op), self.depends[op.doubles] | FIXED, vec![])
    }

    /// A matrix contraction with statically checked inner dimensions.
    pub fn product(&mut self, a: View, b: View) -> Id {
        assert_eq!(a.n(), b.m());
        self.push(
            Op::Mul(a, b),
            self.depends[a.id] | self.depends[b.id],
            vec![],
        )
    }
    /// Scalar-times-tensor contraction, including an unknown frequency.
    pub fn scale(&mut self, s: Id, x: Id) -> Id {
        self.push(Op::Scale(s, x), self.depends[s] | self.depends[x], vec![])
    }
    /// Tensor transpose with a permutation in output-axis order.
    pub fn perm(&mut self, x: Id, dim: [usize; 4], order: [usize; 4]) -> Id {
        self.push(Op::Perm(x, dim, order), self.depends[x], vec![])
    }
    /// Fixed pair-coordinate projection or lift. Preserve the dependence
    /// mask of the input so a change of amplitudes updates the correct rows.
    pub fn pair_map(&mut self, x: Id, map: PairMap) -> Id {
        self.push(Op::Pair(x, map), self.depends[x], vec![])
    }
    /// Exchange two grouped matrix indices, preserving internal order.
    pub fn transpose(&mut self, x: Id, a: usize, b: usize) -> Id {
        self.perm(x, [a, b, 1, 1], [1, 0, 2, 3])
    }
    /// Record the one-pair Fock difference, in hartree.
    pub fn gap(&mut self, oo: Id, vv: Id, o: usize, v: usize) -> Id {
        self.push(
            Op::Gap(oo, vv, o, v),
            self.depends[oo] | self.depends[vv],
            vec![],
        )
    }
    /// Record the canonical doubles inverse action, shifted by the
    /// excitation energy only in the response equations.
    pub fn doubles(&mut self, rhs: Id, gap: Id, omega: Option<Id>) -> Id {
        let mask = self.depends[rhs] | self.depends[gap] | omega.map_or(0, |x| self.depends[x]);
        self.push(Op::Doubles { rhs, gap, omega }, mask, vec![])
    }
    /// Evaluate one segment of the equations. Inputs have already been assigned.
    /// Splitting at the doubles solve also gives the *unfolded* Jacobian product
    /// used in the block Davidson method, including at a trial doubles pole.
    pub fn run(&mut self, range: Range<usize>, changed: u8) -> Result<()> {
        for i in range {
            if self.depends[i] & changed == 0 {
                continue;
            }
            let z = &self.data;
            let mut y = Vec::new();
            match &self.ops[i] {
                Op::Leaf => continue,
                Op::Sum(terms) => {
                    for &(c, j) in terms {
                        axpy(&mut y, c, &z[j]);
                    }
                }
                Op::Ladder(op) => op.action(z, &z[op.doubles], &mut y, false),
                Op::Mul(a, b) => gemm(*a, &z[a.id], *b, &z[b.id], &mut y, false, 1.),
                Op::Scale(s, x) => axpy(&mut y, z[*s][0], &z[*x]),
                Op::Perm(x, d, p) => permute(&mut y, &z[*x], *d, *p, false),
                Op::Pair(x, map) => map.apply(&mut y, &z[*x], false),
                Op::Gap(oo, vv, o, v) => y = gaps(&z[*oo], &z[*vv], *o, *v),
                Op::Doubles { rhs, gap, omega } => {
                    y = z[*rhs].clone();
                    resolve(&mut y, &z[*gap], omega.map_or(0., |j| z[j][0]), self.pole)?;
                }
            }
            self.data[i] = y;
        }
        Ok(())
    }
    /// Return the floating-point storage held by the completed expression.
    pub fn elements(&self) -> usize {
        self.data.iter().map(Vec::len).sum()
    }
}
