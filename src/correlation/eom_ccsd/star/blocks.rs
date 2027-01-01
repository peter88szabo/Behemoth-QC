//! Spatial block algebra of Zhao & Matthews, JCTC 20, 7948 (2024),
//! Supporting Information, Eqs. S1–S6 (10.1021/acs.jctc.4c00752).
//! Generate X from the *bare* fluctuation potential. The two sets of
//! numerators involve different operators. In particular only the left
//! contains L1 v, and only the right contains T2 X(R1).

use super::super::{
    equations::{Labels, Model},
    spin::Space,
    tensor::{Builder, Tensor},
};
use crate::correlation::cc2::plan::{Id, Panels, Plan};
use anyhow::Result;
use ndarray::{linalg::general_mat_mul, ArrayView2, ArrayViewMut2};

/// One matrix product A[i,:,:] B[j,k,:,:]. Each product has three
/// output virtual indices. Offsets are measured in f64 elements.
/// The two views point to the same panels used in the transpose sweep.
pub(super) struct Term {
    a: Id,
    off_a: usize,
    b: Id,
    off_b: usize,
    m: usize,
    k: usize,
    n: usize,
    sign: f64,
}

impl Term {
    /// Add to a contiguous virtual cube a,b,c. The internal contraction
    /// spans one spatial spin sector, with all its external spins fixed.
    pub fn add(&self, data: &Panels, z: &mut [f64]) {
        let (m, k, n) = (self.m, self.k, self.n);
        let x =
            ArrayView2::from_shape((m, k), &data[self.a][self.off_a..self.off_a + m * k]).unwrap();
        let y =
            ArrayView2::from_shape((k, n), &data[self.b][self.off_b..self.off_b + k * n]).unwrap();
        let mut out = ArrayViewMut2::from_shape((m, n), z).unwrap();
        general_mat_mul(self.sign, &x, &y, 1., &mut out)
    }

    /// The adjoint of z += s A B is A' += s z' B^T, B' += s A^T z'.
    /// The left or right numerator adjoint includes all symmetry weights.
    pub fn back(&self, data: &Panels, seed: &mut Panels, z: &[f64]) {
        let (m, k, n) = (self.m, self.k, self.n);
        let x =
            ArrayView2::from_shape((m, k), &data[self.a][self.off_a..self.off_a + m * k]).unwrap();
        let y =
            ArrayView2::from_shape((k, n), &data[self.b][self.off_b..self.off_b + k * n]).unwrap();
        let u = ArrayView2::from_shape((m, n), z).unwrap();
        if seed[self.a].is_empty() {
            seed[self.a].resize(data[self.a].len(), 0.)
        }
        if seed[self.b].is_empty() {
            seed[self.b].resize(data[self.b].len(), 0.)
        }
        let mut a =
            ArrayViewMut2::from_shape((m, k), &mut seed[self.a][self.off_a..self.off_a + m * k])
                .unwrap();
        general_mat_mul(self.sign, &u, &y.t(), 1., &mut a);
        let mut b =
            ArrayViewMut2::from_shape((k, n), &mut seed[self.b][self.off_b..self.off_b + k * n])
                .unwrap();
        general_mat_mul(self.sign, &x.t(), &u, 1., &mut b);
    }
}

/// Labels of the spin-resolved triple building blocks. The occupied
/// pair j,k and the virtual pair a,b are each antisymmetric.
pub(super) struct Blocks {
    o: usize,
    v: usize,
    pub l: Labels,
    pub r: Labels,
    l1: Tensor,
    l2: Tensor,
    r2: Tensor,
    t2: Tensor,
    lia: Tensor,
    ria: Tensor,
    tia: Tensor,
    g7: Tensor,
    g1: Tensor,
    g3: Tensor,
    x7: Tensor,
    x1: Tensor,
}

impl Blocks {
    /// Append the S4/S5 contractions to the reference plan, sharing all
    /// bare integral and T2 panels. The left input here is an ordinary
    /// determinant amplitude. Its metric enters only at projection.
    pub fn record(m: &mut Model, s: Space, left: &[f64], right: &[f64]) -> Result<Self> {
        let (o, v) = (s.o, s.v);
        let mut b = Builder::new(o, v);
        b.plan = std::mem::replace(&mut m.plan, Plan::new(0.));
        b.sizes = b.plan.data.iter().map(Vec::len).collect();
        let start = b.plan.ops.len();
        let (l, l1, l2) = Labels::create(&mut b);
        let (r, r1, r2) = Labels::create(&mut b);
        l.write(&mut b.plan.data, s.expand(left, false));
        r.write(&mut b.plan.data, s.expand(right, false));
        let g = |mask: usize| m.bare[mask].expect("missing bare CCSD block");
        // X_ie^ab = R_i^f v_fe^ab − P(ab) R_m^a v_ie^mb.
        let a = b.mul("ieab", r1, "if", g(15), "feab");
        let u = b.mul("ieab", r1, "ma", g(5), "iemb");
        let u = b.antisym(u, 2, 3);
        let x7 = b.sum(&[(1., a), (-1., u)]);
        // X_jk^mc = P(jk) R_j^e v_ek^mc − R_n^c v_jk^mn.
        let a = b.mul("jkmc", r1, "je", g(9), "ekmc");
        let a = b.antisym(a, 0, 1);
        let u = b.mul("jkmc", r1, "nc", g(0), "jkmn");
        let x1 = b.sum(&[(1., a), (-1., u)]);
        let t2 = m.t2;
        let blocks = Self {
            o,
            v,
            l,
            r,
            l1,
            l2,
            r2,
            t2,
            lia: b.move_second_last(l2),
            ria: b.move_second_last(r2),
            tia: b.move_second_last(t2),
            g7: b.move_second_last(g(7)),
            g1: g(1),
            g3: g(3),
            x7: b.move_second_last(x7),
            x1,
        };
        m.plan = b.plan;
        m.plan.run(start..m.plan.ops.len(), u8::MAX)?;
        Ok(blocks)
    }

    /// Construct both lists of products in one virtual cyclic order.
    /// i,j,k are spin-orbitals ordered α before β. The three occupied
    /// cyclic rotations have even parity and replace P(i/jk) because
    /// j,k are already antisymmetric. Spin conservation fixes each
    /// internal line, eliminating sums over forbidden spin blocks.
    pub fn terms(&self, ijk: [usize; 3], abc: [usize; 3]) -> [Vec<Term>; 2] {
        let mut l = Vec::with_capacity(9);
        let mut r = Vec::with_capacity(12);
        let [a, b, c] = abc;
        let (o, v) = (self.o, self.v);
        let mask = |i: usize, j: usize, k: usize, h: usize| i * 8 + j * 4 + k * 2 + h;
        for t in 0..3 {
            let [u, y, z] = [ijk[t], ijk[(t + 1) % 3], ijk[(t + 2) % 3]];
            let (i, j, k) = (u / o, y / o, z / o);
            let p = u % o;
            let q = (y % o) * o + (z % o);
            let term = |id1: Id, id2: Id, m: usize, k: usize, n: usize, sign: f64| Term {
                a: id1,
                b: id2,
                off_a: p * m * k,
                off_b: q * k * n,
                m,
                k,
                n,
                sign,
            };
            // + v_ie^ab (L/R)_jk^ec, + X_ie^ab T_jk^ec.
            if let Some(e) = (a + b).checked_sub(i).filter(|&e| e <= 1) {
                let x = mask(i, a, b, e);
                let y = mask(j, k, e, c);
                l.push(term(self.g7.id(x), self.l2.id(y), v * v, v, v, 1.));
                r.push(term(self.g7.id(x), self.r2.id(y), v * v, v, v, 1.));
                r.push(term(self.x7.id(x), self.t2.id(y), v * v, v, v, 1.));
            }
            // − (L/R)_im^ab v_jk^mc, − T_im^ab X_jk^mc.
            if let Some(m) = (j + k).checked_sub(c).filter(|&m| m <= 1) {
                let x = mask(i, a, b, m);
                let y = mask(j, k, m, c);
                l.push(term(self.lia.id(x), self.g1.id(y), v * v, o, v, -1.));
                r.push(term(self.ria.id(x), self.g1.id(y), v * v, o, v, -1.));
                r.push(term(self.tia.id(x), self.x1.id(y), v * v, o, v, -1.));
            }
            // The disconnected L_i^a v_jk^bc term in S1.
            if i == a {
                l.push(term(
                    self.l1.id(i * 3),
                    self.g3.id(mask(j, k, b, c)),
                    v,
                    1,
                    v * v,
                    1.,
                ));
            }
        }
        [l, r]
    }
}
