//! Spin-reduced matrix-free Jacobian products for Davidson and GMRES.
//!
//! The molecular Hamiltonian and ground cluster are spin scalars. Under
//! alpha/beta interchange a right trial vector has parity +1 (singlet)
//! or -1 (triplet). Its image under A has the same parity. We therefore
//! need only the alpha, alpha-beta and (for triplets) alpha-alpha output
//! blocks. Singlets obey y_aa(ij,ab)=y_ab(ij,ab)-y_ab(ij,ba). Applying
//! the transpose of these identities to the left seed gives A^T exactly,
//! including the same-spin 1/4 metric. Neither solve forms A explicitly.
//!
//! The triplet derivative always retains the independent like-spin
//! amplitudes. Purely singlet compact graphs can also share the spin
//! partners of scalar inputs through the whole derivative calculation.

use super::{equations::Labels, spin::Space, EomSpin};
use crate::correlation::cc2::plan::{axpy, gemm, permute, view, Id, Op, Panels, Plan};

/// Active parent products in dependency order. Only amplitude-dependent
/// inputs and intermediates feeding the chosen spin blocks are marked.
pub(super) struct Sigma {
    steps: Vec<Id>,
    live: Vec<bool>,
    forward_release: Vec<Vec<Id>>,
    t: Labels,
    omega: Labels,
}

impl Sigma {
    /// Retain the opposite factor of each varying operand of Y = AB.
    /// Both A x and its transpose use this same set. A spectrum needs
    /// no pullback into the Hamiltonian, so one-sided products can
    /// release the varying factor after the initial residual evaluation.
    pub fn retain_factors(&self, p: &Plan, keep: &mut [bool]) {
        for &i in &self.steps {
            if let Op::Ladder(x) = p.ops[i] {
                keep[x.left] = true;
                keep[x.right] = true;
            }
            if let Op::Mul(a, b) = p.ops[i] {
                keep[b.id] |= self.live[a.id];
                keep[a.id] |= self.live[b.id];
            }
        }
    }

    /// Simulate one right and one transposed Jacobian action using only
    /// counts of f64 values. The last-use lists are those used below.
    /// Include the full five-block expansion and final spin completion
    /// even if some of those blocks are dead in the actual sweep.
    pub fn workspace(&self, p: &Plan, sizes: &[usize]) -> u128 {
        let size = |i: Id| sizes[i] as u128;
        let expanded: u128 = self.t.0.into_iter().map(size).sum();
        let mut forward = expanded;
        let mut peak = forward;
        for &i in &self.steps {
            forward += size(i);
            peak = peak.max(forward);
            for &j in &self.forward_release[i] {
                forward -= size(j);
            }
        }
        peak = peak.max(forward + expanded);
        let mut seen = vec![false; self.live.len()];
        let mut back = expanded;
        for i in self.omega.0 {
            seen[i] = true;
        }
        for &i in self.steps.iter().rev() {
            super::compact::inputs(&p.ops[i], |j| {
                if self.live[j] && !seen[j] {
                    seen[j] = true;
                    back += size(j);
                }
            });
            peak = peak.max(back);
            back -= size(i);
        }
        peak
    }

    /// Backward reachability through the ground polynomial. The release
    /// lists are last uses in one tangent sweep. Fixed tensors are always
    /// borrowed directly from the converged ground-state contraction plan.
    pub fn record(p: &Plan, t: Labels, omega: Labels, spin: EomSpin) -> Self {
        let n = p.ops.len();
        let mut live = vec![false; n];
        let mut last = vec![None; n];
        for i in [0, 3] {
            live[omega.0[i]] = true;
        }
        if spin == EomSpin::Triplet {
            live[omega.0[2]] = true;
        }
        let mut steps = Vec::new();
        for i in (0..n).rev() {
            if !live[i] {
                continue;
            }
            let mut visit = |j: Id| {
                if p.cluster_dependent(j) {
                    live[j] = true;
                    last[j].get_or_insert(i);
                }
            };
            match &p.ops[i] {
                Op::Leaf => continue,
                Op::Sum(terms) => {
                    for &(_, j) in terms {
                        visit(j)
                    }
                }
                Op::Mul(a, b) => {
                    visit(a.id);
                    visit(b.id)
                }
                Op::Ladder(x) => visit(x.doubles),
                Op::Perm(x, _, _) | Op::Pair(x, _) => visit(*x),
                _ => unreachable!("unexpected term in polynomial CCSD residual"),
            }
            steps.push(i);
        }
        steps.reverse();
        let mut forward_release = vec![vec![]; n];
        for (i, u) in last.into_iter().enumerate() {
            if let Some(j) = u {
                if !omega.0.contains(&i) {
                    forward_release[j].push(i)
                }
            }
        }
        Self {
            steps,
            live,
            forward_release,
            t,
            omega,
        }
    }

    /// y = A x. Apply the matrix product rule only to live blocks,
    /// discarding each derivative intermediate after its last use.
    pub fn right(&self, p: &Plan, s: Space, x: &[f64]) -> Vec<f64> {
        let mut d = vec![vec![]; self.live.len()];
        self.t.write(&mut d, s.expand(x, false));
        for &i in &self.steps {
            let mut y = vec![];
            match &p.ops[i] {
                Op::Sum(terms) => {
                    for &(c, j) in terms {
                        if self.live[j] {
                            axpy(&mut y, c, &d[j])
                        }
                    }
                }
                Op::Perm(x, shape, order) => permute(&mut y, &d[*x], *shape, *order, false),
                Op::Pair(x, map) => map.apply(&mut y, &d[*x], false),
                Op::Ladder(op) => op.action(&p.data, &d[op.doubles], &mut y, false),
                Op::Mul(a, b) => {
                    if self.live[a.id] {
                        gemm(*a, &d[a.id], *b, &p.data[b.id], &mut y, false, 1.)
                    }
                    if self.live[b.id] {
                        gemm(*a, &p.data[a.id], *b, &d[b.id], &mut y, false, 1.)
                    }
                }
                _ => unreachable!(),
            }
            d[i] = y;
            for &j in &self.forward_release[i] {
                d[j] = vec![]
            }
        }
        self.complete(s, &mut d);
        s.project(self.omega.read(&d), true)
    }

    /// Recover the spin-flipped blocks of a right image. A singlet
    /// mixed-spin pair also determines both same-spin pair amplitudes.
    fn complete(&self, s: Space, d: &mut Panels) {
        let [a, b, aa, ab, bb] = self.omega.0;
        let sign = if s.spin == EomSpin::Singlet {
            let mut same = d[ab].clone();
            for (dst, src) in same
                .chunks_exact_mut(s.v * s.v)
                .zip(d[ab].chunks_exact(s.v * s.v))
            {
                for (i, x) in dst.iter_mut().enumerate() {
                    *x -= src[(i % s.v) * s.v + i / s.v]
                }
            }
            d[aa] = same;
            1.
        } else {
            -1.
        };
        d[b] = d[a].iter().map(|x| sign * x).collect();
        d[bb] = d[aa].iter().map(|x| sign * x).collect();
    }

    /// y = A^T x. Reverse the spin completion and the same pruned
    /// product rules. Pullbacks to fixed Hamiltonian data are absent,
    /// avoiding a four-virtual density in each left Krylov iteration.
    pub fn left(&self, p: &Plan, s: Space, x: &[f64]) -> Vec<f64> {
        let mut d = vec![vec![]; self.live.len()];
        let [mut a, _, mut aa, mut ab, _] = s.expand(x, true);
        // Spin-flipped inputs contribute twice after applying the
        // transpose completion. The triplet sign squares to +1.
        for u in a.iter_mut().chain(&mut aa) {
            *u *= 2.
        }
        if s.spin == EomSpin::Singlet {
            // aa is already antisymmetric, (1-P_ab) aa = 2 aa.
            axpy(&mut ab, 2., &aa);
            aa.clear();
        }
        self.omega.write(&mut d, [a, vec![], aa, ab, vec![]]);
        for &i in self.steps.iter().rev() {
            let w = std::mem::take(&mut d[i]);
            if w.is_empty() {
                continue;
            }
            match &p.ops[i] {
                Op::Sum(terms) => {
                    for &(c, j) in terms {
                        if self.live[j] {
                            axpy(&mut d[j], c, &w)
                        }
                    }
                }
                Op::Perm(x, shape, order) => permute(&mut d[*x], &w, *shape, *order, true),
                Op::Pair(x, map) => map.apply(&mut d[*x], &w, true),
                Op::Ladder(op) => op.action(&p.data, &w, &mut d[op.doubles], true),
                Op::Mul(a, b) => {
                    let m = view(0, a.m(), b.n());
                    if self.live[a.id] {
                        gemm(m, &w, b.t(), &p.data[b.id], &mut d[a.id], a.trans, 1.)
                    }
                    if self.live[b.id] {
                        gemm(a.t(), &p.data[a.id], m, &w, &mut d[b.id], b.trans, 1.)
                    }
                }
                _ => unreachable!(),
            }
        }
        s.project(self.t.read(&d), false)
    }
}
