//! In-core scheduling for the ordinary EOM-CCSD Lagrangian.
//!
//! Only the scalar E, the projected CC equations Ω and, for derivatives
//! of an excited surface, Ω_T R are observable. The last expression is
//! a product-rule expansion of the CCSD residual. Preserve the operands
//! of products until the gradient sweep consumes their last adjoints.

use super::{equations::Model, jacobian::Excitation, EomSpin};
use crate::correlation::cc2::plan::{
    axpy, gemm, permute, product_back, view, Id, Op, Panels, Plan,
};
use anyhow::Result;
use std::ops::Range;

/// Required outputs determine which primal values survive the first
/// evaluation. Nuclear gradients also vary the integrals.
#[derive(Clone, Copy)]
pub(super) enum Task {
    Spectrum(EomSpin),
    GroundDerivative,
    ExcitedDerivative,
}

/// Required outputs of the transposed graph.
pub(super) enum Pull {
    /// Only ∂L/∂T is needed to form the ground Z-vector right hand side.
    Cluster,
    /// Final gradient sweep. Take ownership of the primal so that the
    /// densities can reuse its memory as their operands expire.
    Primitives(Panels),
}

/// Dependency and last-use information. Indices always refer to the
/// original expression so that the Davidson and GMRES maps stay valid.
pub(super) struct Schedule {
    pub equation: Option<Excitation>,
    pub live: Vec<bool>,
    pub release: Vec<Vec<Id>>,
}

/// Visit every input to one CCSD operation, in computational order.
/// A repeated input need not be unique, even for one product.
pub(super) fn inputs(op: &Op, mut visit: impl FnMut(Id)) {
    match op {
        Op::Leaf => (),
        Op::Sum(terms) => {
            for &(_, i) in terms {
                visit(i)
            }
        }
        Op::Mul(a, b) => {
            visit(a.id);
            visit(b.id);
        }
        Op::Ladder(x) => {
            visit(x.left);
            visit(x.right);
            visit(x.doubles);
        }
        Op::Pair(i, _) | Op::Perm(i, _, _) => visit(*i),
        _ => unreachable!("non-polynomial CCSD operation"),
    }
}

impl Schedule {
    /// Construct both the numerical schedule and the admission plan
    /// without allocating any molecular arrays. R occurs only after
    /// the right root has converged. The prefix supplies its operands.
    pub fn new(m: &mut Model, task: Task) -> Self {
        let equation = matches!(task, Task::ExcitedDerivative).then(|| Excitation::record(m));
        let p = &m.plan;
        let n = p.ops.len();
        assert_eq!(n, m.sizes.len());
        let mut keep = vec![false; n];
        keep[m.energy] = true;
        for i in m.omega.0 {
            keep[i] = true;
        }
        if let Some(eq) = equation {
            for i in eq.sigma.0 {
                keep[i] = true;
            }
        }
        let mut live = keep.clone();
        if let Task::Spectrum(spin) = task {
            m.sigma[usize::from(spin == EomSpin::Triplet)].retain_factors(p, &mut keep);
        }
        let mut last = vec![None; n];
        for i in (0..n).rev() {
            if !live[i] {
                continue;
            }
            let mul = !matches!(task, Task::Spectrum(_))
                && matches!(p.ops[i], Op::Mul(..) | Op::Ladder(_));
            inputs(&p.ops[i], |j| {
                live[j] = true;
                last[j].get_or_insert(i);
                // Retain prefix operands until the selected root is known.
                keep[j] |= mul || (j < m.end && i >= m.end);
            });
        }
        let mut release = vec![vec![]; n];
        for (i, u) in last.into_iter().enumerate() {
            if !keep[i] {
                if let Some(j) = u {
                    release[j].push(i);
                }
            }
        }
        Self {
            equation,
            live,
            release,
        }
    }

    /// Compute one primal interval. All energies are in atomic units.
    /// Dropping the vector also releases its capacity, unlike clear().
    pub fn evaluate(&self, p: &mut Plan, range: Range<Id>) -> Result<()> {
        for i in range {
            if !self.live[i] {
                p.data[i] = vec![];
                continue;
            }
            p.run(i..i + 1, u8::MAX)?;
            for &j in &self.release[i] {
                p.data[j] = vec![];
            }
        }
        Ok(())
    }

    /// Differentiate the scalar objective. For Y = AB the weight W
    /// contributes W B^T and A^T W to the two input adjoints.
    pub fn reverse(&self, p: &Plan, mut seed: Panels, mut pull: Pull) -> Panels {
        let cluster = matches!(pull, Pull::Cluster);
        let variable = |j| !cluster || p.cluster_dependent(j);
        for i in (0..p.ops.len()).rev() {
            if let Pull::Primitives(data) = &mut pull {
                // Every consumer has a larger topological index. Even
                // for a repeated operand both contributions are now done.
                data[i] = vec![];
            }
            if !self.live[i] || matches!(p.ops[i], Op::Leaf) {
                continue;
            }
            let w = std::mem::take(&mut seed[i]);
            match &p.ops[i] {
                Op::Sum(terms) => {
                    for &(c, j) in terms {
                        if variable(j) {
                            axpy(&mut seed[j], c, &w);
                        }
                    }
                }
                Op::Pair(j, map) => {
                    if variable(*j) {
                        map.apply(&mut seed[*j], &w, true)
                    }
                }
                Op::Perm(j, dim, order) => {
                    if variable(*j) {
                        permute(&mut seed[*j], &w, *dim, *order, true)
                    }
                }
                Op::Ladder(op) => {
                    if cluster {
                        op.action(&p.data, &w, &mut seed[op.doubles], true);
                    } else {
                        let primal = match &pull {
                            Pull::Primitives(data) => data,
                            _ => &p.data,
                        };
                        op.reverse(&mut seed, primal, &w);
                    }
                }
                Op::Mul(a, b) => {
                    if cluster {
                        let y = view(0, a.m(), b.n());
                        if variable(a.id) {
                            gemm(y, &w, b.t(), &p.data[b.id], &mut seed[a.id], a.trans, 1.);
                        }
                        if variable(b.id) {
                            gemm(a.t(), &p.data[a.id], y, &w, &mut seed[b.id], b.trans, 1.);
                        }
                    } else {
                        let primal = match &pull {
                            Pull::Primitives(data) => data,
                            _ => &p.data,
                        };
                        product_back(&mut seed, *a, *b, primal, &w);
                    }
                }
                _ => unreachable!("unexpected operation in compact CCSD adjoint"),
            }
        }
        seed
    }
}
