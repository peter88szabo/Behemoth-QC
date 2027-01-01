//! Amplitude response on the complete CCSD manifold.
//!
//! The left vector obeys A^T l = ω l, l^T r = 1. We obtain it from
//! (A^T − ω + r r^T)l = r. The rank-one border fixes normalization
//! and removes the null vector. For first-order wavefunctions use
//! the biorthogonal projector r l^T instead. It enforces l^T r_X=0.
//! None of these projectors shifts a physical excitation.

use super::{
    equations::{Labels, Model},
    spin::Space,
};
use crate::correlation::cc2::plan::{axpy, dot, Id, Op, Panels};
use crate::numeric::krylov::{solve_nonsymmetric, KrylovOptions};
use anyhow::{ensure, Context, Result};

/// Check a full equation residual in hartree or atomic units. In
/// particular do not assess convergence on a preconditioned equation.
pub(super) fn check(v: &[f64], tol: f64, label: &str) -> Result<f64> {
    let s = dot(v, v).sqrt();
    ensure!(
        s.is_finite() && s <= tol,
        "EOM-CCSD {label} residual {s:.3e} exceeds {tol:.3e}"
    );
    Ok(s)
}

/// One Krylov operator. All blocks share the CCSD amplitude Jacobian.
/// For a zero shift this solves the ordinary ground T or Z response.
/// Nonzero shifts require an isolated target and a rank-one border.
pub(super) struct System<'a> {
    pub space: Space,
    pub eps: &'a [f64],
    pub tol: f64,
    pub shift: f64,
    pub border: Option<(&'a [f64], &'a [f64])>,
}
impl System<'_> {
    /// Solve (A−ω+u v^T) x = b, or the real transposed equation.
    /// The diagonal gap floor acts on GMRES preconditioning only.
    pub fn solve(&self, m: &Model, b: &[f64], tr: bool) -> Result<Vec<f64>> {
        let d = self.space.diagonal(self.eps);
        ensure!(
            b.len() == d.len() && b.iter().all(|v| v.is_finite()),
            "invalid EOM-CCSD linear system"
        );
        if dot(b, b) == 0. {
            return Ok(vec![0.; b.len()]);
        }
        let mut diag = d;
        for x in &mut diag {
            *x -= self.shift
        }
        let options = KrylovOptions {
            maximum_iterations: 400,
            gmres_restart: 56,
            relative_tolerance: self.tol,
            maximum_tolerance: self.tol,
        };
        let solution = solve_nonsymmetric(b, &diag, 0.05, options, |x| {
            let mut y = m.apply(self.space, x, tr)?;
            axpy(&mut y, -self.shift, x);
            if let Some((u, v)) = self.border {
                let (u, v) = if tr { (v, u) } else { (u, v) };
                axpy(&mut y, dot(v, x), u);
            }
            Ok(y)
        })
        .context("EOM-CCSD response GMRES")?;
        let r = solution.report;
        ensure!(
            r.maximum_residual <= self.tol && r.relative_residual <= self.tol,
            "EOM-CCSD response at {:.10} Eh failed after {} iterations \
             (maximum {:.3e}, relative {:.3e}). Check for an unresolved state.",
            self.shift,
            r.iterations,
            r.maximum_residual,
            r.relative_residual
        );
        Ok(solution.vector)
    }
}

/// Compute and verify the left root at exactly the right frequency.
/// An unresolved cluster or self-orthogonal root is unsafe for a scalar
/// derivative even when a real Davidson eigenvalue was returned.
pub(super) fn left(
    m: &Model,
    s: Space,
    eps: &[f64],
    r: &[f64],
    w: f64,
    gap: Option<f64>,
    tol: f64,
) -> Result<(Vec<f64>, f64)> {
    if let Some(gap) = gap {
        ensure!(
            gap > 1e-6f64.max(1000. * tol),
            "EOM-CCSD needs an isolated state. Nearest same-spin root is only {gap:.3e} Eh away"
        );
    }
    let system = System {
        space: s,
        eps,
        shift: w,
        border: Some((r, r)),
        tol,
    };
    let mut l = system.solve(m, r, true)?;
    let norm = dot(&l, r);
    ensure!(norm.abs() > 1e-8, "singular left/right EOM-CCSD overlap");
    for x in &mut l {
        *x /= norm
    }
    let cond = dot(&l, &l).sqrt();
    ensure!(
        cond < 1e6,
        "ill-conditioned EOM-CCSD left/right pair (condition {cond:.3e})"
    );
    let mut residual = m.apply(s, &l, true)?;
    axpy(&mut residual, -w, &l);
    let error = check(&residual, 100. * tol * cond.max(1.), "left eigenvector")?;
    Ok((l, error))
}

/// Input and output of the linearized expression dΩ[T](R)=A(T)R.
/// The polarization R has its own five independent spin panels.
#[derive(Clone, Copy)]
pub(super) struct Excitation {
    pub r: Labels,
    pub sigma: Labels,
}
impl Excitation {
    /// Append the product rule once, at matrix level, in dependency
    /// order. Differentiating this suffix with respect to the Hamiltonian
    /// or the ground amplitudes gives δA R, differentiating with respect
    /// to the input r gives A δR. The result is reused for every nucleus.
    pub fn record(m: &mut Model) -> Self {
        let p = &mut m.plan;
        assert_eq!(p.ops.len(), m.end, "EOM-CCSD excitation already recorded");
        let mut d: Vec<Option<Id>> = vec![None; m.end];
        let r = Labels(std::array::from_fn(|_| p.input(Vec::new(), 2)));
        for (i, u) in m.t.0.into_iter().zip(r.0) {
            d[i] = Some(u);
            m.sizes.push(m.sizes[i]);
        }
        for i in 0..m.end {
            let mut terms = Vec::new();
            match p.ops[i].clone() {
                Op::Leaf => continue,
                Op::Sum(sum) => {
                    for (a, j) in sum {
                        if let Some(j) = d[j] {
                            terms.push((a, j))
                        }
                    }
                }
                Op::Perm(x, dim, order) => {
                    if let Some(dx) = d[x] {
                        terms.push((1., p.perm(dx, dim, order)))
                    }
                }
                Op::Pair(x, map) => {
                    if let Some(dx) = d[x] {
                        terms.push((1., p.pair_map(dx, map)));
                    }
                }
                Op::Ladder(mut op) => {
                    // The factor panels are independent of T. In A R the
                    // same ladder operates on the doubles part of R.
                    if let Some(dr) = d[op.doubles] {
                        op.doubles = dr;
                        terms.push((1., p.ri_ladder(op)));
                    }
                }
                Op::Mul(a, mut b) => {
                    if let Some(id) = d[a.id] {
                        let mut da = a;
                        da.id = id;
                        terms.push((1., p.product(da, b)));
                    }
                    if let Some(id) = d[b.id] {
                        b.id = id;
                        terms.push((1., p.product(a, b)))
                    }
                }
                _ => unreachable!("unexpected operation in unshifted CCSD residual"),
            }
            d[i] = match terms.as_slice() {
                [] => None,
                [(1., j)] => Some(*j),
                _ => Some(p.sum(&terms)),
            };
        }
        // Distinct external labels are essential: the compact singlet
        // graph shares spin-flipped blocks, but the left seeds add.
        let sigma = Labels(m.omega.0.map(|i| {
            let j = d[i].expect("missing CCSD excitation term");
            if m.inputs.compact() {
                p.sum(&[(1., j)])
            } else {
                j
            }
        }));
        for op in &p.ops[m.sizes.len()..] {
            let n = match op {
                Op::Perm(x, _, _) => m.sizes[*x],
                Op::Pair(x, map) => map.output(m.sizes[*x]),
                Op::Ladder(x) => m.sizes[x.doubles],
                Op::Sum(terms) => m.sizes[terms[0].1],
                Op::Mul(a, b) => a.m() * b.n(),
                _ => unreachable!("unexpected Jacobian operation"),
            };
            m.sizes.push(n);
        }
        Self { r, sigma }
    }

    /// Evaluate the legacy, fully retained Jacobian action at the
    /// converged right root. Its original workspace guard is unchanged.
    #[cfg(test)]
    pub fn append(m: &mut Model, s: Space, r: &[f64]) -> Result<Self> {
        let equation = Self::record(m);
        let p = &mut m.plan;
        equation.r.write(&mut p.data, s.expand(r, false));
        p.run(m.end..p.ops.len(), 2)?;
        ensure!(
            p.elements() <= m.elements + m.suffix_elements,
            "EOM-CCSD Jacobian workspace undercount"
        );
        Ok(equation)
    }

    /// The right residual in the orthonormal spin basis.
    pub fn project(self, s: Space, p: &Panels) -> Vec<f64> {
        s.project(self.sigma.read(p), true)
    }
}
