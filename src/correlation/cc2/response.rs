//! Stationary ground and excited CC2 and ADC(2) Lagrangians in singles space.
//!
//! Hättig (JCP 118, 7751, 2003), Köhn and Hättig (JCP 119, 5021,
//! 2003), and Tew, Hättig and Graf (PCCP 21, 14063, 2019, Eqs. 1–9).
//! DOI 10.1063/1.1564061, 10.1063/1.1597635, 10.1039/C8CP06952B.
//! We eliminate doubles *before* implicit differentiation. The remaining
//! unknowns are x = t or (t,r,w). Define
//!
//!   Y(x,p) = [Omega(t), sigma(t,r,w)-w r, r.r-1],
//!   L(x,p) = E_CC2 + w + lambda^T Y,
//!
//! where p comprises F_oo, F_vv and integral factors. For a ground state
//! drop r, w and both response constraints. Solve J^T lambda=-E_x.
//! The last column of J contains sigma_w-r, i.e. the doubles part of
//! the left/right normalization. Treating w as fixed loses this term.
//! Energy derivatives are L_p. For each displacement solve J x_X=-Y_p p_X.
//! Contract L'' with (x_X,p_X) and (x_Y,p_Y). No second-order amplitudes
//! or perturbed multipliers are needed. The remaining L_p : p_XY and
//! the RHF contribution belong to the separate orbital Lagrangian.
//!
//! In ADC(2), Sec. 2.2 of Tew et al., omit t and Omega. The MP2
//! contribution is explicit. Symmetry of the full secular matrix fixes
//! the remaining adjoint, leaving one bordered solve per perturbation
//! for the Hessian and none for the gradient.

use super::equations::{Integrals, Leg, Model};
use super::plan::{dot, Id, Panels};
use super::types::{Cc2Options, Cc2Result};
use crate::numeric::krylov::{solve_nonsymmetric, KrylovOptions};
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array2};
#[cfg(any(feature = "openblas", feature = "openblas-src", feature = "intel-mkl"))]
use ndarray_linalg::solve::{FactorizeInto, LUFactorized, ReciprocalConditionNum, Solve};

/// The folded Jacobian is small compared with the space of doubles.
/// Reuse its LU factors for many right hand sides. For a gradient or
/// a large problem only the matrix-vector actions need be evaluated.
enum Solver {
    /// No implicit variables (MP2), or analytical adjoint only (ADC gradient).
    Explicit,
    #[cfg(any(feature = "openblas", feature = "openblas-src", feature = "intel-mkl"))]
    Lu(LUFactorized<ndarray::OwnedRepr<f64>>),
    Iterative(Vec<f64>),
}

/// Offsets into the bordered single-excitation problem. Each row of
/// fields maps a variable panel onto an equally sized residual panel.
struct Constraints {
    fields: Vec<(Id, Id, usize)>,
    objective: Id,
}

impl Constraints {
    /// Reassemble the physical folded equations at the chosen normalized
    /// root. A multiple root has no unique scalar energy derivative.
    fn prepare(model: &mut Model, result: &Cc2Result, opt: &Cc2Options) -> Result<Self> {
        let q = model.space.m();
        let name = model.theory.name();
        let mut fields: Vec<_> = model
            .cluster
            .map(|(t, omega)| (t, omega, q))
            .into_iter()
            .collect();
        let mut objective = model.energy;
        if let Some(i) = result.state {
            let state = &result.roots[i];
            let w = state.excitation_energy;
            if let Some(gap) = result.state_gap {
                ensure!(gap>(50.*opt.tolerance).max(opt.pole_tolerance),
                "{name} root {} is unresolved (nearest gap {gap:.3e} Eh). A scalar state derivative requires an isolated root.",i+1);
            }
            model.fold(&state.singles, w)?;
            let a = model.root.unwrap();
            let res = &model.plan.data[a.residual];
            let norm = model.plan.data[a.norm][0];
            let e = dot(res, res).sqrt();
            ensure!(e.is_finite() && e<=100.*opt.tolerance && (norm-1.).abs()<1e-8,
           "{name} state {} has folded residual {e:.3e} Eh or inconsistent normalization ({norm:.8}). Tighten the eigensolver or check for a doubles pole.",i+1);
            fields.extend([(a.r, a.residual, q), (a.w, a.norm, 1)]);
            objective = a.total;
        } else if model.root.is_some() {
            // A spectrum need not change the surface selected for differentiation.
            model.truncate_to_ground();
        }
        Ok(Self { fields, objective })
    }
    /// Number of scalar real unknowns (and equations) in this gauge.
    fn len(&self) -> usize {
        self.fields.iter().map(|x| x.2).sum()
    }

    /// Place variables for a forward sweep, or left multipliers for a
    /// reverse sweep. The ordering is t, then r, then the scalar frequency.
    fn seed(&self, d: &mut Panels, x: &[f64], transpose: bool) {
        let mut a = 0;
        for &(var, res, size) in &self.fields {
            d[if transpose { res } else { var }] = x[a..a + size].to_vec();
            a += size;
        }
        debug_assert_eq!(a, x.len());
    }

    /// Collect the residuals of the forward action or the cotangents of
    /// its transpose. A structurally absent panel is exactly zero.
    fn read(&self, d: &Panels, transpose: bool) -> Vec<f64> {
        let mut result = Vec::with_capacity(self.len());
        for &(var, res, size) in &self.fields {
            let v = &d[if transpose { var } else { res }];
            if v.is_empty() {
                result.resize(result.len() + size, 0.)
            } else {
                assert_eq!(v.len(), size);
                result.extend(v);
            }
        }
        result
    }

    /// Exact nonsymmetric J or J^T action without building any J_22.
    fn apply(&self, m: &Model, x: &[f64], transpose: bool) -> Result<Vec<f64>> {
        let mut d = m.plan.empty();
        self.seed(&mut d, x, transpose);
        let y = if transpose {
            m.plan.reverse(d, None)?
        } else {
            m.plan.forward(d)?
        };
        Ok(self.read(&y, transpose))
    }
}

impl Solver {
    /// One factorization is cheaper than many repeated Krylov solves for
    /// small Hessians. In the iterative route use the orbital gap for T_1,
    /// the frequency-shifted gap for R_1 and unity for the normalization row.
    fn new(m: &Model, c: &Constraints, columns: usize) -> Result<Self> {
        if c.len() == 0 || (m.cluster.is_none() && columns == 0) {
            return Ok(Self::Explicit);
        }
        #[cfg(any(feature = "openblas", feature = "openblas-src", feature = "intel-mkl"))]
        if c.len() <= (24 * (columns + 1)).min(640) {
            let n = c.len();
            let mut a = Array2::zeros((n, n));
            let mut x = vec![0.; n];
            for i in 0..n {
                x[i] = 1.;
                let y = c.apply(m, &x, false)?;
                for (j, &v) in y.iter().enumerate() {
                    a[(j, i)] = v;
                }
                x[i] = 0.;
            }
            let lu = a.factorize_into().with_context(|| {
                format!(
                    "singular folded {} response. Check root isolation",
                    m.theory.name()
                )
            })?;
            let rc = lu.rcond()?;
            ensure!(rc>1e-12 && rc.is_finite(),"ill-conditioned folded {} response (reciprocal condition estimate {rc:.3e}). Check orbital gaps and root isolation",m.theory.name());
            return Ok(Self::Lu(lu));
        }
        let q = m.space.m();
        let gap = |i: usize| m.plan.data[m.gap][i * q + i];
        let mut diag = Vec::with_capacity(c.len());
        if m.cluster.is_some() {
            diag.extend((0..q).map(gap));
        }
        if let Some(a) = m.root {
            let w = m.plan.data[a.w][0];
            for i in 0..q {
                diag.push(gap(i) - w);
            }
            diag.push(1.);
        }
        debug_assert_eq!(diag.len(), c.len());
        Ok(Self::Iterative(diag))
    }

    /// Solve J x = -b or J^T x = -b. Only the GMRES preconditioner has
    /// a small denominator floor. The *original* residual is checked
    /// after assembling all contributions to the tangent or adjoint.
    fn solve(
        &self,
        m: &Model,
        c: &Constraints,
        mut b: Vec<f64>,
        tr: bool,
        tol: f64,
    ) -> Result<Vec<f64>> {
        for a in &mut b {
            *a = -*a;
        }
        match self {
            Self::Explicit => {
                ensure!(
                    b.is_empty(),
                    "unexpected implicit response for an explicit energy"
                );
                Ok(b)
            }
            #[cfg(any(feature = "openblas", feature = "openblas-src", feature = "intel-mkl"))]
            Self::Lu(lu) => {
                let rhs = ndarray::ArrayView1::from(&b);
                Ok(if tr {
                    lu.solve_t(&rhs)?
                } else {
                    lu.solve(&rhs)?
                }
                .to_vec())
            }
            Self::Iterative(diag) => {
                let options = KrylovOptions {
                    maximum_iterations: 400,
                    gmres_restart: 60,
                    relative_tolerance: tol,
                    maximum_tolerance: tol,
                };
                let y = solve_nonsymmetric(&b, diag, 0.05, options, |x| c.apply(m, x, tr))?;
                let report = y.report;
                ensure!(report.maximum_residual<=tol && report.relative_residual<=tol,"{} response GMRES failed after {} iterations (maximum {:.3e}, relative {:.3e}). Check for an unresolved root.",m.theory.name(),report.iterations, report.maximum_residual, report.relative_residual);
                Ok(y.vector)
            }
        }
    }
}

/// The stationary primitive coefficients apply to F_oo and F_vv in the
/// *full* MO space, and to triangular *active* pair rows of the two
/// interaction factors. For conventional integrals B=I is constant.
pub(super) struct Weights {
    pub fock: Array2<f64>,
    pub left: Array2<f64>,
    pub right: Option<Array2<f64>>,
}

/// One factor variation in the three ordered blocks expected by the plan.
fn insert(m: &Model, d: &mut Panels, leg: Leg, factor: &Array2<f64>) {
    let [ov, vv, oo] = m.space.blocks(factor);
    d[leg.ov] = ov;
    d[leg.vv] = vv;
    d[leg.oo] = oo;
}

/// Largest component of the original equations, with a nonfinite
/// component counted as failure rather than masked by f64::max.
fn residual(x: &[f64], tol: f64, name: &str, label: &str) -> Result<f64> {
    let v = x.iter().map(|a| a.abs()).fold(0., f64::max);
    ensure!(
        x.iter().all(|a| a.is_finite()) && v <= tol,
        "{name} {label} residual {v:.3e} exceeds target {tol:.3e}"
    );
    Ok(v)
}

/// Fixed Lagrangian and all first-order solutions used while the
/// nuclear and field perturbations are traversed. Only the input
/// variations are retained, never whole derivative plans per atom.
pub(super) struct Stationary {
    constraints: Constraints,
    solver: Solver,
    bar: Panels,
    history: Vec<Panels>,
    frozen: usize,
    tol: f64,
    pub adjoint_residual: f64,
    pub tangent_residual: f64,
}

/// Exact adjoint for a symmetric, folded ADC(2) root. Write d for the
/// eliminated doubles and Y for the singles equation. Then Y_r is
/// symmetric, Y_r r = 0 and r^T Y_w = -(r^T r + d^T d). Stationarity of
/// E_MP2 + w + lambda^T Y + mu(r^T r - 1) gives lambda=r/(r.r+d.d)
/// and mu=0. The ground energy has no constraint multipliers.
fn adc_adjoint(m: &Model) -> Result<Vec<f64>> {
    let Some(a) = m.root else { return Ok(vec![]) };
    let values = &m.plan.data;
    let (r, d) = (&values[a.r], &values[a.doubles]);
    let norm = dot(r, r) + dot(d, d);
    ensure!(
        norm.is_finite() && norm > 0.,
        "invalid full ADC(2) state norm"
    );
    let mut lambda: Vec<_> = r.iter().map(|x| x / norm).collect();
    lambda.push(0.);
    Ok(lambda)
}

impl Stationary {
    /// Form all left multipliers once at the reference. CC2 needs
    /// the bordered transpose solve. ADC uses the analytical full norm.
    /// The original stationarity equations are checked for both.
    pub fn new(
        m: &mut Model,
        result: &Cc2Result,
        opt: &Cc2Options,
        columns: usize,
    ) -> Result<Self> {
        let constraints = Constraints::prepare(m, result, opt)?;
        let solver = Solver::new(m, &constraints, columns)?;
        let tol = (0.1 * opt.tolerance).clamp(1e-12, 1e-9);
        let mut objective = m.plan.empty();
        objective[constraints.objective] = vec![1.];
        let lambda = if m.cluster.is_none() {
            adc_adjoint(m)?
        } else {
            let b = constraints.read(&m.plan.reverse(objective.clone(), None)?, true);
            solver.solve(m, &constraints, b, true, tol)?
        };
        constraints.seed(&mut objective, &lambda, true);
        let bar = m.plan.reverse(objective, None)?;
        let adjoint_residual = residual(
            &constraints.read(&bar, true),
            (10. * tol).max(if m.cluster.is_none() {
                opt.tolerance
            } else {
                0.
            }),
            m.theory.name(),
            "adjoint",
        )?;
        Ok(Self {
            constraints,
            solver,
            bar,
            history: Vec::with_capacity(columns),
            frozen: opt.frozen_occupied_orbitals,
            tol,
            adjoint_residual,
            tangent_residual: 0.,
        })
    }

    /// Undo tensor packing and take the symmetric Fock derivative. In the
    /// conventional case only the symmetric part of dL/dG can contribute
    /// because (pq|rs)=(rs|pq). In RI the two factors are inequivalent.
    pub fn weights(&self, m: &Model, fit: bool) -> Weights {
        let s = m.space;
        let p = m.input;
        let f = self.frozen;
        let mut fock = Array2::zeros((f + s.n(), f + s.n()));
        for (id, a, n) in [(p.oo, f, s.o), (p.vv, f + s.o, s.v)] {
            let z = &self.bar[id];
            if !z.is_empty() {
                for i in 0..n {
                    for j in 0..n {
                        fock[(i + a, j + a)] = 0.5 * (z[i * n + j] + z[j * n + i]);
                    }
                }
            }
        }
        let (mut left, right) = match p.integrals {
            Integrals::Direct(data) => (data.collect(s, &self.bar), None),
            Integrals::Factors(a, b) => (
                s.collect(a, &self.bar),
                fit.then(|| s.collect(b, &self.bar)),
            ),
        };
        if !fit {
            left = (&left + &left.t()) * 0.5;
        }
        Weights { fock, left, right }
    }

    /// Add the electronic curvature for one nuclear or field displacement.
    /// Its primitive directions already contain the first RHF orbital
    /// response. Compute only one orientation of each symmetric mixed
    /// element, evaluating L'' through a forward-over-reverse product.
    pub fn direction(
        &mut self,
        m: &Model,
        df: &Array2<f64>,
        da: &Array2<f64>,
        db: Option<&Array2<f64>>,
        h: &mut Array2<f64>,
    ) -> Result<()> {
        let x = self.history.len();
        let f = self.frozen;
        let o = f + m.space.o;
        let p = m.input;
        let mut d = m.plan.empty();
        d[p.oo] = df.slice(s![f..o, f..o]).iter().copied().collect();
        d[p.vv] = df.slice(s![o.., o..]).iter().copied().collect();
        match p.integrals {
            Integrals::Direct(data) => data.insert(m.space, &mut d, da),
            Integrals::Factors(a, b) => {
                insert(m, &mut d, a, da);
                if let Some(change) = db {
                    insert(m, &mut d, b, change);
                }
            }
        }
        let c = &self.constraints;
        let mut tangent = m.plan.forward(d)?;
        if c.len() > 0 {
            let b = c.read(&tangent, false);
            let dx = self.solver.solve(m, c, b, false, self.tol)?;
            c.seed(&mut tangent, &dx, false);
            tangent = m.plan.forward(tangent)?;
        }
        let error = residual(
            &c.read(&tangent, false),
            10. * self.tol,
            m.theory.name(),
            "right response",
        )?;
        self.tangent_residual = self.tangent_residual.max(error);
        let mixed = m
            .plan
            .reverse(m.plan.empty(), Some((&tangent, &self.bar)))?;
        for (i, panel) in tangent.iter_mut().enumerate() {
            if !matches!(m.plan.ops[i], super::plan::Op::Leaf) {
                *panel = vec![];
            }
        }
        self.history.push(tangent);
        for (y, earlier) in self.history.iter().enumerate() {
            let v = mixed
                .iter()
                .zip(earlier)
                .map(|(a, b)| dot(a, b))
                .sum::<f64>();
            ensure!(
                v.is_finite(),
                "non-finite {} response curvature ({x},{y})",
                m.theory.name()
            );
            h[(x, y)] += v;
            if y != x {
                h[(y, x)] += v;
            }
        }
        Ok(())
    }
}
