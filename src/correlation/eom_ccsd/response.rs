//! Stationary EOM-EE-CCSD derivatives on the moving, orthonormal MO frame.
//!
//! J. F. Stanton and J. Gauss, J. Chem. Phys. 100, 4695 (1994),
//! DOI 10.1063/1.466253, and K. K. Baeck, ibid. 112, 1 (2000),
//! DOI 10.1063/1.480555 (reduced orbital spaces).
//!
//! Use p=(F_oo,F_vv,(pq|rs)), with the frozen-core constraint handled by
//! the orbital response. Ω(T,p)=0, A=Ω_T, Ar=ωr, A^T l=ωl and l^T r=1.
//!
//! L = E_corr + ω + z^T Ω + l^T (Ar − ωr).
//! A_singlet^T z = − E_T − (l^T Ar)_T, at fixed l,r.
//!
//! The left and right vectors may be triplets, but the amplitude response
//! is always singlet for a spin-independent perturbation of closed shells.
//! A single reverse sweep of L gives the primitive gradients.

use super::{
    compact::Pull,
    driver::Solution,
    jacobian::{self, check, System},
    spin::Space,
    EomOptions, EomSpin,
};
use crate::correlation::cc2::plan::{axpy, Panels};
use anyhow::Result;
use ndarray::Array2;

/// The stationary electronic weights before orbital and Pulay terms.
pub(super) struct Stationary {
    bar: Panels,
    frozen: usize,
    pub adjoint_residual: f64,
}

/// Ground T or Z response on the canonical CCSD reference.
fn ground(sol: &Solution, tol: f64) -> System<'_> {
    System {
        space: Space {
            spin: EomSpin::Singlet,
            ..sol.space
        },
        eps: &sol.eps,
        tol,
        shift: 0.,
        border: None,
    }
}

impl Stationary {
    /// Form the Lagrangian at one geometry. The same amplitudes and
    /// normalized right vector are used for energy and derivatives.
    pub fn new(sol: &mut Solution, opt: &EomOptions) -> Result<Self> {
        let tol = (0.1 * opt.tolerance).clamp(1e-12, 1e-9);
        let mut adjoint_residual = 0f64;
        let mut triples = sol.triples.take();
        let mut seed = if let Some(t) = &mut triples {
            std::mem::take(&mut t.seed)
        } else {
            sol.model.plan.empty()
        };
        if let Some(i) = sol.result.state {
            let s = sol.space;
            let w = sol.result.roots[i].ccsd_excitation_energy;
            let r = sol.right.as_deref().unwrap();
            let (left, error) = if let Some(t) = &triples {
                (t.left.clone(), t.error)
            } else {
                jacobian::left(&sol.model, s, &sol.eps, r, w, sol.result.state_gap, tol)?
            };
            adjoint_residual = error;
            if let Some(schedule) = &sol.model.schedule {
                // Record the selected right vector in the compact graph.
                // Its contraction with the left vector seeds the gradient.
                let equation = {
                    let eq = schedule.equation.expect("missing selected state equation");
                    let p = &mut sol.model.plan;
                    eq.r.write(&mut p.data, s.expand(r, false));
                    schedule.evaluate(p, sol.model.end..p.ops.len())?;
                    eq
                };
                let mut residual = equation.project(s, &sol.model.plan.data);
                axpy(&mut residual, -w, r);
                check(
                    &residual,
                    2. * opt.tolerance.max(1e-11),
                    "right eigenvector",
                )?;
                seed.resize_with(sol.model.plan.ops.len(), Vec::new);
                equation.sigma.write(&mut seed, s.expand(&left, true));
            } else {
                // The star correction has already added l^T A v and
                // its explicit derivatives to the primitive seed.
                let weight = triples.as_ref().map_or(left.as_slice(), |a| &a.weight);
                sol.model.add_bilinear(&mut seed, s, weight, r)?;
            }
        }
        let m = &sol.model;
        let ground = ground(sol, tol);
        let s = ground.space;
        drop(triples);
        seed[m.energy] = vec![1.];
        let mut rhs = if let Some(schedule) = &m.schedule {
            let partial = schedule.reverse(&m.plan, seed.clone(), Pull::Cluster);
            s.project(m.t.read(&partial), false)
        } else {
            let partial = m.plan.reverse(seed.clone(), None)?;
            s.project(m.t.read(&partial), false)
        };
        for x in &mut rhs {
            *x = -*x
        }
        let z = ground.solve(m, &rhs, true)?;
        m.omega.write(&mut seed, s.expand(&z, true));
        let m = &mut sol.model;
        let bar = if let Some(schedule) = &m.schedule {
            let pull = Pull::Primitives(std::mem::take(&mut m.plan.data));
            schedule.reverse(&m.plan, seed, pull)
        } else {
            m.plan.reverse(seed, None)?
        };
        let error = check(
            &s.project(m.t.read(&bar), false),
            tol * 10.,
            "cluster adjoint",
        )?;
        Ok(Self {
            bar,
            frozen: opt.frozen_occupied_orbitals,
            adjoint_residual: adjoint_residual.max(error),
        })
    }

    /// Convert the primitive adjoints into a Fock density and either a pair
    /// density or two fitting weights. Consume the graph weights before
    /// the orbital response to avoid keeping their storage alive.
    pub fn weights(self, sol: &mut Solution) -> (Array2<f64>, Array2<f64>, Option<Array2<f64>>) {
        sol.right = None;
        sol.model.inputs.weights(&self.bar, self.frozen)
    }
}
