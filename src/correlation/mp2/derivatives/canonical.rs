//! Shared closed-shell orbital and integral curvature for scalar functions
//! of canonical orbital energies, one-electron diagonals and MO pair ERIs.
//!
//! The post-SCF part supplies its first derivatives at the reference.
//! Keep those weights fixed in this file. For a nonlinear observable its
//! additional curvature in primitive space must be supplied by the caller
//! using the first variations delivered to the callback. This is the split
//! of the chain rule between the orbital and amplitude responses. No MP2 amplitudes
//! or MP2 energy are involved. We share the nonvariational SCF Lagrangian,
//! moving-grid contractions and analytic RI response from this module.

use super::{
    apply_pairs,
    assembly::orbital_weight,
    dot,
    orbitals::{self, expand, project, Bare, Response, Xc},
    pairs::pair,
    sym, Mat, Reference, RhfOptions, Spin,
};
use crate::hamiltonian::hartree_fock::hessian::{ks::OrbitalKernel, operator::Kernel};
use crate::integrals::{
    hessian::{correlated, one_electron_derivatives, position_response, IntegralHessianOptions},
    range_separated::CoulombKernel,
    ri_jk::InCoreRiJk,
};
use crate::molecule::Molecule;
use crate::numeric::memory::MemoryBudget;
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array1};

pub(crate) mod ri;
pub(crate) mod subspace;

/// Extended matrix in nuclear and electric-field coordinates, together
/// with the worst residuals of the forward and transpose orbital solves.
pub(crate) struct Curvature {
    pub gradient: Vec<[f64; 3]>,
    pub matrix: Mat,
    pub cphf_residual: f64,
    pub z_residual: f64,
}

/// Unique product map M_{mu nu,ij} or its first variation. The two
/// different off-diagonal AO orders must both be summed. Unlike an
/// occupied-virtual transition, a general pair may have i=j.
fn products(c: &Mat, pairs: &[(usize, usize)], change: Option<&Mat>) -> Mat {
    let n = c.nrows();
    let np = pair(n, 0);
    let mut m = Mat::zeros((np, pairs.len()));
    for a in 0..n {
        for b in 0..=a {
            let mut r = m.row_mut(pair(a, b));
            let row = r.as_slice_mut().unwrap();
            let mut add = |a: usize, b: usize, l: &Mat, r: &Mat| {
                for (&(i, j), val) in pairs.iter().zip(row.iter_mut()) {
                    *val += l[(a, i)] * r[(b, j)];
                }
            };
            let mut term = |a, b| {
                if let Some(dc) = change {
                    add(a, b, dc, c);
                    add(a, b, c, dc);
                } else {
                    add(a, b, c, c);
                }
            };
            term(a, b);
            if a != b {
                term(b, a);
            }
        }
    }
    m
}

/// Transpose of the two product variations, in U coordinates (C_X=C U).
/// An optional first-order spectator leg supplies the mixed product term.
fn pullback(r: &Reference, b: &Mat, leg: &Mat, pairs: &[(usize, usize)]) -> Mat {
    let n = r.nao();
    let c = r.spins[0].c;
    let mut g = Mat::zeros((n, n));
    for a in 0..n {
        for b0 in 0..=a {
            let row = b.row(pair(a, b0));
            let row = row.as_slice().unwrap();
            let mut term = |a: usize, b: usize| {
                for (&(i, j), &h) in pairs.iter().zip(row) {
                    g[(a, i)] += h * leg[(b, j)];
                    g[(b, j)] += h * leg[(a, i)];
                }
            };
            term(a, b0);
            if a != b0 {
                term(b0, a);
            }
        }
    }
    r.l.matmul_views(c.t(), g.view())
}

/// A fixed pair-density contraction H:(M^T G M). Keep only the
/// requested columns of M. For RI-GW these are the (pp), (ii), (pi)
/// needed for h_pp + sum_i [2(pp|ii)-(pi|pi)] on solved levels p.
struct Pairs<'a> {
    h: &'a Mat,
    pairs: &'a [(usize, usize)],
    potential: Mat,
    bar: Mat,
    separated: bool,
}
impl<'a> Pairs<'a> {
    /// Assemble the two identical contributions to dL/dM.
    fn new(
        r: &Reference,
        ops: &Response,
        m: &Mat,
        h: &'a Mat,
        pairs: &'a [(usize, usize)],
    ) -> Result<Self> {
        Self::with_operator(r, ops, m, h, pairs, false)
    }

    /// A range-separated exchange adjoint is an independent scalar of
    /// the same orbital products. Keep its radial operator fixed through
    /// the Z-vector and every tangent. Bare PT2 uses the original branch.
    fn with_operator(
        r: &Reference,
        ops: &Response,
        m: &Mat,
        h: &'a Mat,
        pairs: &'a [(usize, usize)],
        separated: bool,
    ) -> Result<Self> {
        let potential = Self::apply(r, ops, separated, m)?;
        let bar = r.l.matmul(&potential, h) * 2.;
        Ok(Self {
            h,
            pairs,
            potential,
            bar,
            separated,
        })
    }

    /// Return the weighted exchange or ordinary Coulomb pair potential.
    fn apply(r: &Reference, ops: &Response, separated: bool, m: &Mat) -> Result<Mat> {
        if separated {
            let g = ops
                .kernel
                .weighted_exchange()
                .context("missing weighted exchange ERIs")?;
            super::apply_packed_pairs(r, g, m)
        } else {
            apply_pairs(r, ops, None, m)
        }
    }

    /// Return the total first-order MO ERIs. Add the orbital weight
    /// that accounts for their mixed derivative in the linear scalar.
    /// See pairs::motion for the corresponding transition-only formula.
    #[allow(clippy::too_many_arguments)]
    fn direction(
        &self,
        r: &Reference,
        ops: &Response,
        m: &Mat,
        dm: &Mat,
        dc: &Mat,
        mut gx: Mat,
        weight: &mut Mat,
    ) -> Result<(Mat, f64)> {
        let cross = r.l.matmul_views(dm.t(), self.potential.view());
        let mut dg = r.l.matmul_views(m.t(), gx.view());
        // The fixed-orbital part of the first derivative is available
        // before adding the two moving MO coefficient terms.
        let fixed = dot(&dg, self.h);
        dg += &cross;
        dg += &cross.t();
        drop(cross);
        gx *= 2.;
        gx += &Self::apply(r, ops, self.separated, dm)?;
        *weight += &pullback(r, &r.l.matmul(&gx, self.h), r.spins[0].c, self.pairs);
        weight.scaled_add(0.5, &pullback(r, &self.bar, dc, self.pairs));
        // Project both pair labels onto their symmetric part in place.
        // Another complete (MO pair)^2 array would be live alongside
        // the accumulated orbital response at this point.
        for i in 0..dg.nrows() {
            for j in 0..i {
                let v = 0.5 * (dg[(i, j)] + dg[(j, i)]);
                dg[(i, j)] = v;
                dg[(j, i)] = v;
            }
        }
        Ok((dg, fixed))
    }
}
