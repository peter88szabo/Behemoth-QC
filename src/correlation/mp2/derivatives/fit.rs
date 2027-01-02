//! Nuclear derivatives of the perturbative correlation fit on HF and KS references.
//!
//! The RI energy and adjoints follow Hättig, Hellweg & Köhn, Phys. Chem.
//! Chem. Phys. 8, 1159 (2006), doi:10.1039/B515355G, Eqs. 1–10, DiStasio
//! et al., J. Comput. Chem. 28, 839 (2007), doi:10.1002/jcc.20604, and
//! Bozkaya, J. Chem. Phys. 141, 124108 (2014), doi:10.1063/1.4896235
//! (erratum doi:10.1063/1.4903269). The second derivatives here follow
//! by differentiating the stationary fit and its metric equation.
//!
//! B is the raw packed (μν|P) matrix, V the Coulomb metric,
//! T=M^t B and U=T V^+. The fixed-amplitude part of the Lagrangian is
//! Tr(H T V^+ T^t). H is the symmetric spin-projected amplitude, including
//! both opposite-spin orders. At full rank the adjoints are
//! B_bar=2 M H U and V_bar=−U^t H U. A displacement also changes U.
//! For R_X=T_X−U V_X the remaining explicit curvature is
//! 2 Tr(H R_X V^{-1} R_Y^t). With a truncated metric the retained
//! eigenspace moves as well. The shared spectral solver differentiates
//! that subspace with the energy's fixed local rank and diagonal scaling.

use super::{first::Transform, sym, Mat, Reference, State};
use crate::hamiltonian::hartree_fock::hessian::RiIntegralMotion;
use crate::integrals::{
    hessian::{RiDerivativeEngine, RiHessianEngine},
    ri_auxiliary_basis::RiAuxiliaryBasis,
    ri_metric::CoulombMetricFactor,
    ri_three_center::build_ri_coulomb_integrals,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};

/// The correlation pair operator has its own fit, independent of whether
/// the reference Fock matrix uses conventional integrals or RI-JK.
pub(super) struct Fit {
    pub(super) aux: RiAuxiliaryBasis,
    pub(super) b: Mat,
    pub(super) metric: CoulombMetricFactor,
}

/// The raw MO factors T, metric solutions U and adjoints H U replace
/// every (packed AO pair, excitation) panel. Only U_X is retained for
/// each nucleus and Cartesian component. A field has no explicit B_X.
pub(super) struct Motion {
    local: RiIntegralMotion,
    t: Mat,
    u: Mat,
    hu: Mat,
    // Nuclear directions are read in Cartesian order after the explicit
    // curvature is complete. Release a solution as each packed doubles
    // row replaces it. The three electric perturbations need no U_X.
    du: std::vec::IntoIter<Mat>,
}

impl Fit {
    /// Factor V in the same representation as the unwhitened correlation
    /// integrals. A discontinuous change of rank has no smooth derivative.
    pub fn new(mol: &Molecule, r: &Reference, aux: RiAuxiliaryBasis) -> Result<Self> {
        let raw = build_ri_coulomb_integrals(mol, &aux, aux.representation())?;
        let metric = CoulombMetricFactor::factor(&raw.metric)?;
        metric.validate_derivative_domain()?;
        let b = raw.three_center.into_pair_matrix();
        ensure!(
            b.dim() == (r.nao() * (r.nao() + 1) / 2, metric.dimension()),
            "RI-PT2 fit and orbital dimensions do not match"
        );
        Ok(Self { aux, b, metric })
    }

    /// Apply B V^+ B^t to arbitrary packed AO pair columns. Both spin
    /// channels see the same fit, including when forming mixed-spin pairs.
    pub fn apply(&self, r: &Reference, x: &Mat) -> Result<Mat> {
        let t = r.l.matmul_views(x.t(), self.b.view());
        let u = self.metric.apply_inverse_right(&t)?;
        Ok(r.l.matmul_views(self.b.view(), u.t()))
    }

    /// Compute T=M^t B from individual symmetric AO potentials, preserving
    /// the unique-pair convention. This works identically for B_X.
    pub(super) fn transform(&self, x: &Transform, b: &Mat) -> Mat {
        x.forward(b.ncols(), |q, p| b[(p, q)]).reversed_axes()
    }

    /// One moving-orbital derivative without forming M, M_X or g_X M.
    /// Write D_X=M_X^t B, T_X=M^t B_X and U_X=(T V^+)_X at fixed M.
    /// Then G_X = (T_X+D_X)U^t + T U_X^t + U D_X^t. Group the two
    /// explicit derivative legs, one orbital cross term and the bilinear
    /// variation of M into the weight to be contracted with rotation Y.
    /// Both XY and YX are accumulated in assembly, hence only one copy
    /// of the orbital terms. Nuclear entries use Eh/bohr, field entries
    /// use Eh per atomic unit of field. Truncated metrics retain the
    /// moving-subspace derivative in U_X from the spectral solver.
    pub(super) fn motion(
        &self,
        r: &Reference,
        state: &State,
        m: &mut Motion,
        x: usize,
        dx: &[Mat],
    ) -> Result<(Mat, Vec<Mat>)> {
        let c = Transform::new(r, &state.spins);
        let leg = Transform::with_leg(r, &state.spins, Some(dx));
        let delta = c.orbital_change(&leg, &self.b);
        let cross = r.l.matmul_views(delta.view(), m.u.t());
        let mut dg = &cross + &cross.t();
        drop(cross);
        let mut direction = self.metric.apply_inverse_right(&delta)?;
        let mut weights = leg.pullback(&self.b, m.hu.t(), 1.);
        if let Some(ux) = m.du.next() {
            let (bx, _) = m.local.direction(x);
            let tx = self.transform(&c, &bx);
            dg += &r.l.matmul_views(tx.view(), m.u.t());
            dg += &r.l.matmul_views(m.t.view(), ux.t());
            direction.scaled_add(2., &ux);
            for (dest, add) in weights.iter_mut().zip(c.pullback(&bx, m.hu.t(), 2.)) {
                *dest += &add;
            }
        }
        let z = r.l.matmul(&state.doubles.h, &direction);
        for (dest, add) in weights.iter_mut().zip(c.pullback(&self.b, z.t(), 1.)) {
            *dest += &add;
        }
        Ok((sym(&dg), weights))
    }

    /// Add the explicit derivative of the fitted integral term (Eh/bohr).
    /// If h is supplied it receives the pure second derivative (Eh/bohr²)
    /// and the returned first-order data also enter the orbital and
    /// amplitude equations. The gradient-only path allocates no Hessian jets.
    pub fn derivatives(
        &self,
        mol: &Molecule,
        r: &Reference,
        state: &State,
        g: &mut [[f64; 3]],
        h: Option<&mut Mat>,
    ) -> Result<Option<Motion>> {
        let nc = if h.is_some() { g.len() * 3 } else { 0 };
        let c = Transform::new(r, &state.spins);
        if c.m == 0 {
            return Ok(None);
        }
        let weight = |z: &Mat| r.l.matmul(&state.doubles.h, z) * 2.;
        let t = self.transform(&c, &self.b);
        let metric = &self.metric;
        let (u, bar_v, mut spectral) = if metric.rank() == metric.dimension() {
            let u = metric.apply_inverse_right(&t)?;
            let v = r.l.matmul_views(u.t(), weight(&u).view()) * (-0.5);
            (u, v, None)
        } else {
            let sp = metric.spatial_inverse_weighted(&t, nc, weight)?;
            (sp.solution(), sp.adjoint(), Some(sp))
        };
        let hu = r.l.matmul(&state.doubles.h, &u);
        let mut bar_b = c.reverse_columns(&hu);
        bar_b *= 2.;
        let rep = self.aux.representation();
        let Some(h) = h else {
            RiIntegralMotion::contract(
                &mut RiDerivativeEngine::<0, 0>::new(mol, &self.aux, rep)?,
                r.nao(),
                None,
                &bar_b,
                &bar_v,
                g,
                &mut Mat::zeros((0, 0)),
            )?;
            return Ok(None);
        };
        let local = RiIntegralMotion::contract(
            &mut RiHessianEngine::new(mol, &self.aux, rep)?,
            r.nao(),
            None,
            &bar_b,
            &bar_v,
            g,
            h,
        )?;
        drop((bar_b, bar_v));
        let mut du = Vec::with_capacity(nc);
        let mut retained = Vec::new();
        // Full rank: <2 H R_X, U_Y> is exactly the whitened bilinear
        // form. Reuse U_Y for the orbital weights and accumulate one
        // Hessian triangle immediately. There are no additional all-X
        // left and right panels. For a changing retained eigenspace,
        // carry its own residuals and the eigenvector correction.
        for x in 0..nc {
            let (bx, vx) = local.direction(x);
            let tx = self.transform(&c, &bx);
            drop(bx);
            let (weighted, history) = if let Some(sp) = spectral.as_mut() {
                let (ux, white) = sp.direction(x, &vx, &tx)?.response(&tx);
                du.push(ux);
                let w = weight(&white);
                retained.push(white);
                (w, &retained)
            } else {
                let rx = tx - r.l.matmul(&u, &vx);
                let w = weight(&rx);
                du.push(metric.apply_inverse_right(&rx)?);
                (w, &du)
            };
            for (y, other) in history.iter().enumerate() {
                let add = super::dot(&weighted, other);
                h[(x, y)] += add;
                if x != y {
                    h[(y, x)] += add;
                }
            }
        }
        if let Some(sp) = spectral {
            sp.complete(h);
        }
        Ok(Some(Motion {
            local,
            t,
            u,
            hu,
            du: du.into_iter(),
        }))
    }
}
