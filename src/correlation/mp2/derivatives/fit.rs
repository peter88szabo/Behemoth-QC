//! Nuclear derivatives of the correlation fit on a conventional HF reference.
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

use super::{Mat, Reference, State};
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

/// The compact centre derivatives and U_X are enough to generate one
/// (B V^+ B^t)_X M on demand. No four-index fitted operator is stored.
pub(super) struct Motion {
    local: RiIntegralMotion,
    u: Mat,
    du: Vec<Mat>,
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

    /// Return g_X M at constant M. The X derivative on the ket is
    /// included in U_X. Changes to the MO products are handled separately.
    pub fn direction(&self, r: &Reference, motion: &Motion, x: usize) -> Mat {
        let (bx, _) = motion.local.direction(x);
        r.l.matmul_views(bx.view(), motion.u.t())
            + r.l.matmul_views(self.b.view(), motion.du[x].t())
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
        let m = &state.m;
        let weight = |z: &Mat| r.l.matmul(&state.doubles.h, z) * 2.;
        let t = r.l.matmul_views(m.t(), self.b.view());
        let metric = &self.metric;
        let (u, bar_v, mut spectral) = if metric.rank() == metric.dimension() {
            let u = metric.apply_inverse_right(&t)?;
            let v = r.l.matmul_views(u.t(), weight(&u).view()) * (-0.5);
            (u, v, None)
        } else {
            let sp = metric.spatial_inverse_weighted(&t, nc, weight)?;
            (sp.solution(), sp.adjoint(), Some(sp))
        };
        let bar_b = r.l.matmul(m, &weight(&u));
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
        drop((bar_b, bar_v, t));
        let mut du = Vec::with_capacity(nc);
        let mut rhs = Mat::zeros((nc, m.ncols() * metric.rank()));
        let mut lhs = Mat::zeros(rhs.dim());
        for x in 0..nc {
            let (bx, vx) = local.direction(x);
            let tx = r.l.matmul_views(m.t(), bx.view());
            let (ux, white) = if let Some(sp) = spectral.as_mut() {
                sp.direction(x, &vx, &tx)?.response(&tx)
            } else {
                let rx = tx - r.l.matmul(&u, &vx);
                let white = metric.whiten_rows(&rx)?;
                let ux = metric
                    .solve_from_whitened_rhs(white.t().to_owned())?
                    .t()
                    .to_owned();
                (ux, white)
            };
            du.push(ux);
            // Flatten in logical row order even when BLAS returns a
            // column-major view. Weight and raw rows must stay aligned.
            let weighted = weight(&white);
            for ((i, j), &v) in white.indexed_iter() {
                let k = i * metric.rank() + j;
                rhs[(x, k)] = v;
                lhs[(x, k)] = weighted[(i, j)];
            }
        }
        if let Some(sp) = spectral {
            sp.complete(h);
        }
        let add = r.l.matmul_views(lhs.view(), rhs.t());
        h.scaled_add(0.5, &add);
        h.scaled_add(0.5, &add.t());
        Ok(Some(Motion { local, u, du }))
    }
}
