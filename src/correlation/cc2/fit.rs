//! Nuclear and field variations of the RI-CC2 pair factors.
//!
//! Factor the active-pair interaction as T U^T, U V = T where
//! T=(pq|P) and V=(P|Q). This is the ordinary Coulomb metric RI used
//! in Hättig and Weigend, JCP 113, 5154 (2000). Hold the two CC2
//! Lagrangian weights A and B fixed. The remaining scalar is
//! ```text
//! A:T + B:U = (A + R):T   with R=B V^{-1}.
//! ```
//! Its explicit metric adjoint is -sym(U^T R). For U_X=(T_X-U V_X) V^{-1}
//! the mixed metric term left after fixed integral weights is
//! -R:(U_X V_Y + U_Y V_X). No four-index fitted operator is formed.
use super::driver::{active, Fit};
use super::equations::pair;
use crate::correlation::mp2::derivatives::canonical::{
    ri::{expand, orbital_motion, transform},
    subspace::Factors,
};
use crate::hamiltonian::hartree_fock::hessian::{Reference, RiIntegralMotion};
use crate::integrals::{
    hessian::{RiDerivativeEngine, RiHessianEngine},
    ri_metric::SpatialInverse,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array2, Axis};
type Mat = Array2<f64>;

/// Retained rows and their adjoint plus the compact centre derivatives.
/// In the fixed-rank spectral case the projected space also moves.
pub(in crate::correlation) struct Fitted<'a> {
    fit: &'a Fit,
    pairs: &'a [(usize, usize)],
    /// For CIS(D) only the spectator pair is multiplied by V^+. The raw
    /// three-centre integrals and their orbital motion retain every pair.
    right_rows: Option<Vec<usize>>,
    u: Mat,
    r: Mat,
    ordered: Mat,
    bar: Mat,
    ao: Mat,
    metric: Mat,
    motion: Option<RiIntegralMotion>,
    spectral: Option<SpatialInverse<'a>>,
    /// Only a truncated metric couples the two response panels across X.
    spectral_history: Vec<(Mat, Mat)>,
}

/// Frobenius product of two equal-shaped metric or channel matrices.
fn dot(a: &Mat, b: &Mat) -> f64 {
    debug_assert_eq!(a.dim(), b.dim());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl<'a> Fitted<'a> {
    /// Assemble the adjoint without differentiating a Cholesky gauge.
    /// At reduced rank use a stacked [T;B] with a row exchange W. Then
    /// B:TV^+ = 1/2 Tr([T;B]^T W [T;B] V^+). The existing spectral solver
    /// accounts for the motion of the retained subspace in this scalar.
    pub fn new(
        reference: &Reference,
        fit: &'a Fit,
        pairs: &'a [(usize, usize)],
        a: &Mat,
        b: &Mat,
        nc: usize,
    ) -> Result<Self> {
        Self::with_right_rows(reference, fit, pairs, a, b, nc, None)
    }

    /// Select rows of T V^+ before solving the metric system. Selection
    /// commutes with the right action of the metric and all of its
    /// variations, also at fixed reduced rank. Transpose the same gather
    /// when adding R to the packed three-centre adjoint below.
    pub fn with_right_rows(
        reference: &Reference,
        fit: &'a Fit,
        pairs: &'a [(usize, usize)],
        a: &Mat,
        b: &Mat,
        nc: usize,
        right_rows: Option<Vec<usize>>,
    ) -> Result<Self> {
        let n = reference.nao();
        let l = &reference.l;
        let t = if let Some(rows) = &right_rows {
            ensure!(
                rows.iter().all(|&i| i < pairs.len()),
                "invalid fitted spectator row"
            );
            let map: Vec<_> = rows.iter().map(|&i| pairs[i]).collect();
            active(&fit.t, &map)
        } else {
            active(&fit.t, pairs)
        };
        ensure!(
            a.dim() == (pairs.len(), t.ncols()) && b.dim() == t.dim(),
            "inconsistent fitted pair adjoints"
        );
        let p = t.nrows();
        let metric = &fit.metric;
        metric.validate_derivative_domain()?;
        let (u, r, bar_v, spectral) = if metric.rank() == metric.dimension() {
            let u = metric.apply_inverse_right_owned(t)?;
            let r = metric.apply_inverse_right(b)?;
            let v = l.matmul_views(u.t(), r.view());
            let v = (&v + &v.t()) * (-0.5);
            (u, r, v, None)
        } else {
            let mut both = Mat::zeros((2 * p, b.ncols()));
            both.slice_mut(s![..p, ..]).assign(&t);
            both.slice_mut(s![p.., ..]).assign(b);
            let sp = metric.spatial_inverse_weighted(&both, nc, |z| {
                let mut y = Mat::zeros(z.dim());
                y.slice_mut(s![..p, ..]).assign(&z.slice(s![p.., ..]));
                y.slice_mut(s![p.., ..]).assign(&z.slice(s![..p, ..]));
                y
            })?;
            let ur = sp.solution();
            (
                ur.slice(s![..p, ..]).to_owned(),
                ur.slice(s![p.., ..]).to_owned(),
                sp.adjoint(),
                Some(sp),
            )
        };
        let mut bar_t = Mat::zeros(fit.t.dim());
        for (k, &(i, j)) in pairs.iter().enumerate() {
            bar_t.row_mut(pair(i, j)).assign(&a.row(k));
        }
        for (k, row) in r.rows().into_iter().enumerate() {
            let (i, j) = pairs[right_rows.as_ref().map_or(k, |rows| rows[k])];
            bar_t.row_mut(pair(i, j)).scaled_add(1., &row);
        }
        let ao = transform(reference, bar_t.view(), true);
        let ordered = expand(n, fit.t.view(), false);
        let bar = expand(n, bar_t.view(), true);
        Ok(Self {
            fit,
            pairs,
            right_rows,
            u,
            r,
            ordered,
            bar,
            ao,
            metric: bar_v,
            motion: None,
            spectral,
            spectral_history: Vec::new(),
        })
    }
}

impl Factors for Fitted<'_> {
    /// Both MO legs of T have the same adjoint.
    fn rotation(&self, r: &Reference) -> Mat {
        r.l.matmul_views(self.ordered.view(), self.bar.t()) * 2.
    }
    /// Contract the explicit first and (optionally) second derivatives.
    /// No Hessian panels are allocated in the gradient-only case.
    fn contract(
        &mut self,
        mol: &Molecule,
        r: &Reference,
        g: &mut [[f64; 3]],
        h: Option<&mut Mat>,
    ) -> Result<()> {
        let aux = &self.fit.aux;
        let rep = aux.representation();
        if let Some(h) = h {
            self.motion = Some(RiIntegralMotion::contract(
                &mut RiHessianEngine::new(mol, aux, rep)?,
                r.nao(),
                None,
                &self.ao,
                &self.metric,
                g,
                h,
            )?);
        } else {
            RiIntegralMotion::contract(
                &mut RiDerivativeEngine::<0, 0>::new(mol, aux, rep)?,
                r.nao(),
                None,
                &self.ao,
                &self.metric,
                g,
                &mut Mat::zeros((0, 0)),
            )?;
        }
        Ok(())
    }
    /// Return active (T_X,U_X). Fields move the orbitals even though
    /// neither (mu nu|P) nor V has an explicit field dependence.
    fn direction(
        &mut self,
        r: &Reference,
        x: usize,
        rotation: &Mat,
        weight: &mut Mat,
        h: &mut Mat,
    ) -> Result<(Mat, Mat)> {
        let k = self.fit.metric.dimension();
        let (mut tx, vx) = if x < h.nrows() - 3 {
            let (bx, vx) = self
                .motion
                .as_ref()
                .context("missing fitted correlation integral derivatives")?
                .direction(x);
            (transform(r, bx.view(), false), vx)
        } else {
            (Mat::zeros(self.fit.t.dim()), Mat::zeros((k, k)))
        };
        orbital_motion(r, rotation, &self.ordered, &self.bar, &mut tx, weight);
        let tx = active(&tx, self.pairs);
        let selected = self
            .right_rows
            .as_ref()
            .map(|rows| tx.select(Axis(0), rows));
        let right = selected.as_ref().unwrap_or(&tx);
        let ux = if let Some(sp) = self.spectral.as_mut() {
            let p = right.nrows();
            let mut dx = Mat::zeros((2 * p, k));
            dx.slice_mut(s![..p, ..]).assign(right);
            let (du, w) = sp.direction(x, &vx, &dx)?.response(&dx);
            self.spectral_history.push((
                w.slice(s![..p, ..]).to_owned(),
                w.slice(s![p.., ..]).to_owned(),
            ));
            let (left, right) = &self.spectral_history[x];
            for (y, (a, b)) in self.spectral_history.iter().enumerate() {
                let d = dot(a, right) + dot(b, left);
                h[(y, x)] += d;
                if y != x {
                    h[(x, y)] += d;
                }
            }
            du.slice(s![..p, ..]).to_owned()
        } else {
            let residual = if x < h.nrows() - 3 {
                let mut tmp = r.l.matmul(&self.u, &vx);
                tmp.zip_mut_with(right, |u, &t| *u = t - *u);
                tmp
            } else {
                selected.unwrap_or_else(|| tx.clone())
            };
            let ux = self.fit.metric.apply_inverse_right_owned(residual)?;
            let coeff = -r.l.matmul_views(self.r.t(), ux.view());
            self.motion
                .as_ref()
                .context("missing metric motion")?
                .add_metric_response(x, &coeff, h);
            ux
        };
        Ok((tx, ux))
    }
    /// The spectral case couples the moving projector to all coordinates.
    fn finish(&mut self, h: &mut Mat) {
        if let Some(sp) = self.spectral.take() {
            sp.complete(h);
        }
    }
}
