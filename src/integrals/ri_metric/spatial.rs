//! Fixed-rank nuclear response of the truncated RI Coulomb metric.
//!
//! S_pp=V_pp^(-1/2) is constant for rigid translation of a fitting
//! function, including at second order. Write Y=S U where U diagonalizes
//! S V S. Use kept (k) and discarded (d) coordinates of this reference
//! eigenbasis throughout. Instead of differentiating individual vectors,
//! parametrize the moving retained space as the graph [K;I]. For the
//! displaced metric G=Y^t V Y, invariance of this space requires
//!
//!   G_dk + G_dd K - K G_kk - K G_kd K = 0.
//!
//! At the reference K=0. Thus K_X[d,k]=G_X[d,k]/(lambda_k-lambda_d).
//! In this moving basis the fit is an ordinary nonsingular solve with
//! rows T Y [K;I] and metric [K;I]^t G [K;I]. This avoids inverse-cubed
//! second divided differences and keeps the small denominators only
//! where the retained and discarded bands actually meet.

use super::{CoulombMetricFactor, MetricFactorization};
use crate::numeric::linalg::{Backend, LinAlg};
use anyhow::{bail, ensure, Result};
use ndarray::{s, Array1, Array2};

/// Project a row block T once, before contracting any adjoint. The
/// coefficients Z=(T Y)_k / lambda_k enter *both* T_X and V_X terms.
/// Reassociating T(S U) as (T S)U on only one side amplifies a rounding
/// error by 1/lambda_k, spoiling their cancellation in a weak erf fit.
pub(crate) struct SpectralRows {
    discarded: Array2<f64>,
    pub(crate) z: Array2<f64>,
}

impl SpectralRows {
    /// Project either occupied channels or the half-transformed exchange
    /// integrals into the reference eigenbasis. The discarded rows only
    /// couple through the motion of the retained subspace.
    fn new(t: &Array2<f64>, y: &Array2<f64>, d: usize, values: &Array1<f64>, l: &LinAlg) -> Self {
        let b = l.matmul(t, y);
        Self {
            discarded: b.slice(s![.., ..d]).to_owned(),
            z: Array2::from_shape_fn((t.nrows(), y.ncols() - d), |(i, j)| {
                b[(i, d + j)] / values[d + j]
            }),
        }
    }
}

/// Quantities fixed at the reference. Z=(T Y)_k / lambda_k, W contains
/// the signed channel weights, F=Z^t W Z, and D is the coefficient of
/// G_X,dk in the energy gradient. No individual vector gauge is needed.
pub(crate) struct SpatialInverse<'a> {
    values: &'a Array1<f64>,
    y: Array2<f64>,
    d: usize,
    base: SpectralRows,
    wz: Array2<f64>,
    f: Array2<f64>,
    coeff: Array2<f64>,
    rotations: Array2<f64>,
    partners: Array2<f64>,
    l: LinAlg,
}

/// The metric motion for one nuclear coordinate. Reuse it for partial
/// AO exchange derivatives after the occupied-channel contraction.
pub(crate) struct MetricMotion<'a> {
    y: &'a Array2<f64>,
    base: &'a SpectralRows,
    values: &'a Array1<f64>,
    l: &'a LinAlg,
    kk: Array2<f64>,
    rotation: Array2<f64>,
}

impl CoulombMetricFactor {
    /// Start from *factored* occupied rows. Projecting their outer product
    /// after forming it in the AO basis loses precision along weak modes.
    pub(crate) fn spatial_inverse(
        &self,
        t: &Array2<f64>,
        weights: &[f64],
        nc: usize,
    ) -> Result<SpatialInverse<'_>> {
        ensure!(t.nrows() == weights.len(), "RI channel weights do not match projected rows");
        self.spatial_inverse_weighted(t, nc, |z| {
            Array2::from_shape_fn(z.dim(), |(i, j)| weights[i] * z[(i, j)])
        })
    }

    /// Differentiate 1/2 Tr(T^t W T V^+) for a symmetric, potentially
    /// dense channel operator W. The fixed-rank subspace of the scaled
    /// metric rotates under a displacement even if the cutoff is unchanged.
    /// PT2 supplies twice its spin-projected amplitude matrix as W, while
    /// the HF channels have diagonal weights. Only W times the projected
    /// rows is needed for the moving-subspace terms.
    pub(crate) fn spatial_inverse_weighted(
        &self,
        t: &Array2<f64>,
        nc: usize,
        weight: impl FnOnce(&Array2<f64>) -> Array2<f64>,
    ) -> Result<SpatialInverse<'_>> {
        self.validate_derivative_domain()?;
        let MetricFactorization::Spectral {
            diagonal_scale,
            derivative,
            ..
        } = &self.factorization
        else {
            bail!("RI-JK spectral Hessian requires a truncated metric")
        };
        let m = self.dimension();
        let k = self.rank();
        let d = m - k;
        let values = &derivative.eigenvalues;
        ensure!(
            t.ncols() == m
                && values
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| (v > derivative.cutoff) == (i >= d)),
            "inconsistent RI-JK retained-space ordering"
        );
        let y = Array2::from_shape_fn((m, m), |(i, j)| {
            diagonal_scale[i] * derivative.eigenvectors[(i, j)]
        });
        let l = LinAlg::new(Backend::Auto)?;
        let base = SpectralRows::new(t, &y, d, values, &l);
        let z = &base.z;
        let wz = weight(z);
        ensure!(wz.dim() == z.dim(), "RI weight must preserve the spectral row dimensions");
        let f = l.matmul_views(z.t(), wz.view());
        let mut coeff = l.matmul_views(base.discarded.t(), wz.view());
        for ((i, j), v) in coeff.indexed_iter_mut() {
            *v /= values[d + j] - values[i]
        }
        Ok(SpatialInverse {
            values,
            y,
            d,
            base,
            wz,
            f,
            coeff,
            rotations: Array2::zeros((nc, d * k)),
            partners: Array2::zeros((nc, d * k)),
            l,
        })
    }
}

impl SpatialInverse<'_> {
    /// Return TV^+ in the original auxiliary basis using exactly the Z
    /// used by the metric adjoint and the quadratic Hessian term.
    pub(crate) fn solution(&self) -> Array2<f64> {
        self.l
            .matmul_views(self.base.z.view(), self.y.slice(s![.., self.d..]).t())
    }

    /// Apply the retained-space projection to W Z already evaluated by
    /// the metric derivative. Since W acts on transition rows and Y on
    /// auxiliary columns, (W Z) Y^t = W (Z Y^t). This also holds for a
    /// signed spin projector. The result is the adjoint of the original
    /// three-centre factors without another pass over the amplitudes.
    pub(crate) fn weighted_solution(&self) -> Array2<f64> {
        self.l
            .matmul_views(self.wz.view(), self.y.slice(s![.., self.d..]).t())
    }

    /// Prepare one spin's AO-occupied rows once for all 3N directions.
    pub(crate) fn project(&self, t: &Array2<f64>) -> SpectralRows {
        SpectralRows::new(t, &self.y, self.d, self.values, &self.l)
    }

    /// Adjoint of V for the explicit V_XY contraction. Diagonal scale
    /// derivatives vanish for nuclear translations (V_XY,pp = 0).
    pub(crate) fn adjoint(&self) -> Array2<f64> {
        let d = self.d;
        let mut a = Array2::zeros(self.y.dim());
        a.slice_mut(s![d.., d..]).scaled_add(-0.5, &self.f);
        a.slice_mut(s![..d, d..]).scaled_add(0.5, &self.coeff);
        a.slice_mut(s![d.., ..d]).scaled_add(0.5, &self.coeff.t());
        self.l
            .matmul_views(self.l.matmul(&self.y, &a).view(), self.y.t())
    }

    /// Build one moving-space response and save the mixed curvature
    /// partner. With E=G_X, the terms beyond the ordinary reduced solve
    /// are <P_X,K_Y> plus the transpose, where
    ///
    ///   P_X = (T_X Y)_d^t W Z + E_dd D - D E_kk
    ///         - (E_dk + lambda_d K_X/2) F .
    ///
    /// The two D terms follow by differentiating the invariant-subspace
    /// equation again. The last term comes from the two moving factors
    /// in the reduced metric, including their mutual contraction.
    pub(crate) fn direction(
        &mut self,
        x: usize,
        vx: &Array2<f64>,
        tx: &Array2<f64>,
    ) -> Result<MetricMotion<'_>> {
        let d = self.d;
        let m = self.y.nrows();
        ensure!(
            vx.dim() == (m, m) && vx.diag().iter().all(|&x| x == 0.),
            "RI-JK spatial derivatives require a constant metric diagonal"
        );
        let g = self
            .l
            .matmul_views(self.y.t(), self.l.matmul(vx, &self.y).view());
        let kk = g.slice(s![d.., d..]).to_owned();
        let mut dk = g.slice(s![..d, d..]).to_owned();
        let mut rotation = dk.clone();
        for ((i, j), x) in rotation.indexed_iter_mut() {
            *x /= self.values[d + j] - self.values[i];
            dk[(i, j)] += 0.5 * self.values[i] * *x;
        }
        let bd = self.l.matmul_views(tx.view(), self.y.slice(s![.., ..d]));
        let p = self.l.matmul_views(bd.t(), self.wz.view())
            + self
                .l
                .matmul_views(g.slice(s![..d, ..d]), self.coeff.view())
            - self.l.matmul(&self.coeff, &kk)
            - self.l.matmul(&dk, &self.f);
        for ((i, j), &v) in rotation.indexed_iter() {
            self.rotations[(x, i * (m - d) + j)] = v;
            self.partners[(x, i * (m - d) + j)] = p[(i, j)];
        }
        Ok(MetricMotion {
            y: &self.y,
            base: &self.base,
            values: self.values,
            l: &self.l,
            kk,
            rotation,
        })
    }

    /// Accumulate both mixed orders in Eh/bohr² after the last direction.
    pub(crate) fn complete(&self, h: &mut Array2<f64>) {
        let half = self
            .l
            .matmul_views(self.partners.view(), self.rotations.t());
        *h += &half;
        *h += &half.t();
    }
}

impl MetricMotion<'_> {
    /// The derivative of a moving projected row is (T_X Y)_k + (T Y)_d
    /// K_X. Subtract the metric response once for a solve and by halves
    /// for the two symmetric terms in the exchange matrix derivative.
    fn residual(&self, rows: &SpectralRows, tx: &Array2<f64>, weight: f64) -> Array2<f64> {
        let mut rx = self
            .l
            .matmul_views(tx.view(), self.y.slice(s![.., self.rotation.nrows()..]));
        rx += &self.l.matmul(&rows.discarded, &self.rotation);
        rx.scaled_add(-weight, &self.l.matmul(&rows.z, &self.kk));
        rx
    }

    /// Return one factor of the symmetric K_X contraction in the
    /// retained basis. The partner is rows.z projected at the reference.
    pub(crate) fn exchange_shift(&self, rows: &SpectralRows, qx: &Array2<f64>) -> Array2<f64> {
        self.residual(rows, qx, 0.5)
    }

    /// Differentiate T V^+ for the occupied channels. The
    /// residual R=(T_X Y)_k + (T Y)_d K_X - Z G_X,kk drives the reduced
    /// solve. Its whitened value supplies the quadratic energy curvature.
    pub(crate) fn response(&self, tx: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
        let d = self.rotation.nrows();
        let z = &self.base.z;
        let mut rx = self.residual(self.base, tx, 1.);
        let mut du = Array2::zeros(tx.dim());
        du.slice_mut(s![.., ..d])
            .assign(&self.l.matmul_views(z.view(), self.rotation.t()));
        for ((i, j), v) in rx.indexed_iter_mut() {
            du[(i, d + j)] = *v / self.values[d + j];
            *v /= self.values[d + j].sqrt();
        }
        (self.l.matmul_views(du.view(), self.y.t()), rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// A positive metric with one discarded mode and nonuniform diagonal.
    /// Differentiate the independent first-derivative routine through
    /// a fresh eigensolve so keeping the projector fixed would fail.
    #[test]
    fn spatial_inverse_moves_the_discarded_subspace() -> Result<()> {
        let v = array![[4., 1.98, 0.12], [1.98, 1., 0.04], [0.12, 0.04, 3.]];
        let vx = array![[0., 0.2, 0.6], [0.2, 0., -0.8], [0.6, -0.8, 0.]];
        let t = array![[0.8, 1.3, 1.1], [0.3, -0.4, 0.7]];
        let tx = array![[0.1, 0.6, -0.3], [0.4, -0.8, 0.3]];
        let weights = [1., -0.75];
        let weighted =
            |a: &Array2<f64>| Array2::from_shape_fn(a.dim(), |(i, j)| weights[i] * a[(i, j)]);
        let build =
            |x: f64| CoulombMetricFactor::factor_with_relative_threshold(&(&v + &(&vx * x)), 0.02);
        let f = build(0.)?;
        assert_eq!(f.rank(), 2);
        // A non-diagonal, indefinite left weight also commutes with the
        // right projection. Test all retained rows in the original basis.
        let w = array![[1., 0.41], [0.41, -0.75]];
        let projected = f.spatial_inverse_weighted(&t, 0, |v| w.dot(v))?;
        let expected = w.dot(&projected.solution());
        assert!((projected.weighted_solution() - expected)
            .iter()
            .all(|v| v.abs() < 2e-14));
        let mut sp = f.spatial_inverse(&t, &weights, 1)?;
        let motion = sp.direction(0, &vx, &tx)?;
        let (ux, rx) = motion.response(&tx);
        let mut curve = Array2::zeros((1, 1));
        sp.complete(&mut curve);
        let curvature = curve[(0, 0)] + (&rx * &weighted(&rx)).sum();
        let displaced = |x: f64| -> Result<(Array2<f64>, f64)> {
            let f = build(x)?;
            let t = &t + &(&tx * x);
            let u = f.apply_inverse_right(&t)?;
            let bar = f.spectral_inverse_adjoint(&(t.t().dot(&weighted(&t)) * 0.5))?;
            let slope = (&tx * &weighted(&u)).sum() + (&bar * &vx).sum();
            Ok((u, slope))
        };
        let step = 1e-5;
        let (up, gp) = displaced(step)?;
        let (um, gm) = displaced(-step)?;
        let dm = (up - um) / (2. * step);
        assert!((&ux - &dm).iter().all(|v| v.abs() < 2e-9));
        assert!((curvature - (gp - gm) / (2. * step)).abs() < 2e-9);
        Ok(())
    }
}
