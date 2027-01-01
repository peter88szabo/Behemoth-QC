//! Analytic derivatives of fitted operators for orbital-invariant models.
//! Retain only the required MO blocks of the fitted interaction.
//!
//! For the fitted operators T_ij,Q = (ij|Q), U = T V^+ and G = T U^T. The fixed
//! pair multiplier H gives a scalar H:G, bar(T)=2 H U. Work in the three-
//! index representation through the entire RI Lagrangian. In particular,
//! never build an AO-pair times MO-pair map or G_X in the AO basis.
//! See also fit.rs for the underlying RI derivative identities.

use super::{dot, pair, InCoreRiJk, Mat, Molecule, Reference};
use crate::hamiltonian::hartree_fock::hessian::rijk::Domain;
use crate::hamiltonian::hartree_fock::hessian::RiIntegralMotion;
use crate::integrals::{
    range_separated::CoulombKernel,
    ri_metric::{CoulombMetricFactor, SpatialInverse},
};
use anyhow::{ensure, Result};
use ndarray::{s, ArrayView2};

/// Expand unordered pairs into rows indexed by i and columns by (j,Q).
/// In an adjoint, off-diagonal weights have to be divided equally between
/// the two orientations. An ordinary integral is copied without scaling.
pub(crate) fn expand(n: usize, packed: ArrayView2<'_, f64>, adjoint: bool) -> Mat {
    let k = packed.ncols();
    let mut full = Mat::zeros((n, n * k));
    for i in 0..n {
        for j in 0..n {
            let mut out = full.slice_mut(s![i, j * k..(j + 1) * k]);
            out.assign(&packed.row(pair(i, j)));
            if adjoint && i != j {
                out *= 0.5;
            }
        }
    }
    full
}

/// Exchange the orbital labels of an ordered three-index tensor. The
/// auxiliary index remains the fastest index for the two BLAS products.
fn transpose(t: &Mat) -> Mat {
    let n = t.nrows();
    let k = t.ncols() / n;
    let mut result = Mat::zeros(t.dim());
    for i in 0..n {
        for j in 0..n {
            result
                .slice_mut(s![i, j * k..(j + 1) * k])
                .assign(&t.slice(s![j, i * k..(i + 1) * k]));
        }
    }
    result
}

/// Transform a symmetric three-index array on both orbital indices.
/// Forward C^T B C and reverse C bar(T) C^T have opposite pair
/// multiplicities. This costs O(n^3 n_aux) and stores O(n^2 n_aux).
pub(crate) fn transform(r: &Reference, b: ArrayView2<'_, f64>, adjoint: bool) -> Mat {
    let n = r.nao();
    let l = &r.l;
    let c = r.spins[0].c;
    let left = if adjoint { c.view() } else { c.t() };
    let half = l.matmul_views(left, expand(n, b, adjoint).view());
    let full = l.matmul_views(left, transpose(&half).view());
    let k = b.ncols();
    let mut packed = Mat::zeros(b.dim());
    for i in 0..n {
        for j in 0..=i {
            let mut out = packed.row_mut(pair(i, j));
            out.assign(&full.slice(s![i, j * k..(j + 1) * k]));
            if adjoint && i != j {
                out *= 2.;
            }
        }
    }
    packed
}

/// The orbital adjoint is needed before solving CPKS. The nuclear jets
/// are not. Replace the smaller AO loads by their integral derivatives
/// only at the start of the corresponding response sweep.
enum Motion<'a> {
    Pending(Domain<'a>, Mat, Mat),
    Ready(RiIntegralMotion),
}

/// Stationary RI fit for the linear scalar. Only one whitened residual
/// per perturbation is retained. The integral derivative with respect
/// to an atom is reconstructed from centre-local panels on demand.
pub(crate) struct Fitted<'a> {
    metric: &'a CoulombMetricFactor,
    weights: Box<dyn Fn(&Reference, &Mat) -> Mat + 'a>,
    t: Mat,
    ordered: Mat,
    u: Mat,
    bar: Mat,
    local: Motion<'a>,
    spectral: Option<SpatialInverse<'a>>,
    history: Vec<Mat>,
}

impl<'a> Fitted<'a> {
    /// Contract the explicit three-centre and metric second derivatives
    /// with the stationary adjoints, including the geometry-specific
    /// mask of the energy. The final three directions are electric fields.
    pub(super) fn new(
        mol: &Molecule,
        r: &Reference,
        domain: &'a InCoreRiJk,
        weights: &'a Mat,
        gradient: &mut [[f64; 3]],
        h: &mut Mat,
    ) -> Result<Self> {
        let rows = domain.three_center.pair_matrix();
        ensure!(
            weights.dim() == (rows.nrows(), rows.nrows()),
            "inconsistent fitted post-SCF pair adjoint"
        );
        let fit = Domain {
            rows,
            aux: &domain.auxiliary_basis,
            metric: &domain.metric,
            kernel: CoulombKernel::Full,
            mask: domain.pair_mask.as_ref(),
        };
        let q = if h.is_empty() {
            0
        } else {
            3 * gradient.len() + 3
        };
        let mut result = Self::weighted(r, fit, move |r, z| r.l.matmul(weights, z) * 2., q)?;
        result.contract(mol, r, gradient, h)?;
        Ok(result)
    }

    /// Build a matrix-free pair adjoint for a full-range or screened
    /// interaction. The map is symmetric and includes both factors of
    /// G=T V^+ T^t. q counts nuclear and field directions, or zero
    /// for a gradient. Nuclear integral work is deferred to contract().
    pub(crate) fn weighted(
        r: &Reference,
        domain: Domain<'a>,
        weights: impl Fn(&Reference, &Mat) -> Mat + 'a,
        q: usize,
    ) -> Result<Self> {
        let metric = domain.metric;
        metric.validate_derivative_domain()?;
        let n = r.nao();
        let k = metric.dimension();
        ensure!(
            domain.rows.dim() == (pair(n, 0), k),
            "inconsistent fitted orbital dimensions"
        );
        let t = transform(r, domain.rows, false);
        let weight = |z: &Mat| weights(r, z);
        let (u, bar_t, bar_v, spectral) = if metric.rank() == k {
            let u = metric.apply_inverse_right(&t)?;
            let bar_t = weight(&u);
            let v = r.l.matmul_views(u.t(), bar_t.view()) * (-0.5);
            (u, bar_t, v, None)
        } else {
            let sp = metric.spatial_inverse_weighted(&t, q, weight)?;
            let u = sp.solution();
            let bar_t = weight(&u);
            (u, bar_t, sp.adjoint(), Some(sp))
        };
        let bar_b = transform(r, bar_t.view(), true);
        let local = Motion::Pending(domain, bar_b, bar_v);
        let ordered = expand(n, t.view(), false);
        let bar = expand(n, bar_t.view(), true);
        Ok(Self {
            metric,
            weights: Box::new(weights),
            t,
            ordered,
            u,
            bar,
            local,
            spectral,
            history: Vec::with_capacity(q),
        })
    }

    /// Add the fixed-integral gradient and optional nuclear curvature
    /// exactly once. Discard both stationary loads before the first
    /// tangent. The metric and its projector response stay unchanged.
    pub(crate) fn contract(
        &mut self,
        mol: &Molecule,
        r: &Reference,
        g: &mut [[f64; 3]],
        h: &mut Mat,
    ) -> Result<()> {
        let Motion::Pending(domain, b, v) = &self.local else {
            anyhow::bail!("fitted integral adjoints already contracted");
        };
        self.local = Motion::Ready(domain.contract(mol, r.nao(), b, v, g, h)?);
        Ok(())
    }

    /// Orbital derivative in the convention dC=C R. Both moving
    /// orbital factors contribute the same T times bar(T) contraction.
    pub(crate) fn rotation(&self, r: &Reference) -> Mat {
        r.l.matmul_views(self.ordered.view(), self.bar.t()) * 2.
    }

    /// Add the RI response for a single nuclear coordinate or field.
    /// Write D_X=C^T B_X C and L_X=R_X^T T. The total T_X is
    /// D_X+L_X+L_X^T. In the symmetric mixed orbital contraction the
    /// first derivatives of the basis supply 2 D_X bar(T) and the
    /// two different orbital factors supply L_X^T bar(T). Inserting
    /// *total* T_X in the stationary metric equation then accounts
    /// for the entire remaining response, including the moving metric.
    /// Return the two physical tangents and the whitened residual.
    /// The caller contracts the latter with the other directions. This
    /// split lets a sparse load keep only its nonzero orbital channels.
    /// Projector motion remains in the same fixed-rank spectral solver.
    pub(crate) fn response_factors(
        &mut self,
        r: &Reference,
        x: usize,
        rotation: &Mat,
        weight: &mut Mat,
        nuclear: usize,
    ) -> Result<(Mat, Mat, Mat)> {
        let metric = self.metric;
        let k = metric.dimension();
        let (mut tx, vx) = if x < nuclear {
            let Motion::Ready(local) = &self.local else {
                anyhow::bail!("missing fitted integral derivatives");
            };
            let (bx, vx) = local.direction(x);
            (transform(r, bx.view(), false), vx)
        } else {
            (Mat::zeros(self.t.dim()), Mat::zeros((k, k)))
        };
        orbital_motion(r, rotation, &self.ordered, &self.bar, &mut tx, weight);
        let (ux, white) = if let Some(sp) = self.spectral.as_mut() {
            sp.direction(x, &vx, &tx)?.response(&tx)
        } else {
            let rx = &tx - &r.l.matmul(&self.u, &vx);
            let white = metric.whiten_rows(&rx)?;
            let ux = metric.solve_from_whitened_rows(white.clone())?;
            (ux, white)
        };
        Ok((tx, ux, white))
    }

    /// Arbitrary pair weights require every packed row of the history.
    /// Accumulate the stationary quadratic form once per unordered pair.
    fn factors(
        &mut self,
        r: &Reference,
        x: usize,
        rotation: &Mat,
        weight: &mut Mat,
        matrix: &mut Mat,
    ) -> Result<(Mat, Mat)> {
        let (tx, ux, white) = self.response_factors(r, x, rotation, weight, matrix.nrows() - 3)?;
        // At full rank white = (T_X - U V_X) V^{-1/2}. At reduced
        // rank the spectral solver also follows the retained subspace.
        // H is symmetric, so the current weighted panel suffices for
        // both XY and YX. Avoid storing two additional histories.
        let weighted = (self.weights)(r, &white);
        self.history.push(white);
        for (y, rhs) in self.history.iter().enumerate() {
            let v = dot(&weighted, rhs);
            matrix[(x, y)] += v;
            if y != x {
                matrix[(y, x)] += v;
            }
        }
        Ok((tx, ux))
    }

    /// Borrow the two central factors for a projected MO contraction.
    /// This avoids a four-index tangent in the TD parent.
    pub(crate) fn central(&self) -> (&Mat, &Mat) {
        (&self.t, &self.u)
    }

    /// The truncated metric has additional mixed projector terms. Their
    /// contractions require all directions, including the field columns.
    pub(crate) fn finish(self, matrix: &mut Mat) {
        if let Some(sp) = self.spectral {
            sp.complete(matrix);
        }
    }
}

/// Add first variations on both orbital indices of T_ij,P and the
/// complementary XY contractions to the orbital Hessian. On entry tx
/// has only the explicit fixed-MO derivative. On return it also contains
/// U^T T + T U, where C_X=C U. This is independent of the metric model.
pub(crate) fn orbital_motion(
    r: &Reference,
    rotation: &Mat,
    ordered: &Mat,
    bar: &Mat,
    tx: &mut Mat,
    weight: &mut Mat,
) {
    let n = r.nao();
    let k = tx.ncols();
    let left = r.l.matmul_views(rotation.t(), ordered.view());
    let mut mixed = expand(n, tx.view(), false) * 2.;
    for i in 0..n {
        for j in 0..n {
            let piece = left.slice(s![i, j * k..(j + 1) * k]);
            mixed
                .slice_mut(s![j, i * k..(i + 1) * k])
                .scaled_add(1., &piece);
            if j <= i {
                let mut row = tx.row_mut(pair(i, j));
                row.scaled_add(1., &piece);
                row.scaled_add(1., &left.slice(s![j, i * k..(i + 1) * k]));
            }
        }
    }
    *weight += &r.l.matmul_views(mixed.view(), bar.t());
    drop((mixed, left));
}
