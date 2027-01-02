//! Response of a density-fitted four-centre operator to nuclear motion.
//!
//! A is (mu nu|P), with the AO pair packed, and V is the moving auxiliary
//! Coulomb metric. For a fixed self-adjoint density weight W the explicit
//! two-electron scalar is Tr[A^t W A V^+]/2. The signed pieces are
//! E[D+P]-E[P] for orbital relaxation and E[Q]+E[R] for the transition.
//! They can have different fits, masks or even an exact reference.
//!
//! At full rank U=A V^-1, bar(A)=W U and bar(V)=-U^t W U/2. Contract
//! those adjoints against the raw integral jets. The remaining bilinear
//! curvature is <R_x V^-1/2, W R_y V^-1/2>, R_x=A_x-U V_x. The spectral
//! branch includes rotations into the discarded space at fixed rank.
//! This is the stationary fitting algebra used for the ground-state
//! RI-JK Hessian, generalized to indefinite weights and skew densities.

use super::{
    CoulombKernel, CoulombMetricFactor, Local, Molecule, RiAuxiliaryBasis, RiDerivativeEngine,
    RiHessianEngine, RiOrbitalPairMask,
};
use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2};

type Mat = Array2<f64>;

/// Raw packed pair rows and the exact fixed-rank inverse metric policy
/// for one radial operator in the working AO representation.
#[derive(Clone, Copy)]
pub(crate) struct Domain<'a> {
    pub aux: &'a RiAuxiliaryBasis,
    pub kernel: CoulombKernel,
    pub mask: Option<&'a RiOrbitalPairMask>,
    pub metric: &'a CoulombMetricFactor,
    pub rows: ArrayView2<'a, f64>,
}

impl Domain<'_> {
    /// Contract stationary AO and metric multipliers. With an empty
    /// curvature matrix use the first-derivative engine only, skipping
    /// the potentially large second-order work arrays entirely.
    pub fn contract(
        &self,
        mol: &Molecule,
        n: usize,
        bar: &Mat,
        vbar: &Mat,
        g: &mut [[f64; 3]],
        h: &mut Mat,
    ) -> Result<Local> {
        let rep = self.aux.representation();
        if h.is_empty() {
            Local::contract(
                &mut RiDerivativeEngine::<0, 0>::with_kernel(mol, self.aux, rep, self.kernel)?,
                n,
                self.mask,
                bar,
                vbar,
                g,
                h,
            )
        } else {
            Local::contract(
                &mut RiHessianEngine::with_kernel(mol, self.aux, rep, self.kernel)?,
                n,
                self.mask,
                bar,
                vbar,
                g,
                h,
            )
        }
    }
}

/// Unique AO pair. The primal representation stores only one triangle.
/// Its dual must count off-diagonal entries twice.
fn pair(i: usize, j: usize) -> usize {
    let (a, b) = (i.max(j), i.min(j));
    a * (a + 1) / 2 + b
}

/// Spin-dependent exchange and total Hartree channels. The unit-spin
/// exchange coefficient is twice the spin-summed coefficient. For pure
/// functionals project only the three Hartree contractions into the fit.
pub(crate) struct DensityWeight<'a, const S: usize> {
    n: usize,
    op: [[&'a Mat; 4]; S],
    j: Mat,
    k: f64,
    reference: bool,
    transition: bool,
}
impl<'a, const S: usize> DensityWeight<'a, S> {
    /// D, P, Q and R are AO densities. Each Hartree row stores the
    /// derivative of an AO scalar product with respect to packed A.
    pub fn new(
        op: [[&'a Mat; 4]; S],
        reference: bool,
        transition: bool,
        ax: f64,
        hartree: bool,
    ) -> Self {
        let n = op[0][0].nrows();
        let mut j = Mat::zeros((3, pair(n, 0)));
        // Only the full-range component carries Hartree. The erf/erfc
        // fit is an independently signed exchange-only contribution.
        for spin in op.iter().filter(|_| hartree) {
            for t in 0..3 {
                if (t == 2 && !transition) || (t < 2 && !reference) {
                    continue;
                }
                for a in 0..n {
                    for b in 0..=a {
                        j[(t, pair(a, b))] += spin[t][(a, b)] * if a == b { 1. } else { 2. };
                    }
                }
            }
        }
        Self {
            n,
            op,
            j,
            k: -0.5 * S as f64 * ax,
            reference,
            transition,
        }
    }

    /// The signed Coulomb quadratic form 1/2 D.J(D)+P.J(D)+1/2 Q.J(Q).
    fn hartree_weight(z: &Mat) -> Mat {
        let mut w = z.clone();
        w.row_mut(0).scaled_add(1., &z.row(1));
        w.row_mut(1).assign(&z.row(0));
        w
    }

    /// Apply W to a panel of auxiliary columns. K contributes
    /// M Z M^t. This orientation supplies the essential sign for the
    /// antisymmetric X-Y channel. No AO four-index array is formed.
    fn apply(&self, z: &Mat) -> Mat {
        if self.k == 0. {
            return Self::hartree_weight(z);
        }
        let mut out = self.j.t().dot(&Self::hartree_weight(&self.j.dot(z)));
        let n = self.n;
        // Each metric column contributes to one disjoint output column.
        // Keep BLAS single threaded inside the worker pool. No worker
        // stores a full AO-pair by auxiliary copy.
        use rayon::prelude::*;
        let _guard = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
        out.axis_iter_mut(ndarray::Axis(1))
            .into_par_iter()
            .enumerate()
            .for_each(|(p, mut column)| {
                let v = Mat::from_shape_fn((n, n), |(a, b)| z[(pair(a, b), p)]);
                let mut k = Mat::zeros((n, n));
                for &[d, rel, q, r] in &self.op {
                    if self.reference {
                        let a = d.dot(&v);
                        k += &a.dot(d);
                        let b = a.dot(rel);
                        k += &b;
                        k += &b.t();
                    }
                    if self.transition {
                        for m in [q, r] {
                            k += &m.dot(&v).dot(&m.t());
                        }
                    }
                }
                for a in 0..n {
                    for b in 0..=a {
                        column[pair(a, b)] += self.k
                            * if a == b {
                                k[(a, b)]
                            } else {
                                k[(a, b)] + k[(b, a)]
                            };
                    }
                }
            });
        out
    }

    /// Fock-operator derivatives at fixed density. With G=A U^t,
    /// G_x=A_x U^t + A U_x^t already includes the metric derivative.
    /// The skew response is pure exchange and carries no Coulomb field.
    fn potentials(&self, a: &Mat, u: &Mat, ax: &Mat, ux: &Mat) -> [[Mat; 4]; S] {
        let n = self.n;
        let coulomb = if self.k == 0. {
            ax.dot(&u.t()) + a.dot(&ux.t())
        } else {
            ax.dot(&self.j.dot(u).t()) + a.dot(&self.j.dot(ux).t())
        };
        let mut f = std::array::from_fn::<_, S, _>(|_| {
            std::array::from_fn::<_, 4, _>(|t| {
                if t == 3 {
                    Mat::zeros((n, n))
                } else {
                    Mat::from_shape_fn((n, n), |(i, j)| coulomb[(pair(i, j), t)])
                }
            })
        });
        if self.k != 0. {
            // Fixed-density exchange uses K_X(D) = sum_P
            // [ A_X(P) D U(P) + A(P) D U_X(P) ]. Each worker expands
            // one auxiliary column at a time, keeping only the active
            // spin/channel outputs. In particular a PT2 Hessian has
            // two matrices per spin, independent of the metric rank.
            // Reduce consecutive intervals in index order for repeatability.
            use ndarray::linalg::general_mat_mul;
            use rayon::prelude::*;
            let _guard = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
            let workers = rayon::current_num_threads().min(a.ncols()).max(1);
            let start = if self.reference { 0 } else { 2 };
            let end = if self.transition { 4 } else { 2 };
            let pieces: Vec<_> = (0..workers)
                .into_par_iter()
                .map(|worker| {
                    let mut out: [Vec<Mat>; S] =
                        std::array::from_fn(|_| (start..end).map(|_| Mat::zeros((n, n))).collect());
                    let mut tmp = Mat::zeros((n, n));
                    for p in worker * a.ncols() / workers..(worker + 1) * a.ncols() / workers {
                        let full =
                            |v: &Mat| Mat::from_shape_fn((n, n), |(i, j)| v[(pair(i, j), p)]);
                        let (l, r, dl, dr) = (full(a), full(u), full(ax), full(ux));
                        for (spin, dst) in out.iter_mut().enumerate() {
                            for (t, mat) in (start..end).zip(dst) {
                                let d = self.op[spin][t];
                                general_mat_mul(1., &dl, d, 0., &mut tmp);
                                general_mat_mul(self.k, &tmp, &r, 1., mat);
                                general_mat_mul(1., &l, d, 0., &mut tmp);
                                general_mat_mul(self.k, &tmp, &dr, 1., mat);
                            }
                        }
                    }
                    out
                })
                .collect();
            for partial in pieces {
                for (dest, src) in f.iter_mut().zip(partial) {
                    for (d, v) in dest[start..end].iter_mut().zip(src) {
                        *d += &v;
                    }
                }
            }
        }
        f
    }

    /// For a closed shell D = 2 C_o C_o^t, the exchange part of the
    /// residual bilinear form needs only X C_o, one AO by occupied block
    /// per retained auxiliary. Confirm that the supplied orbitals really
    /// factor the SCF density to roundoff. Fractional occupations, an
    /// inconsistent last SCF iterate and all transition weights retain
    /// the general packed algorithm. No density eigenvalue cutoff is used.
    fn can_project(&self, co: ArrayView2<'_, f64>) -> bool {
        if S != 1
            || !self.reference
            || self.transition
            || self.k == 0.
            || co.nrows() != self.n
            || co.ncols() == 0
            || self.n * co.ncols() + 2 >= pair(self.n, 0)
        {
            return false;
        }
        let d = self.op[0][0];
        let tol = 32. * f64::EPSILON * co.ncols() as f64;
        co.dot(&co.t())
            .indexed_iter()
            .all(|(ij, &x)| (2. * x - d[ij]).abs() <= tol * (1. + d[ij].abs()))
    }

    /// Compact stationary residual and its dual in the restricted
    /// reference channel. For symmetric AO panels X and Y, each whitened
    /// auxiliary contributes two Hartree traces (D:X, P:X) and
    ///
    ///   k Y:(D X D + D X P + (D X P)^t)
    ///       = 2 k (Y C_o):[(D + 2 P^t) (X C_o)].
    ///
    /// P is the signed relaxed correction, not an idempotent density.
    /// Packing multiplicities enter only the traces. Gathering one AO
    /// row at a time avoids ever unpacking an n by n by rank tensor.
    fn projected(&self, white: &Mat, co: ArrayView2<'_, f64>) -> (Mat, Mat) {
        use ndarray::{linalg::general_mat_mul, s, Axis};
        let (n, o, rank) = (self.n, co.ncols(), white.ncols());
        let mut r = Mat::zeros((2 + n * o, rank));
        let j = self.j.slice(s![..2, ..]).dot(white);
        r.slice_mut(s![..2, ..]).assign(&j);
        for i in 0..n {
            let idx: Vec<_> = (0..n).map(|a| pair(i, a)).collect();
            let block = white.select(Axis(0), &idx);
            general_mat_mul(
                1.,
                &co.t(),
                &block,
                0.,
                &mut r.slice_mut(s![2 + i * o..2 + (i + 1) * o, ..]),
            );
        }
        let mut w = Mat::zeros(r.dim());
        w.row_mut(0).assign(&(&j.row(0) + &j.row(1)));
        w.row_mut(1).assign(&j.row(0));
        let mut metric = self.op[0][0].clone();
        metric.scaled_add(2., &self.op[0][1].t());
        // Both freshly allocated arrays are contiguous with rank fastest.
        let shape = (n, o * rank);
        general_mat_mul(
            2. * self.k,
            &metric,
            &r.slice(s![2.., ..]).into_shape(shape).unwrap(),
            0.,
            &mut w.slice_mut(s![2.., ..]).into_shape(shape).unwrap(),
        );
        (r, w)
    }

    /// Differentiate the identical raw rows, rank policy and fixed
    /// orbital-pair mask as the central SCF or response provider.
    /// Scratch is estimated before allocating Cartesian derivative panels.
    pub fn fitted(
        &self,
        mol: &Molecule,
        ri: Domain<'_>,
        available: usize,
        gradient: &mut [[f64; 3]],
        h: &mut Mat,
    ) -> Result<[[Vec<Mat>; 4]; S]> {
        self.fitted_with_occupied(mol, ri, available, gradient, h, None)
    }

    /// As in fitted(), optionally factor the reference part of the
    /// residual history with the occupied spatial orbitals. This changes
    /// neither the AO potential derivatives nor the metric response.
    pub(crate) fn fitted_with_occupied(
        &self,
        mol: &Molecule,
        ri: Domain<'_>,
        available: usize,
        gradient: &mut [[f64; 3]],
        h: &mut Mat,
        occupied: Option<ArrayView2<'_, f64>>,
    ) -> Result<[[Vec<Mat>; 4]; S]> {
        let (n, m, nc) = (self.n, ri.metric.dimension(), h.nrows());
        let rank = ri.metric.rank();
        if nc == 0 && rank == m {
            self.full_rank_gradient(mol, ri, available, gradient)?;
            return Ok(std::array::from_fn(|_| std::array::from_fn(|_| Vec::new())));
        }
        let rows = if self.k == 0. { 3 } else { pair(n, 0) };
        let co = occupied.filter(|c| nc != 0 && self.can_project(c.view()));
        let history_rows = co.map_or(rows, |c| 2 + n * c.ncols());
        let bytes = 8u128
            * ((pair(n, 0) as u128) * m as u128 * 11
                + rows as u128 * m as u128 * 12
                + history_rows as u128 * rank as u128 * nc as u128
                + 16 * m as u128 * m as u128
                + 2 * nc as u128 * rank as u128 * (m - rank) as u128
                + ((4 * nc as u128 + 30) * S as u128
                    + (8 + 4 * S as u128) * rayon::current_num_threads() as u128)
                    * n as u128
                    * n as u128);
        ensure!(bytes<=available as u128,
           "fitted state integral derivatives need {:.1} MiB in addition to response storage, {:.1} MiB left",
           bytes as f64/1048576.,available as f64/1048576.);
        ri.metric.validate_derivative_domain()?;
        let metric = ri.metric;
        let a = ri.rows.to_owned();
        ensure!(
            a.dim() == (pair(n, 0), m),
            "fitting domain changed in state Hessian"
        );
        // With exchange every packed pair participates. Borrow the
        // existing rows in this case, including for each derivative,
        // and allocate a reduced three-row projection only for pure J.
        let project = |a: &Mat| (self.k == 0.).then(|| self.j.dot(a));
        let compact = project(&a);
        let t = compact.as_ref().unwrap_or(&a);
        let mut spectral = if rank < m {
            Some(metric.spatial_inverse_weighted(t, nc, |z| self.apply(z))?)
        } else {
            None
        };
        let u = match &spectral {
            Some(sp) => sp.solution(),
            None => metric.apply_inverse_right(t)?,
        };
        let mut bar = self.apply(&u);
        let vbar = match &spectral {
            Some(sp) => sp.adjoint(),
            None => metric.full_rank_adjoint(&u, &bar),
        };
        if self.k == 0. {
            bar = self.j.t().dot(&bar);
        }
        let local = ri.contract(mol, n, &bar, &vbar, gradient, h)?;
        drop((compact, bar, vbar));
        let mut first = std::array::from_fn::<_, S, _>(|_| {
            std::array::from_fn::<_, 4, _>(|_| Vec::with_capacity(nc))
        });
        // Store only one residual panel per perturbation. Apply W once
        // per direction and form each unordered pair exactly once.
        let mut history: Vec<Mat> = Vec::with_capacity(nc);
        for x in 0..nc {
            let (ax, vx) = local.direction(x);
            let compact_x = project(&ax);
            let tx = compact_x.as_ref().unwrap_or(&ax);
            let (ux, white) = if let Some(sp) = spectral.as_mut() {
                sp.direction(x, &vx, tx)?.response(tx)
            } else {
                let z = metric.whiten_rows(&(tx - u.dot(&vx)))?;
                let ux = metric.solve_from_whitened_rows(z.clone())?;
                (ux, z)
            };
            for (dst, mats) in first.iter_mut().zip(self.potentials(&a, &u, &ax, &ux)) {
                for (col, m) in dst.iter_mut().zip(mats) {
                    col.push(m);
                }
            }
            drop((ux, ax, vx, compact_x));
            let (r, w) = if let Some(c) = co {
                self.projected(&white, c)
            } else {
                let w = self.apply(&white);
                (white, w)
            };
            history.push(r);
            for (y, r) in history.iter().enumerate() {
                let z: f64 = w.iter().zip(r).map(|(a, b)| a * b).sum();
                h[(x, y)] += z;
                if x != y {
                    h[(y, x)] += z;
                }
            }
        }
        if let Some(sp) = spectral {
            sp.complete(h);
        }
        Ok(first)
    }

    /// Full-rank first derivative of the fitted reference, in Eh/bohr.
    /// The caller already owns and budgets A. Overwrite one local copy
    /// with U=A V^-1, then retire it as soon as the metric adjoint is
    /// complete. No nuclear history or second derivative panels are live.
    /// Rank-truncated metrics stay on the spectral path above, since the
    /// retained eigenspace itself moves with the nuclei.
    fn full_rank_gradient(
        &self,
        mol: &Molecule,
        ri: Domain<'_>,
        available: usize,
        g: &mut [[f64; 3]],
    ) -> Result<()> {
        let p = pair(self.n, 0);
        let m = ri.metric.dimension();
        ensure!(
            ri.rows.dim() == (p, m),
            "fitting domain changed in analytical gradient"
        );
        ri.metric.validate_derivative_domain()?;
        // U, W U, a possible spectral transform and one scratch panel.
        // Coulomb-only work reduces U to three rows, but bar(A) is full.
        let rows = if self.k == 0. { 3 } else { p };
        let bytes = 8
            * ((p as u128 + 3 * rows as u128) * m as u128
                + 8 * (m as u128).pow(2)
                + (30 * S as u128 + 8 * rayon::current_num_threads() as u128)
                    * (self.n as u128).pow(2));
        ensure!(
            bytes <= available as u128,
            "fitted gradient needs {:.1} MiB in addition to response storage, {:.1} MiB left",
            bytes as f64 / 1048576.,
            available as f64 / 1048576.
        );
        let a = if self.k == 0. {
            self.j.dot(&ri.rows)
        } else {
            ri.rows.to_owned()
        };
        let u = ri.metric.apply_inverse_right_owned(a)?;
        let mut bar = self.apply(&u);
        let vbar = ri.metric.full_rank_adjoint(&u, &bar);
        drop(u);
        if self.k == 0. {
            bar = self.j.t().dot(&bar);
        }
        if ri.kernel == CoulombKernel::Full {
            // The analytic Coulomb driver streams first derivatives
            // in parallel. Differentiate exactly the screened primal
            // by imposing the identical fixed Schwarz mask on its dual.
            if let Some(mask) = ri.mask {
                ensure!(
                    mask.pair_active.len() == p,
                    "RI-JK pair mask dimensions differ"
                );
                for (mut row, &active) in bar.rows_mut().into_iter().zip(&mask.pair_active) {
                    if !active {
                        row.fill(0.);
                    }
                }
            }
            let result =
                crate::integrals::ri_three_center_gradient::contract_ri_coulomb_derivatives(
                    mol,
                    ri.aux,
                    ri.aux.representation(),
                    &bar,
                    &vbar,
                )?;
            for ((v, b), m) in g
                .iter_mut()
                .flatten()
                .zip(result.three_center.into_iter().flatten())
                .zip(result.metric.into_iter().flatten())
            {
                *v += b + m;
            }
        } else {
            // Complementary erf and erfc exchange must retain their
            // respective radial kernels in both integral derivatives.
            ri.contract(mol, self.n, &bar, &vbar, g, &mut Mat::zeros((0, 0)))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Compare the compact closed-shell bilinear form with the packed
    /// definition for two different nuclear residuals. Use nonorthogonal
    /// AO coefficients, a signed relaxation, and both radial signs.
    #[test]
    fn occupied_residual_matches_packed_exchange() {
        let co = array![
            [0.8, -0.3],
            [0.2, 0.6],
            [0.4, -0.1],
            [0.7, 0.1],
            [-0.3, 0.5]
        ];
        let d = co.dot(&co.t()) * 2.;
        let p = Mat::from_shape_fn(d.dim(), |(i, j)| (i as f64 + j as f64 - 2.) / 9.);
        let rows = pair(d.nrows(), 0);
        let x = Mat::from_shape_fn((rows, 7), |(i, j)| ((i + 3 * j + i * j) as f64).sin());
        let y = Mat::from_shape_fn(x.dim(), |(i, j)| ((2 * i + j) as f64).cos());
        let dot = |a: &Mat, b: &Mat| (a * b).sum();
        for (ax, hartree) in [(0.53, true), (-0.47, false)] {
            let w = DensityWeight::new([[&d, &p, &d, &d]], true, false, ax, hartree);
            assert!(w.can_project(co.view()));
            assert!(!w.can_project((&co * 1.001).view()));
            let (rx, wx) = w.projected(&x, co.view());
            let (ry, _) = w.projected(&y, co.view());
            assert!(rx.nrows() < rows);
            for (full, projected) in [(&x, &rx), (&y, &ry)] {
                assert!((dot(full, &w.apply(&x)) - dot(projected, &wx)).abs() < 2e-11);
            }
        }
        let mixed = DensityWeight::new([[&d, &p, &p, &p]], true, true, 0.53, true);
        assert!(!mixed.can_project(co.view()));
    }
}
