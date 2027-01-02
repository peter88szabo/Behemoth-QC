//! Stationarity of the reference orbitals and the frozen subspace.
//!
//! The free variables are independent occupied-virtual rotations in each
//! spin channel and active-core rotations within the occupied space.
//! See Aikens, Webb, Bell, Fletcher, Schmidt & Gordon, Theor. Chem. Acc.
//! 110, 233–253 (2003), doi:10.1007/s00214-003-0453-3, §§3.3–3.6, and
//! Aikens & Gordon, J. Phys. Chem. A 108, 3103 (2004), doi:10.1021/jp031142t.
//! The Z vector eliminates second-order orbital rotations from the
//! Hessian, see Stanton, Gauss & Bartlett, Chem. Phys. Lett. 195 (1992).

use super::{sym, Mat, Reference, Spin};
use crate::hamiltonian::hartree_fock::hessian::{operator::Kernel, solve, CphfSolver};
use anyhow::{ensure, Result};
use ndarray::{s, Array2};

/// Additional fixed-density terms for a semilocal or global hybrid KS
/// reference. The AO action maps signed density changes to potential
/// changes in Eh. The orbital-only action is registered on the shared
/// CPHF solver so a Z vector uses the identical operator as a displacement.
pub(crate) trait Xc {
    /// Occupied-virtual part of the KS Hessian including spin multiplicity.
    fn orbital(&self, r: &Reference) -> Result<Mat>;
    /// Add the XC action in rotation space (Eh) when the preparer kept
    /// orbital factors. A false result leaves out untouched and requests
    /// the general AO density response.
    fn apply_rotations(&self, r: &Reference, x: &[f64], out: &mut [f64]) -> bool;
    /// Apply f_xc to any symmetric AO density changes at fixed geometry.
    fn response(&self, delta: &[Mat]) -> Result<Vec<Mat>>;
    /// Apply the identical linear kernel to a set of perturbations.
    /// The order is displacement, then spin. This lets a numerical grid
    /// reuse each local AO block for every nuclear and electric column.
    fn response_columns(&self, delta: &[Vec<Mat>]) -> Result<Vec<Vec<Mat>>>;
    /// Add the fixed-density derivative of E_xc(P) + D : V_xc(P). If
    /// second-order terms are requested, retain k_xc[D] for contractions
    /// with the subsequently determined nuclear and electric responses.
    fn explicit(
        &self,
        r: &Reference,
        d: &[Mat],
        gradient: &mut [[f64; 3]],
        second: Option<XcHessian<'_>>,
    ) -> Result<Option<Box<dyn Cubic + '_>>>;
}

/// Share one immutable quadrature between the orbital action and the
/// subsequent fixed-density derivative, without copying cached AO planes.
pub(crate) struct DirectXc(pub std::rc::Rc<dyn Xc>);

impl crate::hamiltonian::hartree_fock::hessian::ks::OrbitalAction for DirectXc {
    /// Add the XC part of the orbital Hessian in hartree. For an orbital
    /// rotation X, delta P = w (C_v X C_o^t + c.c.) with w=2 for RKS and
    /// w=1 in each UKS channel. The same f_xc as in the dense kernel acts
    /// on this density. Project back in the solver's (a,i) rotation order.
    fn apply(&self, r: &Reference, x: &[f64], out: &mut [f64]) -> Result<()> {
        let mut timer = super::profile::Timings::new();
        if self.0.apply_rotations(r, x, out) {
            timer.mark("XC kernel application in solve");
            return Ok(());
        }
        let delta: Vec<_> = r
            .spins
            .iter()
            .map(|s| {
                if s.map.is_empty() {
                    return Mat::zeros((r.nao(), r.nao()));
                }
                let trial = s.amplitudes(x);
                let half = r.l.matmul_views(s.virtuals(), trial.view());
                let half = r.l.matmul_transpose_right_views(half.view(), s.occupied());
                (&half + &half.t()) * r.weight()
            })
            .collect();
        for (s, m) in r.spins.iter().zip(self.0.response(&delta)?) {
            if !s.map.is_empty() {
                let right = r.l.matmul_views(m.view(), s.occupied());
                let block = r.l.matmul_views(s.virtuals().t(), right.view());
                s.accumulate(block.view(), out);
            }
        }
        timer.mark("XC kernel application in solve");
        Ok(())
    }
}

/// Output blocks at fixed reference and relaxed AO densities. Each
/// first derivative is in hartree/bohr, with spin as the outer index.
pub(crate) struct XcHessian<'a> {
    pub h: &'a mut Mat,
    pub fock: &'a mut [Vec<Mat>],
    pub kd: &'a mut [Vec<Mat>],
}

/// The only term cubic in density changes. It vanishes identically in HF.
pub(crate) trait Cubic {
    /// Add E_xc'''[D,P_X,P_Y] to the combined nuclear and field curvature.
    fn add(&self, p: &[&[Mat]], h: &mut Mat) -> Result<()>;
}

/// Unshifted physical HF or KS response at a single geometry. Its
/// two-electron part includes the exact exchange coefficient exactly once.
pub(super) struct Response<'a, 'b> {
    pub kernel: Kernel<'a>,
    pub xc: Option<&'b dyn Xc>,
}

impl Response<'_, '_> {
    /// Apply the self-adjoint density Hessian to one or two AO matrices.
    pub fn potential(&mut self, delta: &[Mat]) -> Result<Vec<Mat>> {
        let mut v = self.kernel.response(delta)?;
        if let Some(xc) = self.xc {
            for (p, g) in v.iter_mut().zip(xc.response(delta)?) {
                *p += &g;
            }
        }
        Ok(v)
    }

    /// Build all fixed-geometry KS (or HF) derivatives in AO space.
    /// Each spin matrix is a derivative of a one-electron potential
    /// in Eh with respect to a Cartesian or electric-field coordinate.
    /// Compute the KS kernel for all columns on one pass of the grid.
    /// Only the current column needs temporary Coulomb/exchange scratch.
    fn potential_columns(&mut self, delta: &[Vec<Mat>]) -> Result<Vec<Vec<Mat>>> {
        let Some(xc) = self.xc else {
            return delta.iter().map(|d| self.kernel.response(d)).collect();
        };
        let mut out = xc.response_columns(delta)?;
        ensure!(
            out.len() == delta.len(),
            "wrong number of XC response columns"
        );
        for (d, v) in delta.iter().zip(&mut out) {
            let fock = self.kernel.response(d)?;
            ensure!(
                v.len() == fock.len(),
                "inconsistent spin dimension in XC columns"
            );
            for (p, g) in v.iter_mut().zip(fock) {
                *p += &g;
            }
        }
        Ok(out)
    }
}

/// All quantities needed from the stationary PT2 Lagrangian. The relaxed
/// correlation density has MO (R) and AO (D) representations. The overlap
/// multiplier W includes the underlying SCF, with sign -Tr(W S_X).
pub(super) struct Adjoint {
    pub rmo: Vec<Mat>,
    pub d: Vec<Mat>,
    pub w: Vec<Mat>,
    pub kd: Vec<Mat>,
    pub residual: f64,
}

/// C B C^t in the reference AO representation, with no occupation factor.
pub(super) fn expand(r: &Reference, k: usize, b: &Mat) -> Mat {
    let c = r.spins[k].c;
    r.l.matmul_views(r.l.matmul(c, b).view(), c.t())
}

/// Transform a full AO operator into both occupied and empty MO blocks.
pub(super) fn project(r: &Reference, k: usize, b: &Mat) -> Mat {
    let c = r.spins[k].c;
    r.l.matmul_views(c.t(), r.l.matmul(b, c).view())
}

/// Pull back Tr(R C^t F(P) C) and the doubles integral term. For P=w Co Co^t,
/// differentiation of the Fock operator adds 2 w K[D] only in the occupied
/// columns. The occupied-active and occupied-core skew part of that term
/// vanishes, so the corresponding multiplier is determined first.
fn orbital_gradient(r: &Reference, k: usize, j: &Mat, q: &Mat, kd: Option<&Mat>) -> Mat {
    let s = &r.spins[k];
    let mut g = j + &(r.l.matmul(&s.fock, q) * 2.);
    if let Some(v) = kd {
        g.slice_mut(s![.., ..s.occ])
            .scaled_add(2. * r.weight(), &v.slice(s![.., ..s.occ]));
    }
    g
}

/// Frozen orbitals remain stationary with respect to the full reference
/// Fock matrix. Only rotations across the core boundary enter. An actual
/// degeneracy there does not determine a unique frozen projector.
fn core_gap(s: &Spin, i: usize, k: usize) -> Result<f64> {
    let d = s.eps[i] - s.eps[k];
    ensure!(
        d.is_finite() && d.abs() > 1.0e-9,
        "PT2 frozen and active occupied spaces touch at orbitals {} and {} (gap {d:.3e} Eh)",
        k + 1,
        i + 1
    );
    Ok(d)
}

/// One adjoint solve for every component of the gradient and Hessian.
/// Add multipliers 2 z_ai F_ai to L. The skew derivative of the constraint
/// gives 2 A z, where A is exactly the orbital matrix used in CPHF/CPKS.
/// This also handles unrestricted alpha/beta coupling and a doubly filled
/// restricted density (w=2). W is the symmetric part of half the gradient
/// with respect to U in C -> C(I+U).
pub(super) fn relax(
    r: &Reference,
    spins: &[Spin],
    ops: &mut Response,
    j: &[Mat],
    mut q: Vec<Mat>,
) -> Result<Adjoint> {
    let mut d = Vec::new();
    for (k, s) in spins.iter().enumerate() {
        let g = orbital_gradient(r, k, &j[k], &q[k], None);
        for &i in &s.active {
            for &a in &s.frozen {
                let z = -(g[(i, a)] - g[(a, i)]) / (2. * core_gap(s, i, a)?);
                q[k][(i, a)] = z;
                q[k][(a, i)] = z;
            }
        }
        d.push(expand(r, k, &q[k]));
    }
    let v = ops.potential(&d)?;
    let mut rhs = Array2::zeros((r.nrot, 1));
    for (k, s) in r.spins.iter().enumerate() {
        let g = orbital_gradient(r, k, &j[k], &q[k], Some(&project(r, k, &v[k])));
        for ((a, i), &idx) in s.map.indexed_iter() {
            let v = a + s.occ;
            rhs[(idx, 0)] = -0.5 * (g[(v, i)] - g[(i, v)]);
        }
    }
    let mut timer = super::profile::Timings::new();
    let (z, _, residual) = solve::solve_pt2(r, &mut ops.kernel, &rhs)?;
    timer.mark("Z-vector solve");
    for (k, s) in r.spins.iter().enumerate() {
        for ((a, i), &idx) in s.map.indexed_iter() {
            q[k][(a + s.occ, i)] = z[(idx, 0)];
            q[k][(i, a + s.occ)] = z[(idx, 0)];
        }
        d[k] = sym(&expand(r, k, &q[k]));
    }
    let mut w = Vec::new();
    let mut kd = ops.potential(&d)?;
    for (k, s) in r.spins.iter().enumerate() {
        kd[k] = project(r, k, &kd[k]);
        let g = orbital_gradient(r, k, &j[k], &q[k], Some(&kd[k]));
        let error = (&g - &g.t()).iter().map(|x| x.abs()).fold(0., f64::max);
        ensure!(error<5e-5 && g.iter().all(|x|x.is_finite()),
            "nonstationary PT2 Lagrangian in spin channel {} (orbital residual {error:.3e} Eh). Tighten SCF convergence",k+1);
        let mut total = sym(&g) * 0.5;
        total
            .slice_mut(s![..s.occ, ..s.occ])
            .scaled_add(r.weight(), &s.oo());
        w.push(total);
    }
    Ok(Adjoint {
        rmo: q,
        d,
        w,
        kd,
        residual,
    })
}

/// First derivatives of SCF integrals in the fixed AO basis. The last three
/// perturbations are uniform electric fields with electronic Hamiltonian
/// +E dot r. For those perturbations S_X and the two-electron terms vanish.
pub(super) struct Bare {
    pub overlap: Vec<Mat>,
    pub fock: Vec<Vec<Mat>>,
    pub kd: Vec<Vec<Mat>>,
}

/// U=C^{-1} C_X, AO density response, and full AO/MO Fock derivatives.
/// A field direction carries the corresponding inverse field units.
pub(super) struct Motion {
    pub u: Vec<Mat>,
    pub p: Vec<Mat>,
    pub f: Vec<Mat>,
    pub fmo: Vec<Mat>,
}

/// C_X^t F C + C^t F C_X + C^t F_X C for real orbitals.
fn moving_fock(r: &Reference, k: usize, u: &Mat, f: &Mat) -> Mat {
    let half = r.l.matmul(&r.spins[k].fock, u);
    project(r, k, f) + &half + half.t()
}

/// Solve all 3N nuclear and three field directions together. The OO and VV
/// gauge U=-S_X/2 is smooth inside either subspace, even for equal energies.
/// A skew rotation across the frozen boundary enforces (F_MO)_iK,X=0.
/// The skew correction preserves P_X and so requires no further CPHF solve.
pub(super) fn displacements(
    r: &Reference,
    spins: &[Spin],
    ops: &mut Response,
    bare: &Bare,
) -> Result<(Vec<Motion>, CphfSolver, f64)> {
    let dims = bare.overlap.len();
    let mut rhs = Mat::zeros((r.nrot, dims));
    let mut rotations = Vec::with_capacity(dims);
    let mut metrics = Vec::with_capacity(dims);
    for sx in &bare.overlap {
        let mut us = Vec::new();
        let mut metric = Vec::new();
        for (k, s) in r.spins.iter().enumerate() {
            let mut u = project(r, k, sx) * (-0.5);
            let o = s.occ;
            metric.push(s.expand_oo(&r.l, u.slice(s![..o, ..o])) * (2. * r.weight()));
            u.slice_mut(s![..o, o..]).mapv_inplace(|v| v * 2.);
            u.slice_mut(s![o.., ..o]).fill(0.);
            us.push(u);
        }
        rotations.push(us);
        metrics.push(metric);
    }
    let columns = ops.potential_columns(&metrics)?;
    drop(metrics);
    for (x, (us, v)) in rotations.iter().zip(columns).enumerate() {
        for (k, s) in r.spins.iter().enumerate() {
            let bx = moving_fock(r, k, &us[k], &(&bare.fock[k][x] + &v[k]));
            for ((a, i), &idx) in s.map.indexed_iter() {
                rhs[(idx, x)] = -bx[(a + s.occ, i)];
            }
        }
    }
    let (solution, solver, residual) = solve::solve_pt2(r, &mut ops.kernel, &rhs)?;
    let mut densities = Vec::with_capacity(dims);
    for (x, u) in rotations.iter_mut().enumerate() {
        let mut p = Vec::new();
        for (k, s) in r.spins.iter().enumerate() {
            for ((a, i), &idx) in s.map.indexed_iter() {
                u[k][(a + s.occ, i)] = solution[(idx, x)];
                u[k][(i, a + s.occ)] -= solution[(idx, x)];
            }
            let mut du = Mat::zeros((r.nao(), r.nao()));
            du.slice_mut(s![.., ..s.occ])
                .assign(&u[k].slice(s![.., ..s.occ]));
            p.push(expand(r, k, &sym(&du)) * (2. * r.weight()));
        }
        densities.push(p);
    }
    let columns = ops.potential_columns(&densities)?;
    let mut result = Vec::with_capacity(dims);
    for (x, ((mut u, p), mut f)) in rotations
        .into_iter()
        .zip(densities)
        .zip(columns)
        .enumerate()
    {
        let mut fmo = Vec::new();
        for (k, s) in spins.iter().enumerate() {
            f[k] += &bare.fock[k][x];
            let mut b = moving_fock(r, k, &u[k], &f[k]);
            if !s.frozen.is_empty() {
                for &i in &s.active {
                    for &a in &s.frozen {
                        let delta = -b[(i, a)] / core_gap(s, i, a)?;
                        u[k][(i, a)] += delta;
                        u[k][(a, i)] -= delta;
                    }
                }
                b = moving_fock(r, k, &u[k], &f[k]);
            }
            fmo.push(sym(&b));
        }
        result.push(Motion { u, p, f, fmo });
    }
    Ok((result, solver, residual))
}
