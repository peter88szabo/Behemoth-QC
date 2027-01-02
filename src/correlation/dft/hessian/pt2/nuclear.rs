//! Partial derivatives of the GGA part of E_ref(P) + D:F(P).
//!
//! At one moving point z=L(P), d=L(D) are linear in *fixed AO* density
//! matrices. For local energy e, potential v, kernel f and a=f d, write
//! u = e + v.d. Its first partial is (v+a).z_X + v.d_X. The two
//! nonlinear terms required in addition to the ordinary KS curvature are
//! z_X^t k[d] z_Y and z_X^t f d_Y + d_X^t f z_Y. Terms involving changes
//! to the density matrices themselves are assembled by the PT2 response
//! code. No occupied-space metric derivative belongs on this grid twice.

use super::super::point::{dot, first, potential, product, second, Jet};
use super::{
    action, inner, Cubic, CubicFields, Descriptor, Mat, Pt2Grid, Reference, Third, XcHessian,
};
use crate::correlation::dft::{
    ao_grid::AoSpatialDerivatives,
    partition::{BeckeGradientScratch, BeckeHessianScratch},
};
use crate::numeric::{blas_threads::SingleThreadedBlas, linalg::LinAlg};
use anyhow::{ensure, Result};
use rayon::prelude::*;

/// Partial derivatives for one contiguous grid range. Only Hessian jobs
/// allocate nuclear AO response panels or save third derivatives.
struct Partial {
    gradient: Vec<f64>,
    h: Mat,
    fock: Vec<Vec<Mat>>,
    kd: Vec<Vec<Mat>>,
    third: Vec<CubicFields>,
}

/// Values of sum_j density_ij U_j for U_j=(phi_j, grad phi_j), computed
/// by four matrix products for the whole grid block.
pub(super) fn contract(l: &LinAlg, p: &Mat, ao: &[Mat; 4]) -> [Mat; 4] {
    std::array::from_fn(|k| l.matmul(p, &ao[k]))
}

/// Gather the four components of a jet at one point.
#[inline]
pub(super) fn jet(planes: &[Mat; 4], i: usize, p: usize) -> Jet {
    std::array::from_fn(|k| planes[k][[i, p]])
}

/// Coordinates of a point owned by A relative to a basis centre B
/// move with R_A - R_B. Scatter a second derivative in these relative
/// coordinates to the four signed blocks of the laboratory Hessian.
#[inline]
pub(super) fn scatter(h: &mut Mat, o: usize, i: usize, j: usize, x: usize, y: usize, value: f64) {
    h[[o + x, o + y]] += value;
    h[[i + x, o + y]] -= value;
    h[[o + x, j + y]] -= value;
    h[[i + x, j + y]] += value;
}

/// Accumulate the two derivatives of the AO factors at fixed local
/// coefficients. In v.z_XY, the second derivative on one factor has
/// weight two, as does the product of first derivatives when summing all
/// ordered AO pairs. Mixed AO/potential derivatives have one term per leg.
#[allow(clippy::too_many_arguments)]
fn ao_curvature(
    out: &mut Partial,
    ao: &AoSpatialDerivatives,
    point: usize,
    owner: usize,
    centers: &[usize],
    s: usize,
    weight: f64,
    p: &Mat,
    d: &Mat,
    phi: &[Jet],
    du: &[[Jet; 3]],
    up: &[Jet],
    ud: &[Jet],
    v: &[f64],
    a: &[f64],
    ve: &[f64],
) {
    let o = 3 * owner;
    for (i, &atom) in centers.iter().enumerate() {
        if atom == owner {
            continue;
        }
        let ci = 3 * atom;
        let vp = potential(ve, up[i]);
        let vd = potential(v, ud[i]);
        for x in 0..3 {
            for y in 0..3 {
                let u = second(ao, (i, point), x, y, true);
                scatter(
                    &mut out.h,
                    o,
                    ci,
                    ci,
                    x,
                    y,
                    2. * weight * (dot(u, vp) + dot(u, vd)),
                );
            }
        }
        for (j, &other) in centers.iter().enumerate() {
            let vj = potential(v, phi[j]);
            let aj = potential(a, phi[j]);
            for x in 0..3 {
                let w = weight * dot(du[i][x], vj);
                let b = weight * dot(du[i][x], aj);
                for (u, t) in [(i, j), (j, i)] {
                    out.fock[s][o + x][[u, t]] += w;
                    out.fock[s][ci + x][[u, t]] -= w;
                    out.kd[s][o + x][[u, t]] += b;
                    out.kd[s][ci + x][[u, t]] -= b;
                }
            }
            if other == owner {
                continue;
            }
            for y in 0..3 {
                let py = potential(ve, du[j][y]);
                let dy = potential(v, du[j][y]);
                for x in 0..3 {
                    let t = p[[i, j]] * dot(du[i][x], py) + d[[i, j]] * dot(du[i][x], dy);
                    scatter(&mut out.h, o, ci, 3 * other, x, y, 2. * weight * t);
                }
            }
        }
    }
}

impl Pt2Grid {
    /// Integrate one worker's points. The weight derivatives refer to
    /// normalized Becke fractions, so multiply by the original unpartitioned
    /// radial/angular weight. No division by a small fraction is needed.
    fn partial(&self, r: &Reference, d: &[Mat], worker: usize, hess: bool) -> Result<Partial> {
        let atoms = self.partition.atom_count();
        let n = r.nao();
        let q = 3 * atoms;
        let ns = self.spins;
        let dim = 4 * ns;
        // The moving-point weight enters the force only through dw/dR.
        // Reverse differentiation of the normalized Becke partition gives
        // all 3N entries in one sweep over the atom pairs. Accumulate the
        // second derivative of that partition only for force constants.
        let mut second = hess.then(|| BeckeHessianScratch::new(atoms));
        let mut first_weight = (!hess).then(|| BeckeGradientScratch::new(atoms));
        let mut dw = vec![[0.; 3]; atoms];
        let mut out = Partial {
            gradient: vec![0.; q],
            h: Mat::zeros((q, q)),
            fock: Vec::new(),
            kd: Vec::new(),
            third: Vec::new(),
        };
        if hess {
            out.fock = vec![vec![Mat::zeros((n, n)); q]; ns];
            out.kd = out.fock.clone();
        }
        let mut zx = vec![[0.; 10]; q];
        let mut dx = vec![[0.; 10]; q];
        let mut ux = vec![0.; q];
        let mut phi = vec![[0.; 4]; n];
        let mut du = vec![[[0.; 4]; 3]; n];
        let mut up = vec![[0.; 4]; n];
        let mut ud = vec![[0.; 4]; n];
        for b in &self.batches[self.range(worker)] {
            let b = self.active_batch(b);
            let points = self.grid.batch(b.range());
            let ao = self.basis.spatial_derivatives(points, hess);
            let dir = b.descriptor(&self.l, d);
            let pu: Vec<_> = r
                .spins
                .iter()
                .map(|s| contract(&self.l, s.density, &b.planes))
                .collect();
            let delta: Vec<_> = d.iter().map(|m| contract(&self.l, m, &b.planes)).collect();
            let mut pot = Vec::new();
            let mut change = Vec::new();
            if hess {
                pot = vec![vec![[0.; 10]; b.z.len()]; q];
                change = pot.clone();
                out.third
                    .push(CubicFields::new(self.functional.cubic(&b.z, &dir, ns)?, ns));
            }
            for (p, l) in b.local.full().iter().enumerate() {
                let owner = points.owners[p];
                let base = self.grid.base_weights()[b.start + p];
                let weight = points.weights[p];
                let (fraction, dw_flat) = if let Some(s) = &mut second {
                    let f = self
                        .partition
                        .owner_weight_hessian(points.point(p), owner, s);
                    (f, s.gradient.as_slice())
                } else {
                    let f = self.partition.owner_weight_gradient(
                        points.point(p),
                        owner,
                        first_weight.as_mut().expect("gradient partition workspace"),
                        &mut dw,
                    );
                    (f, dw.as_flattened())
                };
                ensure!(
                    (weight - base * fraction).abs() <= 5e-13 * (1. + base.abs()),
                    "double-hybrid quadrature partition changed at point {}",
                    b.start + p
                );
                let u = l.energy + inner(&l.v, &dir[p], dim);
                let a = action(&l.f, &dir[p], dim);
                let ve: Descriptor = std::array::from_fn(|k| l.v[k] + a[k]);
                zx.fill([0.; 10]);
                dx.fill([0.; 10]);
                for i in 0..n {
                    phi[i] = jet(&b.planes, i, p);
                    if self.centers[i] != owner {
                        for x in 0..3 {
                            du[i][x] = first(&ao, (i, p), x, true);
                        }
                    }
                }
                for s in 0..ns {
                    for (i, &atom) in self.centers.iter().enumerate() {
                        if atom == owner {
                            continue;
                        }
                        up[i] = jet(&pu[s], i, p);
                        ud[i] = jet(&delta[s], i, p);
                        for x in 0..3 {
                            let z = product(du[i][x], up[i]);
                            let t = product(du[i][x], ud[i]);
                            for k in 0..4 {
                                let j = 4 * s + k;
                                zx[3 * owner + x][j] += 2. * z[k];
                                zx[3 * atom + x][j] -= 2. * z[k];
                                dx[3 * owner + x][j] += 2. * t[k];
                                dx[3 * atom + x][j] -= 2. * t[k];
                            }
                        }
                    }
                    if hess {
                        let span = 4 * s..4 * s + 4;
                        ao_curvature(
                            &mut out,
                            &ao,
                            p,
                            owner,
                            &self.centers,
                            s,
                            weight,
                            r.spins[s].density,
                            &d[s],
                            &phi,
                            &du,
                            &up,
                            &ud,
                            &l.v[span.clone()],
                            &a[span.clone()],
                            &ve[span],
                        );
                    }
                }
                for x in 0..q {
                    ux[x] = inner(&ve, &zx[x], dim) + inner(&l.v, &dx[x], dim);
                    out.gradient[x] += base * dw_flat[x] * u + weight * ux[x];
                }
                let Some(scratch) = &second else {
                    continue;
                };
                let k = out.third.last().unwrap();
                for x in 0..q {
                    let wx = base * scratch.gradient[x];
                    let fx = action(&l.f, &zx[x], dim);
                    let gx = action(&l.f, &dx[x], dim);
                    let kx = k.apply(p, &zx[x], dim);
                    for i in 0..dim {
                        pot[x][p][i] = wx * l.v[i] + weight * fx[i];
                        change[x][p][i] = wx * a[i] + weight * (gx[i] + kx[i]);
                    }
                    for y in 0..=x {
                        let fixed = inner(&fx, &zx[y], dim)
                            + inner(&kx, &zx[y], dim)
                            + inner(&gx, &zx[y], dim)
                            + inner(&fx, &dx[y], dim);
                        let t = base * scratch.hessian[x * q + y] * u
                            + wx * ux[y]
                            + base * scratch.gradient[y] * ux[x]
                            + weight * fixed;
                        out.h[[x, y]] += t;
                        if x != y {
                            out.h[[y, x]] += t;
                        }
                    }
                }
            }
            // Project the point-potential factor of the AO derivatives.
            // ao_curvature has already differentiated the two AO factors.
            if hess {
                for s in 0..ns {
                    for x in 0..q {
                        b.project(&self.l, &pot[x], s, &mut out.fock[s][x]);
                        b.project(&self.l, &change[x], s, &mut out.kd[s][x]);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Add partial derivatives in Eh/bohr and Eh/bohr², preserving the
    /// order of batches in the returned k[D] data for the final CPKS step.
    pub(super) fn nuclear(
        &self,
        r: &Reference,
        d: &[Mat],
        gradient: &mut [[f64; 3]],
        mut second: Option<XcHessian<'_>>,
    ) -> Result<Option<Box<dyn Cubic + '_>>> {
        let hess = second.is_some();
        let _guard = SingleThreadedBlas::acquire();
        let parts: Vec<_> = (0..self.workers)
            .into_par_iter()
            .map(|w| self.partial(r, d, w, hess))
            .collect::<Result<_>>()?;
        let mut change = Vec::new();
        for part in parts {
            for (v, t) in gradient.iter_mut().flatten().zip(part.gradient) {
                *v += t;
            }
            if let Some(target) = &mut second {
                *target.h += &part.h;
                for s in 0..self.spins {
                    for x in 0..target.h.nrows() {
                        target.fock[s][x] += &part.fock[s][x];
                        target.kd[s][x] += &part.kd[s][x];
                    }
                }
                change.extend(part.third);
            }
        }
        Ok(if hess {
            Some(Box::new(Third { data: self, change }))
        } else {
            None
        })
    }
}
