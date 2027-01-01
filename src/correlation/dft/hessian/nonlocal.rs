//! Nuclear and orbital curvature of the self-consistent VV10 energy.
//!
//! The nonlocal grid has its own moving Becke weights W. At each site
//! Y=(Wρ,ω₀,κ) depends on the total z=(ρ,∇ρ). Denote by R the motion of
//! the point positions with their parent atoms. For two perturbations X,U
//! the energy derivative is
//!
//! E_XU = E_Y Y_XU + Y_Xᵀ B Y_U + Y_Xᵀ E_YR R_U
//!        + R_Xᵀ E_RY Y_U + R_Xᵀ E_RR R_U,   B = E_YY.
//!
//! The first term contains local AO, weight and metric curvature. The
//! remaining terms describe interpoint coupling. Nuclear derivatives
//! are in Eh/bohr². All orbital driving terms follow the occupied-virtual
//! rotation convention of the stationary HF/KS solver.

mod pair_action;

use super::super::{
    partition::BeckeHessianScratch,
    vv10::response::{energy, fields, Field, Site, Square, Triple},
    vv10_integrator::PreparedVv10,
    BeckePartition, RksOptions,
};
use super::{
    functional::{Descriptor, Local},
    point::{Block, Jet, Nuclear},
};
use crate::hamiltonian::hartree_fock::hessian::Reference;
use crate::molecule::Molecule;
use crate::numeric::tensor_contractions::row_major_gemm;
use anyhow::{ensure, Result};
use ndarray::Array2;

/// Fixed-site chain rule. The same spin-summed 4×4 block contributes
/// to every spin pair, including the two unlike-spin terms in UKS.
struct SiteKernel {
    jacobian: [Jet; 3],
    local: [Jet; 4],
    diagonal: Square,
}

impl SiteKernel {
    /// Local piece Y_zᵀ E_Y and Σ_l E_Yl Y_l,zz. The weight is already
    /// part of Y. These coefficients therefore multiply unit weight in
    /// the ordinary AO derivative assembly.
    fn local_derivatives(&self, adjoint: Triple, spins: usize) -> Local {
        let mut local = Local::default();
        for k in 0..4 * spins {
            local.v[k] = (0..3).map(|a| self.jacobian[a][k % 4] * adjoint[a]).sum();
            for l in 0..4 * spins {
                local.f[k][l] = self.local[k % 4][l % 4];
            }
        }
        local
    }

    /// Convert a change in the total density jet to a fixed-weight dY.
    #[inline]
    fn project(&self, v: Jet) -> Triple {
        std::array::from_fn(|k| dot(&self.jacobian[k], &v))
    }
}

/// Four-component real contraction of a (ρ,∇ρ) row with a perturbation.
#[inline]
fn dot(a: &Jet, b: &Jet) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// In a restricted reference the first block already has both spins
/// and the second is zero. In UKS add the two physical spin blocks.
#[inline]
fn total(z: &Descriptor) -> Jet {
    std::array::from_fn(|k| z[k] + z[4 + k])
}

/// A single transition occupies only its own spin's columns. Return
/// Z for total ρ,∇ρ without the factor 2w associated with a rotation.
fn transitions(mo: &Block, r: &Reference, point: usize, work: &mut [f64]) {
    // The alpha slice subsequently contains both spin contributions.
    work.fill(0.);
    mo.transitions(r, 4, point, work);
    if r.spins.len() == 2 {
        let (alpha, beta) = work.split_at_mut(4 * r.nrot);
        for (a, b) in alpha.iter_mut().zip(beta.iter()) {
            *a += b;
        }
    }
}

/// Storage for the quadrature and the small site-local kernels. Fields
/// carrying explicit nuclear indices are released after assembly, even
/// when the orbital solve uses matrix-free response.
pub(super) struct Nonlocal {
    nl: PreparedVv10,
    partition: BeckePartition,
    expected: f64,
    sites: Vec<Site>,
    kernels: Vec<SiteKernel>,
}

const BLOCK: usize = 32;

impl Nonlocal {
    /// Use the nonlocal grid's own partition radii and saved SCF parameters.
    pub fn new(
        mol: &Molecule,
        options: &RksOptions,
        nl: PreparedVv10,
        expected: f64,
    ) -> Result<Self> {
        ensure!(expected.is_finite(), "invalid VV10 energy for Hessian");
        let partition = super::super::vv10::gradient::partition(mol, options)?;
        Ok(Self {
            nl,
            partition,
            expected,
            sites: Vec::new(),
            kernels: Vec::new(),
        })
    }

    /// The original quadrature and basis coexist with the semilocal grid.
    pub fn storage(&self) -> usize {
        self.nl.reserved_bytes.saturating_add(
            self.partition
                .atom_count()
                .saturating_pow(2)
                .saturating_mul(16),
        )
    }

    /// Conservative peak in bytes. At most P sites survive screening.
    /// Two 3P×d projections, the 3P×q mixed fields, local derivatives,
    /// two small matrix products and one tile per worker are included.
    /// In the matrix-free path d=2q, independent of the rotation count.
    pub fn workspace(&self, r: &Reference, q: u128, dense: bool) -> u128 {
        let p = self.nl.grid.len() as u128;
        let m = r.nrot as u128;
        let n = r.nao() as u128;
        let d = 2 * q + if dense { m } else { 0 };
        let tile = 9 * (pair_action::TILE as u128).pow(2) * rayon::current_num_threads() as u128;
        let ao = (BLOCK as u128) * (48 * n + if dense { 8 * m } else { 0 });
        8 * (p * (144 + 10 * q + 6 * d)
            + 3 * d * d
            + tile
            + ao
            + 16 * m
            + 4 * n * n
            + 12 * q * q
            + 4096)
    }

    /// Reconstruct the SCF total density on the independent quadrature.
    /// Keep the same density threshold and angular orders as its potential.
    fn prepare(&mut self, r: &Reference, q: usize) -> Result<Vec<Field>> {
        let mut density = r.spins[0].density.clone();
        if r.spins.len() == 2 {
            density += r.spins[1].density;
        }
        let (points, gradients) = self.nl.descriptors(&density)?;
        self.sites.reserve(points.len());
        for (i, &p) in points.iter().enumerate() {
            if let Some(site) =
                Site::from_point(i, self.nl.grid.owners()[i], p, self.nl.parameters)?
            {
                self.sites.push(site);
            }
        }
        let fields = fields(&self.sites, self.nl.parameters, q);
        let actual = energy(&self.sites, &fields, self.nl.parameters);
        ensure!(
            (actual - self.expected).abs() <= 2e-8 * (1. + self.expected.abs()),
            "VV10 Hessian energy {actual:.12} differs from the SCF {:.12} Eh",
            self.expected
        );
        self.kernels = self
            .sites
            .iter()
            .zip(&fields)
            .map(|(site, field)| {
                let p = points[site.index];
                let (jacobian, local) = site.density_derivatives(
                    p.density,
                    gradients[site.index],
                    p.weight,
                    self.nl.parameters.c,
                    field.y,
                );
                SiteKernel {
                    jacobian,
                    local,
                    diagonal: field.diagonal,
                }
            })
            .collect();
        Ok(fields)
    }

    /// Project both explicit and metric-normalized nuclear changes into Y
    /// at a single site. The additional q=Wρ product rule and explicit
    /// pair-distance curvature are independent of the AO-only contraction.
    fn nuclear_site(
        &self,
        i: usize,
        field: &Field,
        rho: f64,
        scratch: &BeckeHessianScratch,
        z: &[f64],
        nuclear: &mut Nuclear,
        x: &mut Array2<f64>,
    ) {
        let q = nuclear.explicit.nrows();
        let m = nuclear.rhs.nrows();
        let site = &self.sites[i];
        let kernel = &self.kernels[i];
        let base = self.nl.grid.base_weights()[site.index];
        let adjoint = field.y[0];
        for a in 0..q {
            let dw = base * scratch.gradient[a];
            let e = total(&nuclear.ze[a]);
            let t = total(&nuclear.zt[a]);
            let fixed = kernel.project(e);
            let norm = kernel.project(t);
            for k in 0..3 {
                x[(3 * i + k, a)] = fixed[k];
                x[(3 * i + k, q + a)] = norm[k];
                nuclear.explicit[(3 * site.owner + k, a)] += field.rr[a][k];
            }
            x[(3 * i, a)] += rho * dw;
            x[(3 * i, q + a)] += rho * dw;
            for b in 0..q {
                let db = base * scratch.gradient[b];
                let fixed = dw * total(&nuclear.ze[b])[0] + db * e[0];
                let norm = dw * total(&nuclear.zt[b])[0] + db * t[0];
                nuclear.explicit[(a, b)] +=
                    adjoint * (rho * base * scratch.hessian[a * q + b] + fixed);
                nuclear.metric[(a, b)] += adjoint * (norm - fixed);
            }
            for rot in 0..m {
                nuclear.rhs[(rot, a)] -= adjoint * dw * z[rot];
            }
        }
    }

    /// Assemble local second derivatives using the same normalized occupied
    /// projector as for GGA. The first 2q columns of X contain Y_X for both
    /// choices of the metric, followed in dense mode by Y_z Z. Keep the
    /// orbital contribution of Σ_l E_Yl Y_l,zz separate from the pair term.
    pub fn assemble(
        &mut self,
        r: &Reference,
        centers: &[usize],
        metric: &[Vec<Array2<f64>>],
        nuclear: &mut Nuclear,
        mut orbital: Option<&mut Array2<f64>>,
    ) -> Result<()> {
        let q = nuclear.explicit.nrows();
        let m = r.nrot;
        let dense = orbital.is_some();
        let fields = self.prepare(r, q)?;
        let rows = 3 * self.sites.len();
        if rows == 0 {
            return Ok(());
        }
        let mut x = Array2::zeros((rows, 2 * q + if dense { m } else { 0 }));
        let mut scratch = BeckeHessianScratch::new(self.partition.atom_count());
        let mut z = vec![0.; 4 * m * r.spins.len()];
        let mut u = vec![0.; if dense { 4 * m * BLOCK } else { 0 }];
        let mut v = vec![0.; u.len()];
        let mut next = 0;
        for start in (0..self.nl.grid.len()).step_by(BLOCK) {
            let end = (start + BLOCK).min(self.nl.grid.len());
            if next == self.sites.len() || self.sites[next].index >= end {
                continue;
            }
            let ao = self
                .nl
                .basis
                .spatial_derivatives(self.nl.grid.batch(start..end), true);
            let mo = Block::new(r, 4, &ao.planes);
            let first = next;
            while next < self.sites.len() && self.sites[next].index < end {
                let i = next;
                next += 1;
                let site = &self.sites[i];
                let kernel = &self.kernels[i];
                let point = site.index - start;
                let base = self.nl.grid.base_weights()[site.index];
                let fraction =
                    self.partition
                        .owner_weight_hessian(site.position, site.owner, &mut scratch);
                ensure!(
                    (base * fraction - self.nl.grid.weights()[site.index]).abs()
                        <= 5e-13 * (1. + base.abs()),
                    "VV10 Hessian partition differs from the SCF at point {}",
                    site.index
                );
                let local = kernel.local_derivatives(fields[i].y, r.spins.len());
                // Set base=0 and weight=1. The adjoints already include W,
                // and nuclear_site handles all derivatives of W explicitly.
                nuclear.accumulate(
                    r, 4, centers, metric, &mo, &ao, point, site.owner, 0., 1., &scratch, &local,
                );
                transitions(&mo, r, point, &mut z);
                self.nuclear_site(
                    i,
                    &fields[i],
                    total(&mo.z[point])[0],
                    &scratch,
                    &z,
                    nuclear,
                    &mut x,
                );
                if dense {
                    let offset = 4 * m * (i - first);
                    u[offset..offset + 4 * m].copy_from_slice(&z[..4 * m]);
                    for rot in 0..m {
                        let jet = std::array::from_fn(|b| z[b * m + rot]);
                        for a in 0..4 {
                            v[offset + a * m + rot] = dot(&kernel.local[a], &jet);
                        }
                        let dz = kernel.project(jet);
                        for a in 0..3 {
                            x[(3 * i + a, 2 * q + rot)] = dz[a];
                        }
                    }
                }
            }
            if let Some(matrix) = orbital.as_deref_mut() {
                if m != 0 {
                    row_major_gemm(
                        true,
                        false,
                        m,
                        m,
                        4 * (next - first),
                        2. * r.weight(),
                        &u,
                        m,
                        &v,
                        m,
                        1.,
                        matrix.as_slice_mut().unwrap(),
                        m,
                    );
                }
            }
        }
        // K=XᵀBX and D=Xᵀ E_YR. There is one mixed term on each
        // nuclear leg, but the Cartesian position is fixed for rotations.
        let bx = pair_action::multiply(&self.sites, &self.kernels, &x);
        let c = Array2::from_shape_fn((rows, q), |(i, a)| fields[i / 3].yr[a][i % 3]);
        let k = r.l.matmul_views(x.t(), bx.view());
        let d = r.l.matmul_views(x.t(), c.view());
        for a in 0..q {
            for b in 0..q {
                let fixed = k[(a, b)] + d[(a, b)] + d[(b, a)];
                let norm = k[(q + a, q + b)] + d[(q + a, b)] + d[(q + b, a)];
                nuclear.explicit[(a, b)] += fixed;
                nuclear.metric[(a, b)] += norm - fixed;
            }
        }
        if let Some(matrix) = orbital {
            for ai in 0..m {
                for a in 0..q {
                    nuclear.rhs[(ai, a)] -= k[(2 * q + ai, q + a)] + d[(2 * q + ai, a)];
                }
                for bj in 0..m {
                    matrix[(ai, bj)] += 2. * r.weight() * k[(2 * q + ai, 2 * q + bj)];
                }
            }
        } else {
            // Recover only the driving columns from a new pass over Z,
            // avoiding the grid × orbital matrix in a streamed calculation.
            self.visit_transitions(r, |i, z| {
                for ai in 0..m {
                    let dz = self.kernels[i].project(std::array::from_fn(|b| z[b * m + ai]));
                    for a in 0..q {
                        for l in 0..3 {
                            nuclear.rhs[(ai, a)] -=
                                dz[l] * (bx[(3 * i + l, q + a)] + c[(3 * i + l, a)]);
                        }
                    }
                }
            });
        }
        Ok(())
    }

    /// Recompute only AO values and gradients when applying the projected
    /// orbital kernel. No displaced SCFs or spatial third derivatives enter.
    fn visit_transitions(&self, r: &Reference, mut visit: impl FnMut(usize, &[f64])) {
        let mut next = 0;
        let mut z = vec![0.; 4 * r.nrot * r.spins.len()];
        for start in (0..self.nl.grid.len()).step_by(BLOCK) {
            let end = (start + BLOCK).min(self.nl.grid.len());
            if next == self.sites.len() || self.sites[next].index >= end {
                continue;
            }
            let ao = self
                .nl
                .basis
                .evaluate_batch_with_gradient(self.nl.grid.batch(start..end));
            let mut planes = vec![ao.values];
            planes.extend(ao.gradient);
            let mo = Block::new(r, 4, &planes);
            while next < self.sites.len() && self.sites[next].index < end {
                transitions(&mo, r, self.sites[next].index - start, &mut z);
                visit(next, &z[..4 * r.nrot]);
                next += 1;
            }
        }
    }

    /// Action 2w Zᵀ(F + JᵀBJ)Z x without constructing a matrix in
    /// transition space. Only two projections and one tiled pair pass
    /// are needed per trial vector. The direct and dense paths use
    /// identical local derivatives F and Jacobians J.
    pub fn apply(&self, r: &Reference, x: &[f64], out: &mut [f64]) {
        let m = r.nrot;
        if m == 0 || self.sites.is_empty() {
            return;
        }
        let mut dx = vec![[0.; 4]; self.sites.len()];
        let mut dy = Array2::zeros((3 * self.sites.len(), 1));
        self.visit_transitions(r, |i, z| {
            for (dst, row) in dx[i].iter_mut().zip(z.chunks_exact(m)) {
                *dst = row.iter().zip(x).map(|(a, b)| a * b).sum();
            }
            let change = self.kernels[i].project(dx[i]);
            for l in 0..3 {
                dy[(3 * i + l, 0)] = change[l];
            }
        });
        let db = pair_action::multiply(&self.sites, &self.kernels, &dy);
        self.visit_transitions(r, |i, z| {
            let kernel = &self.kernels[i];
            for (k, row) in z.chunks_exact(m).enumerate() {
                let df = dot(&kernel.local[k], &dx[i])
                    + (0..3)
                        .map(|l| kernel.jacobian[l][k] * db[(3 * i + l, 0)])
                        .sum::<f64>();
                let scale = 2. * r.weight() * df;
                for (dst, src) in out.iter_mut().zip(row) {
                    *dst += scale * src;
                }
            }
        });
    }
}
