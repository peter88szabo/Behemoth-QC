//! First and second nuclear derivatives of the discretized semilocal energy.
//!
//! Write U_i=(φᵢ,∇φᵢ) and z_k=w Σᵢ Uᵢᵀ L_k Uᵢ with w=2 (RKS) or 1
//! (UKS). G=Σ_k v_k L_k is a 4×4 matrix with a diagonal gradient block.
//! M_X=B_X U, B_X=C_oᵀ S_X C_o, gives the occupied-projector normalization.
//! At fixed occupied span, z_X=2w Σ Uᵢᵀ L (Uᵢ,X − Mᵢ,X/2).
//! This includes all metric response in the kernel contribution. The
//! stationary KS operator already includes the undifferentiated V_xc in
//! the overlap and second normalization terms of the HF-like assembly.

use super::super::ao_grid::{hessian_slot, third_slot, AoSpatialDerivatives};
use super::super::partition::BeckeHessianScratch;
use super::functional::{Descriptor, Local};
use crate::hamiltonian::hartree_fock::hessian::Reference;
use ndarray::Array2;

/// Value and three electronic-coordinate derivatives, in atomic units.
pub(super) type Jet = [f64; 4];

/// Symmetric bilinear form aᵀ L_k b, for ρ, gradient and kinetic density.
/// The last component uses τ=½∑ |∇φ|², without an extra spin factor.
#[inline]
pub(super) fn product(a: Jet, b: Jet) -> [f64; 5] {
    [
        a[0] * b[0],
        a[1] * b[0] + a[0] * b[1],
        a[2] * b[0] + a[0] * b[2],
        a[3] * b[0] + a[0] * b[3],
        0.5 * (a[1] * b[1] + a[2] * b[2] + a[3] * b[3]),
    ]
}

/// Apply Σ vₖ Lₖ. This handles the three rungs with a common layout.
#[inline]
pub(super) fn potential(v: &[f64], a: Jet) -> Jet {
    if v.len() == 1 {
        return [v[0] * a[0], 0., 0., 0.];
    }
    let tau = if v.len() == 5 { 0.5 * v[4] } else { 0. };
    [
        v[0] * a[0] + v[1] * a[1] + v[2] * a[2] + v[3] * a[3],
        v[1] * a[0] + tau * a[1],
        v[2] * a[0] + tau * a[2],
        v[3] * a[0] + tau * a[3],
    ]
}

#[inline]
pub(super) fn dot(a: Jet, b: Jet) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Accumulate a linear combination of MO values and gradients.
#[inline]
fn axpy(dst: &mut Jet, scale: f64, a: Jet) {
    for k in 0..4 {
        dst[k] += scale * a[k];
    }
}

/// Ordinary MO jets and XC descriptors on one point block. Coefficients
/// are fixed and shared by the nuclear assembly and the Krylov action.
pub(super) struct Block {
    // Each entry contains all MOs in (point,MO) order, one vector per spin.
    mo: Vec<Vec<Jet>>,
    pub z: Vec<Descriptor>,
}

impl Block {
    /// Borrow the orbital values and gradients already transformed for
    /// a closed-shell density, in point-major (point, MO) order.
    pub(super) fn restricted_jets(&self) -> &[Jet] {
        assert_eq!(self.mo.len(), 1);
        &self.mo[0]
    }

    /// Transform the four (one for LDA) AO planes by GEMM. The AO grid
    /// uses basis functions as rows and points as columns.
    pub fn new(r: &Reference, stride: usize, planes: &[Array2<f64>]) -> Self {
        let n = r.nao();
        let points = planes[0].ncols();
        let mut z = vec![[0.; 10]; points];
        let mut mo = Vec::new();
        for (s, space) in r.spins.iter().enumerate() {
            let mut u = vec![[0.; 4]; points * n];
            for (k, a) in planes.iter().take(stride.min(4)).enumerate() {
                let transformed = r.l.matmul_views(a.t(), space.c.view());
                for ((p, i), &x) in transformed.indexed_iter() {
                    u[p * n + i][k] = x;
                }
            }
            for (p, local) in z.iter_mut().enumerate() {
                for &a in &u[p * n..p * n + space.occ] {
                    let pair = product(a, a);
                    for l in 0..stride {
                        local[s * stride + l] += r.weight() * pair[l];
                    }
                }
            }
            mo.push(u);
        }
        Self { mo, z }
    }

    /// The point-local transition densities Z_{k,ai}=VₐᵀLₖUᵢ in (k,ai)
    /// row-major order. Each spin array occupies only its own columns.
    pub fn transitions(&self, r: &Reference, stride: usize, p: usize, z: &mut [f64]) {
        let n = r.nao();
        for (s, space) in r.spins.iter().enumerate() {
            let u = &self.mo[s][p * n..(p + 1) * n];
            for ((a, i), &rot) in space.map.indexed_iter() {
                let t = product(u[space.occ + a], u[i]);
                for k in 0..stride {
                    z[(k + s * stride) * r.nrot + rot] = t[k];
                }
            }
        }
    }
}

/// Occupied overlap derivatives B_X, stored as consecutive square
/// matrices in the same nuclear order as the Hessian.
pub(super) fn metric_blocks(r: &Reference, sx: &[Array2<f64>]) -> Vec<Vec<Array2<f64>>> {
    r.spins
        .iter()
        .map(|spin| {
            sx.iter()
                .map(|b| {
                    if spin.occ == 0 {
                        return Array2::zeros((0, 0));
                    }
                    let right = r.l.matmul_views(b.view(), spin.occupied());
                    r.l.matmul_views(spin.occupied().t(), right.view())
                })
                .collect()
        })
        .collect()
}

/// AO centre derivatives occur only for the pair (AO atom, grid owner).
/// Compute the moving-point spatial derivative, valid also for the gradient
/// entries of a jet. LDA never needs the third spatial derivative planes.
#[inline]
pub(super) fn first(ao: &AoSpatialDerivatives, index: (usize, usize), i: usize, gradient: bool) -> Jet {
    let mut a = [ao.planes[1 + i][index], 0., 0., 0.];
    if gradient {
        for k in 0..3 {
            a[1 + k] = ao.planes[hessian_slot(i, k)][index];
        }
    }
    a
}

#[inline]
pub(super) fn second(
    ao: &AoSpatialDerivatives,
    index: (usize, usize),
    i: usize,
    j: usize,
    gradient: bool,
) -> Jet {
    let mut a = [ao.planes[hessian_slot(i, j)][index], 0., 0., 0.];
    if gradient {
        for k in 0..3 {
            a[1 + k] = ao.planes[third_slot(i, j, k)][index];
        }
    }
    a
}

/// A worker accumulates both fixed-density and normalization terms. The
/// division by 2w is included in the mixed driving term, per the common
/// stationary solver convention. Energies and lengths are hartree and bohr.
pub(super) struct Nuclear {
    pub explicit: Array2<f64>,
    pub metric: Array2<f64>,
    pub rhs: Array2<f64>,
    // Per-spin scratch reused for every point. du includes virtuals,
    // the other derivatives only require the occupied orbitals.
    du: Vec<Jet>,
    bu: Vec<Jet>,
    gu: Vec<Jet>,
    gdu: Vec<Jet>,
    // At the last accumulated point, the nonlocal kernel needs both
    // fixed-coefficient and overlap-normalized descriptor derivatives.
    pub(super) ze: Vec<Descriptor>,
    pub(super) zt: Vec<Descriptor>,
    ke: Vec<Descriptor>,
    kt: Vec<Descriptor>,
    drive: Vec<Descriptor>,
}

impl Nuclear {
    /// Allocate coordinate scratch once, including separate nuclear
    /// derivatives of the explicit and normalized descriptors.
    pub fn new(r: &Reference, q: usize) -> Self {
        let n = r.nao();
        let o = r.spins.iter().map(|s| s.occ).max().unwrap_or(0);
        Self {
            explicit: Array2::zeros((q, q)),
            metric: Array2::zeros((q, q)),
            rhs: Array2::zeros((r.nrot, q)),
            du: vec![[0.; 4]; n * q],
            bu: vec![[0.; 4]; o * q],
            gu: vec![[0.; 4]; o],
            gdu: vec![[0.; 4]; o * q],
            ze: vec![[0.; 10]; q],
            zt: vec![[0.; 10]; q],
            ke: vec![[0.; 10]; q],
            kt: vec![[0.; 10]; q],
            drive: vec![[0.; 10]; q],
        }
    }

    /// Accumulate the non-kernel second derivatives on each spin and
    /// collect the total Cartesian descriptor derivatives. The point
    /// translates with its owner; therefore an AO on that atom has no
    /// spatial derivative. There is no displacement of the SCF solution.
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate(
        &mut self,
        r: &Reference,
        stride: usize,
        centers: &[usize],
        metric: &[Vec<Array2<f64>>],
        mo: &Block,
        ao: &AoSpatialDerivatives,
        p: usize,
        owner: usize,
        base: f64,
        weight: f64,
        partition: &BeckeHessianScratch,
        local: &Local,
    ) {
        let n = r.nao();
        let q = self.ze.len();
        let w = r.weight();
        let grad = stride > 1;
        self.ze.fill([0.; 10]);
        self.zt.fill([0.; 10]);
        for (s, spin) in r.spins.iter().enumerate() {
            let o = spin.occ;
            if o == 0 {
                continue;
            }
            let off = s * stride;
            let u = &mo.mo[s][p * n..(p + 1) * n];
            let g = &local.v[off..off + stride];
            for (i, &a) in u.iter().take(o).enumerate() {
                self.gu[i] = potential(g, a);
            }
            self.du.fill([0.; 4]);
            for (mu, &center) in centers.iter().enumerate() {
                if center == owner {
                    continue;
                }
                let c = spin.c.row(mu);
                // The adjoint of the MO transformation contracts d²AO
                // directly. Its four (X,Y) blocks have signs +,+,−,−.
                let mut left = [0.; 4];
                for i in 0..o {
                    axpy(&mut left, c[i], self.gu[i]);
                }
                for d in 0..3 {
                    let a = first(ao, (mu, p), d, grad);
                    let x = 3 * center + d;
                    let xx = 3 * owner + d;
                    if a != [0.; 4] {
                        for i in 0..n {
                            axpy(&mut self.du[x * n + i], -c[i], a);
                        }
                    }
                    for e in 0..3 {
                        let y = 3 * center + e;
                        let yy = 3 * owner + e;
                        let v = 2. * w * weight * dot(left, second(ao, (mu, p), d, e, grad));
                        self.explicit[(x, y)] += v;
                        self.explicit[(xx, yy)] += v;
                        self.explicit[(x, yy)] -= v;
                        self.explicit[(xx, y)] -= v;
                    }
                }
            }
            // Sum the other centres to obtain the owner's plus sign.
            for x in 0..q {
                if x / 3 == owner {
                    continue;
                }
                let xx = 3 * owner + x % 3;
                for i in 0..n {
                    let a = self.du[x * n + i];
                    axpy(&mut self.du[xx * n + i], -1., a);
                }
            }

            // Separate explicit from metric-driven derivatives so the
            // reported components are derivatives at fixed AO density and
            // changes due to orbital normalization, respectively.
            for x in 0..q {
                let b = &metric[s][x];
                for i in 0..o {
                    let mut bu = [0.; 4];
                    for j in 0..o {
                        axpy(&mut bu, b[(i, j)], u[j]);
                    }
                    self.bu[x * o + i] = bu;
                    let a = self.du[x * n + i];
                    self.gdu[x * o + i] = potential(g, a);
                    let e = product(u[i], a);
                    let m = product(u[i], bu);
                    for l in 0..stride {
                        self.ze[x][off + l] += 2. * w * e[l];
                        self.zt[x][off + l] += w * (2. * e[l] - m[l]);
                    }
                }
                // Differentiated bra and ket in V_xc, projected on vo.
                for ((a, i), &idx) in spin.map.indexed_iter() {
                    self.rhs[(idx, x)] -= weight
                        * (dot(self.du[x * n + o + a], self.gu[i])
                            + dot(u[o + a], self.gdu[x * o + i]));
                }
            }
            // Two first derivatives on different MO factors. Cross terms
            // with B have negative sign because d S_oo^-1 = -B.
            for x in 0..q {
                for y in 0..=x {
                    let mut e = 0.;
                    let mut m = 0.;
                    for i in 0..o {
                        e += dot(self.du[x * n + i], self.gdu[y * o + i]);
                        m -= dot(self.bu[x * o + i], self.gdu[y * o + i])
                            + dot(self.bu[y * o + i], self.gdu[x * o + i]);
                    }
                    self.add(x, y, 2. * w * weight * e, 2. * w * weight * m);
                }
            }
        }
        let d = stride * r.spins.len();
        for x in 0..q {
            let dw = base * partition.gradient[x];
            for k in 0..d {
                let mut e = 0.;
                let mut t = 0.;
                for l in 0..d {
                    e += local.f[k][l] * self.ze[x][l];
                    t += local.f[k][l] * self.zt[x][l];
                }
                self.ke[x][k] = weight * e;
                self.kt[x][k] = weight * t;
                self.drive[x][k] = dw * local.v[k] + weight * t;
            }
        }
        // d²(W e) = W_XY e + W_X v z_Y + W_Y v z_X + W z_Yᵀ f z_X
        //            + W v z_XY. Only the last term involved d²AO above.
        for x in 0..q {
            let dx = base * partition.gradient[x];
            for y in 0..=x {
                let dy = base * partition.gradient[y];
                let mut e = 0.;
                let mut t = 0.;
                for k in 0..d {
                    e += (dx * self.ze[y][k] + dy * self.ze[x][k]) * local.v[k]
                        + self.ke[x][k] * self.ze[y][k];
                    t += (dx * self.zt[y][k] + dy * self.zt[x][k]) * local.v[k]
                        + self.kt[x][k] * self.zt[y][k];
                }
                self.add(
                    x,
                    y,
                    base * partition.hessian[x * q + y] * local.energy + e,
                    t - e,
                );
            }
        }
        // Derivative of the quadrature weight and of the local potential.
        // Tying both spin-channel derivatives together here is essential
        // for UKS, where the XC kernel is not generally spin diagonal.
        for (s, spin) in r.spins.iter().enumerate() {
            let u = &mo.mo[s][p * n..(p + 1) * n];
            for ((a, i), &idx) in spin.map.indexed_iter() {
                let pair = product(u[spin.occ + a], u[i]);
                for x in 0..q {
                    let mut value = 0.;
                    for k in 0..stride {
                        value += pair[k] * self.drive[x][s * stride + k];
                    }
                    self.rhs[(idx, x)] -= value;
                }
            }
        }
    }

    /// The two nuclear derivatives commute. Accumulate a lower-triangle
    /// contraction and write its counterpart exactly once.
    #[inline]
    fn add(&mut self, x: usize, y: usize, e: f64, m: f64) {
        self.explicit[(x, y)] += e;
        self.metric[(x, y)] += m;
        if x != y {
            self.explicit[(y, x)] += e;
            self.metric[(y, x)] += m;
        }
    }
}
