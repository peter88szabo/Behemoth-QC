//! Derivatives of the discrete VV10 pair energy (atomic units).
//!
//! A point has three scalar descriptors Y=(q,ω,κ), q=Wρ, and position r.
//! Treat Y and r as independent until the final AO and moving-grid chain
//! rule. This keeps the nonlocal kernel to three rows per grid point even
//! for UKS. The two spins enter only through the total density.
//!
//! E = β Σ q_i + 1/2 Σ_ij q_i q_j Φ(a,b), with t=|r_i-r_j|²,
//! a=ω_i t+κ_i, b=ω_j t+κ_j and Φ=-3/[2ab(a+b)]. Differentiate both
//! endpoints, including i=j. An ordered row sum already accounts for the
//! 1/2 by symmetry. No grid-by-grid array is stored.

use super::{Vv10Parameters, Vv10Point, MIN_DENSITY};
use anyhow::{ensure, Result};
use rayon::prelude::*;

pub(crate) type Triple = [f64; 3];
pub(crate) type Square = [Triple; 3];

/// Compact inner-loop quantities. The larger density Jacobians are
/// formed outside the double sum to keep the pair traversal cacheable.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Site {
    pub index: usize,
    pub owner: usize,
    pub position: Triple,
    pub q: f64,
    pub omega: f64,
    pub kappa: f64,
}

impl Site {
    /// Apply exactly the selection in vv10::evaluate. The derivatives
    /// are one-sided if a point is exactly on the density threshold.
    pub fn from_point(
        index: usize,
        owner: usize,
        p: Vv10Point,
        params: Vv10Parameters,
    ) -> Result<Option<Self>> {
        ensure!(
            p.density.is_finite()
                && p.weight.is_finite()
                && p.sigma.is_finite()
                && p.sigma >= 0.
                && p.position.iter().all(|x| x.is_finite()),
            "invalid VV10 response point"
        );
        if p.density < MIN_DENSITY || p.weight == 0. {
            return Ok(None);
        }
        let gap = params.c * (p.sigma / p.density.powi(2)).powi(2);
        Ok(Some(Self {
            index,
            owner,
            position: p.position,
            q: p.weight * p.density,
            omega: (gap + (4. * std::f64::consts::PI / 3.) * p.density).sqrt(),
            kappa: params.k_factor() * p.density.powf(1. / 6.),
        }))
    }

    /// Return Y_z and Σ_l v_l Y_l,zz for z=(ρ,∇ρ), at fixed W.
    /// The extra weight derivative dq=ρ dW and d²q=dW dρ'+dW' dρ
    /// are contracted separately. For ω=√F use
    /// ω_xy=(F_xy/2-ω_x ω_y)/ω. All expressions are regular at ∇ρ=0.
    pub fn density_derivatives(
        &self,
        rho: f64,
        grad: Triple,
        weight: f64,
        c: f64,
        v: Triple,
    ) -> ([[f64; 4]; 3], [[f64; 4]; 4]) {
        let s = grad.iter().map(|x| x * x).sum::<f64>();
        let coeff = c / rho.powi(4);
        let gap = coeff * s * s;
        let mut j = [[0.; 4]; 3];
        let mut f = [[0.; 4]; 4];
        j[0][0] = weight;
        j[1][0] = (2. * std::f64::consts::PI / 3. - 2. * gap / rho) / self.omega;
        j[2][0] = self.kappa / (6. * rho);
        f[0][0] = 10. * gap / rho.powi(2);
        for k in 0..3 {
            j[1][k + 1] = 2. * coeff * s * grad[k] / self.omega;
            f[0][k + 1] = -8. * coeff * s * grad[k] / rho;
            f[k + 1][0] = f[0][k + 1];
            for l in 0..3 {
                f[k + 1][l + 1] =
                    2. * coeff * (2. * grad[k] * grad[l] + if k == l { s } else { 0. });
            }
        }
        for k in 0..4 {
            for l in 0..4 {
                f[k][l] = v[1] * (f[k][l] - j[1][k] * j[1][l]) / self.omega;
            }
        }
        f[0][0] -= v[2] * 5. * self.kappa / (36. * rho.powi(2));
        (j, f)
    }
}

/// First derivatives with respect to Y_i and r_i, plus the same-end
/// Y_i,Y_i block. Mixed geometry terms are needed only for a Hessian.
/// Each entry in yr is ∂²E/(∂Y_i ∂R_X), and rr is the three rows
/// of the explicit distance derivative belonging to this endpoint.
#[derive(Default)]
pub(crate) struct Field {
    pub y: Triple,
    pub position: Triple,
    pub diagonal: Square,
    pub yr: Vec<Triple>,
    pub rr: Vec<Triple>,
}

/// Pair value, logarithmic first derivatives, and factors used by
/// the mixed and same-end second derivatives. a,b>0 on retained sites.
struct Pair {
    t: f64,
    d: Triple,
    phi: f64,
    a: f64,
    b: f64,
    aa: f64,
    ab: f64,
    bb: f64,
}

impl Pair {
    /// Differentiate the three inverse factors analytically. For example
    /// Φ_ab=Φ[(1/a+1/(a+b))(1/b+1/(a+b))+1/(a+b)²].
    #[inline]
    fn new(i: &Site, j: &Site) -> Self {
        let d: Triple = std::array::from_fn(|k| i.position[k] - j.position[k]);
        let t = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let a = i.omega * t + i.kappa;
        let b = j.omega * t + j.kappa;
        let u = a.recip();
        let v = b.recip();
        let s = (a + b).recip();
        let phi = -1.5 * u * v * s;
        let la = -u - s;
        let lb = -v - s;
        Self {
            t,
            d,
            phi,
            a: phi * la,
            b: phi * lb,
            aa: phi * (la * la + u * u + s * s),
            ab: phi * (la * lb + s * s),
            bb: phi * (lb * lb + v * v + s * s),
        }
    }
}

/// Coupling of two distinct endpoint arguments. Include i=j here too,
/// because the same-end diagonal on its own lacks the self-pair cross
/// term. Reversing the direction transposes this 3×3 block.
#[inline]
pub(crate) fn cross(i: &Site, j: &Site) -> Square {
    let p = Pair::new(i, j);
    let u = j.q * p.b;
    let v = i.q * p.a;
    let k = i.q * j.q * p.ab;
    [
        [p.phi, p.t * u, u],
        [p.t * v, p.t * p.t * k, p.t * k],
        [v, p.t * k, k],
    ]
}

/// Compute the endpoint derivatives. Passing zero for ncoord requests
/// only gradients. Storage is O(Ngrid × Natom) for a Hessian and linear
/// in grid size for a gradient. Each row has a deterministic sum order.
pub(crate) fn fields(points: &[Site], params: Vv10Parameters, ncoord: usize) -> Vec<Field> {
    let beta = params.beta();
    points
        .par_iter()
        .map(|i| {
            let mut out = Field {
                y: [beta, 0., 0.],
                yr: vec![[0.; 3]; ncoord],
                rr: vec![[0.; 3]; ncoord],
                ..Default::default()
            };
            for j in points {
                let p = Pair::new(i, j);
                let qq = i.q * j.q;
                let fa = qq * p.a;
                let ft = qq * (i.omega * p.a + j.omega * p.b);
                out.y[0] += j.q * p.phi;
                out.y[1] += p.t * fa;
                out.y[2] += fa;
                for k in 0..3 {
                    out.position[k] += 2. * p.d[k] * ft;
                }
                if ncoord == 0 {
                    continue;
                }
                let aa = qq * p.aa;
                out.diagonal[0][1] += p.t * j.q * p.a;
                out.diagonal[0][2] += j.q * p.a;
                out.diagonal[1][1] += p.t * p.t * aa;
                out.diagonal[1][2] += p.t * aa;
                out.diagonal[2][2] += aa;
                // Relative positions do not move within an owner's grid.
                if i.owner == j.owner {
                    continue;
                }
                let fat = qq * (i.omega * p.aa + j.omega * p.ab);
                let dyt = [j.q * (i.omega * p.a + j.omega * p.b), fa + p.t * fat, fat];
                let ftt = qq
                    * (i.omega * i.omega * p.aa
                        + 2. * i.omega * j.omega * p.ab
                        + j.omega * j.omega * p.bb);
                for k in 0..3 {
                    let x = 3 * i.owner + k;
                    let y = 3 * j.owner + k;
                    for l in 0..3 {
                        let mixed = 2. * p.d[k] * dyt[l];
                        out.yr[x][l] += mixed;
                        out.yr[y][l] -= mixed;
                        let distance =
                            4. * p.d[k] * p.d[l] * ftt + if k == l { 2. * ft } else { 0. };
                        out.rr[x][l] += distance;
                        out.rr[y][l] -= distance;
                    }
                }
            }
            for k in 0..3 {
                for l in 0..k {
                    out.diagonal[k][l] = out.diagonal[l][k];
                }
            }
            out
        })
        .collect()
}

/// Reconstruct the double sum with the counterterm counted once.
/// Used to verify the retained derivative quadrature against the SCF.
pub(crate) fn energy(points: &[Site], fields: &[Field], params: Vv10Parameters) -> f64 {
    let beta = params.beta();
    points
        .iter()
        .zip(fields)
        .map(|(p, v)| 0.5 * p.q * (v.y[0] + beta))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two sites on the same centre, another on a different centre.
    /// Differentiate the original energy and all first derivatives,
    /// including the self pair and translated-endpoint cross blocks.
    #[test]
    fn pair_hessian_and_position_terms_are_energy_derivatives() -> Result<()> {
        let params = Vv10Parameters { b: 6.0, c: 0.01 };
        let mut sites = Vec::new();
        for (k, (position, owner, rho)) in [
            ([0.1, -0.4, 0.2], 0, 0.3),
            ([0.8, 0.3, 1.1], 0, 0.16),
            ([1.2, -0.5, -0.3], 1, 0.22),
        ]
        .into_iter()
        .enumerate()
        {
            sites.push(
                Site::from_point(
                    k,
                    owner,
                    Vv10Point {
                        position,
                        density: rho,
                        weight: (k + 2) as f64,
                        sigma: 0.008,
                    },
                    params,
                )?
                .unwrap(),
            );
        }
        let v = fields(&sites, params, 6);
        let q = sites.len() * 3;
        // Stack scalar endpoint derivatives, then three translations
        // of each owner. This is the matrix that is never stored in CPKS.
        let mut h = vec![vec![0.; q + 6]; q + 6];
        for (i, p) in sites.iter().enumerate() {
            for (j, r) in sites.iter().enumerate() {
                let c = cross(p, r);
                for k in 0..3 {
                    for l in 0..3 {
                        h[3 * i + k][3 * j + l] += c[k][l];
                        if i == j {
                            h[3 * i + k][3 * j + l] += v[i].diagonal[k][l];
                        }
                    }
                }
            }
            for x in 0..6 {
                for k in 0..3 {
                    h[3 * i + k][q + x] += v[i].yr[x][k];
                    h[q + x][3 * i + k] += v[i].yr[x][k];
                    h[q + 3 * p.owner + k][q + x] += v[i].rr[x][k];
                }
            }
        }
        let evaluate = |a: &[Site]| {
            let g = fields(a, params, 0);
            let mut first = vec![0.; q + 6];
            for (p, s) in a.iter().zip(&g) {
                for l in 0..3 {
                    first[3 * p.index + l] += s.y[l];
                    first[q + 3 * p.owner + l] += s.position[l];
                }
            }
            (energy(a, &g, params), first)
        };
        let (_, first) = evaluate(&sites);
        let step = 2e-5;
        for x in 0..q + 6 {
            let offset = |d: f64| {
                let mut a = sites.clone();
                if x < q {
                    let p = &mut a[x / 3];
                    match x % 3 {
                        0 => p.q += d,
                        1 => p.omega += d,
                        _ => p.kappa += d,
                    }
                } else {
                    for p in &mut a {
                        if p.owner == (x - q) / 3 {
                            p.position[x % 3] += d;
                        }
                    }
                }
                evaluate(&a)
            };
            let (ep, gp) = offset(step);
            let (em, gm) = offset(-step);
            assert!((first[x] - (ep - em) / (2. * step)).abs() < 2e-11);
            for y in 0..q + 6 {
                assert!(
                    (h[x][y] - (gp[y] - gm[y]) / (2. * step)).abs() < 2e-11,
                    "pair block {x},{y}"
                );
                assert!((h[x][y] - h[y][x]).abs() < 1e-14);
            }
        }
        Ok(())
    }

    /// Compare the full Cartesian pullback to the existing potential
    /// on a nonspherical density and at a stationary point (σ=0).
    #[test]
    fn cartesian_density_mapping_includes_all_second_derivatives() -> Result<()> {
        let params = Vv10Parameters { b: 6.0, c: 0.01 };
        let v = [0.6, 0.5, -0.2];
        let value = |z: [f64; 4]| {
            let g = [z[1], z[2], z[3]];
            let p = Vv10Point {
                density: z[0],
                sigma: g.iter().map(|x| x * x).sum(),
                weight: 0.73,
                position: [0.; 3],
            };
            let site = Site::from_point(0, 0, p, params).unwrap().unwrap();
            let (j, f) = site.density_derivatives(z[0], g, p.weight, params.c, v);
            let grad: [f64; 4] = std::array::from_fn(|k| (0..3).map(|a| j[a][k] * v[a]).sum());
            (
                v[0] * site.q + v[1] * site.omega + v[2] * site.kappa,
                grad,
                f,
            )
        };
        for z in [[0.35, 0.01, -0.17, 0.25], [0.2, 0., 0., 0.]] {
            let (_, g, f) = value(z);
            let h = 2e-6;
            for k in 0..4 {
                let mut p = z;
                let mut m = z;
                p[k] += h;
                m[k] -= h;
                let (ep, gp, _) = value(p);
                let (em, gm, _) = value(m);
                assert!((g[k] - (ep - em) / (2. * h)).abs() < 2e-8);
                for l in 0..4 {
                    assert!((f[k][l] - (gp[l] - gm[l]) / (2. * h)).abs() < 2e-8);
                }
            }
        }
        Ok(())
    }
}
