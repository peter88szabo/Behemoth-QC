//! Polarized response for UKS and spin-adapted triplets.
//!
//! In place of a rank-four tensor with up to 10^4 entries per point,
//! expand the Cartesian kernel along z(t)=z+t Q+t² P. The coefficients
//! of t and t² are exactly k[Q] and k[P]+l[Q,Q]/2. This differentiates the
//! linear response Lagrangian of Furche and Ahlrichs, JCP 117, 7433 (2002).
//! The curvature is with respect to a density (in atomic units), not the
//! polarization parameter of the uniform gas.
use super::{lda, mgga, Descriptor, Local, Raw, ResponseXc, SingletChange};
use crate::correlation::dft::functionals::{spin_index, SpinHigher};
use anyhow::{ensure, Result};
use std::sync::OnceLock;

/// UV rows of the two-spin invariant map. Only gradient dot products
/// are quadratic. Their Jacobian variation is obtained by suppressing
/// the density and kinetic rows and replacing z by the direction.
type Jacobian = [[f64; 10]; 7];
fn jac(z: &Descriptor, stride: usize, base: bool) -> Jacobian {
    let mut j = [[0.; 10]; 7];
    for s in 0..2 {
        if base {
            j[s][s * stride] = 1.;
            if stride == 5 {
                j[5 + s][s * stride + 4] = 1.;
            }
        }
        for t in s..2 {
            for k in 1..4 {
                j[2 + s + t][s * stride + k] += z[t * stride + k];
                j[2 + s + t][t * stride + k] += z[s * stride + k];
            }
        }
    }
    j
}

/// Pack LibXC variables (rho_a,rho_b,sigma_aa,sigma_ab,sigma_bb,tau_a,tau_b).
/// Laplacians are absent. Only the leading five channels enter a GGA.
fn invariants(z: &[Descriptor], stride: usize) -> [Vec<f64>; 7] {
    let mut y: [Vec<_>; 7] = std::array::from_fn(|_| vec![0.; z.len()]);
    for (p, g) in z.iter().enumerate() {
        for s in 0..2 {
            y[s][p] = g[s * stride];
            if stride == 5 {
                y[5 + s][p] = g[s * stride + 4];
            }
            for t in s..2 {
                y[2 + s + t][p] = (1..4).map(|k| g[s * stride + k] * g[t * stride + k]).sum();
            }
        }
    }
    y
}

/// Precompute symmetric index permutations for all mixed spin terms.
/// The factors for unlike spins arise from the full Cartesian sums.
struct Indices {
    k: [[[usize; 7]; 7]; 7],
    l: [[[[usize; 7]; 7]; 7]; 7],
}
fn indices() -> &'static Indices {
    static MAP: OnceLock<Indices> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut m = Indices {
            k: [[[0; 7]; 7]; 7],
            l: [[[[0; 7]; 7]; 7]; 7],
        };
        for a in 0..7 {
            for b in 0..7 {
                for c in 0..7 {
                    m.k[a][b][c] = spin_index([a, b, c]);
                    for d in 0..7 {
                        m.l[a][b][c][d] = spin_index([a, b, c, d]);
                    }
                }
            }
        }
        m
    })
}

/// Differentiate J^T e'' J + sum_m e'_m y''_m twice along z(t).
/// With u=JQ and v=JP+B(Q,Q)/2, the second coefficient of the
/// invariant kernel is e'''[v]+e''''[u,u]/2. The Cartesian pullback
/// also has two moving Jacobians and the y'' term.
fn changes<const N: usize>(
    z: &Descriptor,
    p: &Descriptor,
    q: &Descriptor,
    f: &Raw,
    h: &SpinHigher,
    m: usize,
) -> SingletChange<N> {
    let s = N / 2;
    let [j, jq, jp] = [jac(z, s, true), jac(q, s, false), jac(p, s, false)];
    let mut u = [0.; 7];
    let mut v = [0.; 7];
    for i in 0..m {
        for a in 0..N {
            u[i] += j[i][a] * q[a];
            v[i] += j[i][a] * p[a] + 0.5 * jq[i][a] * q[a];
        }
    }
    let mut first = Raw::default();
    let mut second = Raw::default();
    let map = indices();
    for i in 0..m {
        for b in 0..=i {
            let (mut f1, mut f2) = (0., 0.);
            for k in 0..m {
                let t = h.k[map.k[i][b][k]];
                f1 += t * u[k];
                f2 += t * v[k];
                for d in 0..=k {
                    f2 += if d == k { 0.5 } else { 1. } * h.l[map.l[i][b][k][d]] * u[k] * u[d];
                }
            }
            first.set(i, b, f1);
            second.set(i, b, f2);
        }
    }
    for i in 0..m {
        for b in 0..m {
            first.v[i] += f.f[i][b] * u[b];
            second.v[i] += f.f[i][b] * v[b] + 0.5 * first.f[i][b] * u[b];
        }
    }
    let a = first.cartesian(z, s, 2);
    let b = second.cartesian(z, s, 2);
    let mut tmp = [[[0.; 10]; 7]; 3];
    for i in 2..5 {
        for k in 0..m {
            for d in 0..N {
                tmp[0][i][d] += f.f[i][k] * j[k][d];
                tmp[1][i][d] += first.f[i][k] * j[k][d];
                tmp[2][i][d] += f.f[i][k] * jq[k][d];
            }
        }
    }
    let mut c = [[[0.; N]; N]; 2];
    for i in 0..N {
        for d in 0..=i {
            let mut c1 = a.f[i][d];
            let mut c2 = b.f[i][d];
            for k in 2..5 {
                c1 += jq[k][i] * tmp[0][k][d] + jq[k][d] * tmp[0][k][i];
                c2 += jp[k][i] * tmp[0][k][d]
                    + jp[k][d] * tmp[0][k][i]
                    + jq[k][i] * (tmp[1][k][d] + tmp[2][k][d])
                    + jq[k][d] * tmp[1][k][i];
            }
            c[0][i][d] = c2;
            c[0][d][i] = c2;
            c[1][i][d] = c1;
            c[1][d][i] = c1;
        }
    }
    c
}

impl ResponseXc {
    /// Spin density response needs partials with respect to magnetization.
    /// The presence of charge-only fourth derivatives is insufficient.
    pub(crate) fn has_spin_fourth(&self) -> bool {
        match self {
            Self::Lda(x) => x.supports_spin_lxc(),
            Self::Gga(g) => g.has_spin_fourth(),
            Self::Tau(x) => x.supports_spin_lxc(),
        }
    }
    /// Evaluate the polarized energy and its first two partial derivatives
    /// on the same quadrature that supplies the stationary functional.
    fn spin_raw(&self, y: &[Vec<f64>; 7]) -> Result<Vec<Raw>> {
        let mut r: Vec<_> = (0..y[0].len()).map(|_| Raw::default()).collect();
        match self {
            Self::Lda(l) => lda(l, y, false, &mut r)?,
            Self::Gga(g) => return g.raw(y, 2),
            Self::Tau(t) => mgga(t, y, false, &mut r)?,
        }
        Ok(r)
    }
    /// Pull back spin derivatives onto the density, three gradients and
    /// (for tau functionals) kinetic energy of each spin at every point.
    pub(super) fn spin_local(&self, z: &[Descriptor]) -> Result<Vec<Local>> {
        let s = self.stride();
        let raw = self.spin_raw(&invariants(z, s))?;
        raw.iter()
            .zip(z)
            .map(|(r, p)| {
                let l = r.cartesian(p, s, 2);
                ensure!(
                    l.energy.is_finite()
                        && l.v
                            .iter()
                            .chain(l.f.iter().flatten())
                            .all(|v| v.is_finite()),
                    "non-finite spin kernel"
                );
                Ok(l)
            })
            .collect()
    }
    /// Form the two contracted kernel changes for the stationary density
    /// and transition, before storing them across the orbital solve.
    pub(super) fn spin_changes<const N: usize>(
        &self,
        z: &[Descriptor],
        p: &[Descriptor],
        q: &[Descriptor],
    ) -> Result<Vec<SingletChange<N>>> {
        ensure!(
            N == 2 * self.stride() && z.len() == q.len() && z.len() == p.len(),
            "invalid spin XC response dimensions"
        );
        let y = invariants(z, self.stride());
        let raw = self.spin_raw(&y)?;
        let mut h = vec![SpinHigher::zero(); z.len()];
        let m = match self {
            Self::Lda(l) => {
                for (d, (k, v)) in h.iter_mut().zip(l.spin_high(&y[0], &y[1])?) {
                    d.k[..4].copy_from_slice(&k);
                    d.l[..5].copy_from_slice(&v);
                }
                2
            }
            Self::Gga(g) => {
                for (x, w) in &g.parts {
                    if *w != 0. {
                        x.add_spin_high(&y, *w, &mut h)?;
                    }
                }
                5
            }
            Self::Tau(t) => {
                t.add_spin_high(&y, &mut h)?;
                7
            }
        };
        (0..z.len())
            .map(|i| {
                let c = changes(&z[i], &p[i], &q[i], &raw[i], &h[i], m);
                ensure!(
                    c.iter().flatten().flatten().all(|a| a.is_finite()),
                    "non-finite spin curvature at batch point {i}"
                );
                Ok(c)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Compare the two analytical coefficients with a symmetric stencil
    /// of the independently implemented Cartesian kernel at three unequal
    /// spin polarizations. All variables and mixed-spin terms are excited.
    fn check<const N: usize>(name: &str) -> Result<()> {
        let f = ResponseXc::for_excitation(name)?;
        ensure!(f.has_spin_fourth(), "missing spin lxc for {name}");
        let mut z = [[0.; 10]; 3];
        let mut p = z;
        let mut q = z;
        for i in 0..3 {
            for s in 0..2 {
                let b = s * N / 2;
                z[i][b..b + 4].copy_from_slice(&[
                    0.26 + 0.07 * i as f64 + 0.03 * s as f64,
                    0.07,
                    -0.01 - 0.09 * s as f64,
                    0.2 - 0.06 * i as f64,
                ]);
                if N == 10 {
                    z[i][b + 4] = 0.71 + 0.23 * s as f64;
                }
            }
            for j in 0..N {
                p[i][j] = 0.02 * (j as f64 - 4.1);
                q[i][j] = 0.13 * ((j + 3 * i + 1) as f64).cos();
            }
        }
        let c = f.spin_changes::<N>(&z, &p, &q)?;
        let sample = |t: f64| {
            let a: Vec<Descriptor> = (0..3)
                .map(|i| std::array::from_fn(|k| z[i][k] + t * (q[i][k] + t * p[i][k])))
                .collect();
            f.local(&a, 2)
        };
        // SCAN's gradient switches can vary on a much shorter density
        // scale. Check the truncation error with a smaller test step.
        let d = if name == "mgga_x_scan+mgga_c_scan" {
            0.0004
        } else {
            0.002
        };
        let (lo2, lo, mid, hi, hi2) = (
            sample(-2. * d)?,
            sample(-d)?,
            sample(0.)?,
            sample(d)?,
            sample(2. * d)?,
        );
        let mut err = 0.0_f64;
        for i in 0..3 {
            for a in 0..N {
                for b in 0..N {
                    let [l2, l, m, h, h2] = [&lo2, &lo, &mid, &hi, &hi2].map(|v| v[i].f[a][b]);
                    let first = (8. * (h - l) - h2 + l2) / (12. * d);
                    let second = (16. * (h + l) - 30. * m - h2 - l2) / (24. * d * d);
                    for (j, x) in [second, first].into_iter().enumerate() {
                        err = err.max((c[i][j][a][b] - x).abs() / (1. + x.abs()));
                    }
                }
            }
        }
        eprintln!("{name} max scaled spin kernel error {err:.4e}");
        ensure!(err < 2e-6, "spin XC change mismatch for {name}");
        Ok(())
    }
    #[test]
    fn polarized_kernel_changes() -> Result<()> {
        for s in [
            "lda_x+lda_c_vwn",
            "gga_x_pbe+gga_c_pbe",
            "hyb_gga_xc_b3lyp",
            "hyb_gga_xc_cam_b3lyp",
        ] {
            check::<8>(s)?;
        }
        for s in [
            "mgga_x_tpss+mgga_c_tpss",
            "hyb_mgga_xc_tpssh",
            "hyb_mgga_x_m06_2x+mgga_c_m06_2x",
            "hyb_mgga_xc_revtpssh",
            "mgga_x_r2scan+mgga_c_r2scan",
            "hyb_mgga_xc_r2scan0",
            "hyb_mgga_x_wr2scan+mgga_c_r2scan",
            "mgga_x_scan+mgga_c_scan",
        ] {
            check::<10>(s)?;
        }
        Ok(())
    }
}
