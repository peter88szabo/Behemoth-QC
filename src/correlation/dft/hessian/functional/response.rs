//! Local XC derivatives for the restricted excited-state Lagrangian.
//!
//! The two spin-summed directions P (relaxed difference) and Q (transition)
//! have the normalization fixed by the TDDFT gradient. In the Liu--Liang
//! contraction only K[P]+L[Q,Q]/2 and K[Q] need to survive the grid pass.
//! Keep the 4x4 GGA and 5x5 tau layouts distinct even on a large grid.

use super::{lda, mgga, Change, Descriptor, Local, Raw, SingletChange, WeightedGga};
use crate::correlation::dft::functionals::{
    libxc_semilocal_family, packed_mgga_index as packed, LibxcAssembledLda, LibxcAssembledMgga,
    LibxcSemilocalFamily, MggaKernelFunctional, MggaThirdDerivativeFunctional,
    RestrictedMggaKernelOutput, RestrictedMggaThirdDerivativeOutput,
};
use anyhow::{bail, ensure, Result};

/// Semilocal terms only. The exact-exchange operator is differentiated
/// separately, using the same fixed Coulomb kernel as the SCF calculation.
pub(crate) enum ResponseXc {
    Lda(LibxcAssembledLda),
    Gga(WeightedGga),
    Tau(LibxcAssembledMgga),
}

impl ResponseXc {
    /// Resolve the exact combination used in the response, including all
    /// semilocal mix coefficients supplied by a LibXC hybrid.
    pub(crate) fn for_excitation(spec: &str) -> Result<Self> {
        match libxc_semilocal_family(spec)? {
            LibxcSemilocalFamily::Lda => Ok(Self::Lda(LibxcAssembledLda::parse(spec)?)),
            LibxcSemilocalFamily::Mgga | LibxcSemilocalFamily::HybridMgga => {
                Ok(Self::Tau(LibxcAssembledMgga::for_response(spec)?.0))
            }
            _ => Ok(Self::Gga(WeightedGga::for_excitation(spec)?)),
        }
    }

    /// Require derivatives of n epsilon_xc through fourth order for every
    /// active component before selecting an analytical excited Hessian.
    pub(crate) fn has_fourth(&self) -> bool {
        match self {
            Self::Lda(l) => l.supports_spin_lxc(),
            Self::Gga(g) => g.has_fourth(),
            Self::Tau(m) => m.supports_restricted_lxc(),
        }
    }

    /// Fitted response currently has derivatives of full-range
    /// three-centre integrals and the Coulomb metric only. Detect the
    /// actual exchange kernel here, including hybrid pairs supplied as
    /// explicit LibXC names, before selecting a Hessian implementation.
    pub(crate) fn require_full_range(spec: &str) -> Result<()> {
        ensure!(
            super::Functional::parse(spec)?.2.is_none(),
            "range-separated excited states require exact reference and response integrals"
        );
        Ok(())
    }

    /// Per-spin row length in (n, grad n [, tau]) coordinates.
    pub(in super::super) fn stride(&self) -> usize {
        match self {
            // The common moving-grid panels also store three spatial
            // gradients per density. All their LDA coefficients are zero.
            Self::Lda(_) | Self::Gga(_) => 4,
            Self::Tau(_) => 5,
        }
    }

    /// Return the SCF energy density and Cartesian first/second derivatives
    /// in atomic units. A singlet uses total n and total positive tau.
    pub(in super::super) fn local(&self, z: &[Descriptor], spins: usize) -> Result<Vec<Local>> {
        if spins == 2 {
            return self.spin_local(z);
        }
        match self {
            Self::Lda(l) => {
                let mut y = std::array::from_fn(|_| Vec::new());
                for s in 0..spins {
                    y[s] = z.iter().map(|p| p[4 * s]).collect();
                }
                let mut r: Vec<_> = (0..z.len()).map(|_| Raw::default()).collect();
                lda(l, &y, spins == 1, &mut r)?;
                Ok(r.iter()
                    .zip(z)
                    .map(|(r, p)| r.cartesian(p, 4, spins))
                    .collect())
            }
            Self::Gga(g) => g.local(z, spins),
            Self::Tau(m) => {
                ensure!(
                    spins == 1,
                    "meta-GGA excited Hessian requires a restricted reference"
                );
                let mut r: Vec<_> = (0..z.len()).map(|_| Raw::default()).collect();
                mgga(m, &invariants(z), true, &mut r)?;
                Ok(r.iter().zip(z).map(|(r, p)| r.cartesian(p, 5, 1)).collect())
            }
        }
    }

    /// The separate ground-state perturbative doubles correction uses the
    /// original spin-resolved GGA cubic contraction only.
    pub(in super::super) fn cubic(
        &self,
        z: &[Descriptor],
        d: &[Descriptor],
        spins: usize,
    ) -> Result<Vec<Change>> {
        match self {
            Self::Gga(g) => g.cubic(z, d, spins),
            Self::Lda(_) | Self::Tau(_) => bail!("double-hybrid curvature requires a GGA"),
        }
    }

    /// Form the only two Cartesian matrices needed by the singlet Hessian.
    /// No derivative of the kinetic-energy density is discarded, including
    /// mixed sigma/tau terms. Each result is checked before caching it.
    pub(in super::super) fn singlet_changes<const N: usize>(
        &self,
        z: &[Descriptor],
        delta: &[Descriptor],
        q: &[Descriptor],
    ) -> Result<Vec<SingletChange<N>>> {
        if N == 8 || N == 10 {
            return self.spin_changes(z, delta, q);
        }
        let m = match self {
            Self::Lda(l) => {
                ensure!(
                    N == 4 && z.len() == q.len() && z.len() == delta.len(),
                    "invalid LDA curvature dimensions"
                );
                let rho: Vec<_> = z.iter().map(|p| 0.5 * p[0]).collect();
                // For n_a=n_b=n/2 the j-th total-density derivative
                // is (partial_a+partial_b)^j / 2^j. The stationary energy
                // contains e'[P] and e''[Q,Q]/2. Only (rho,rho) survives.
                return l
                    .spin_high(&rho, &rho)?
                    .into_iter()
                    .enumerate()
                    .map(|(i, (k, t))| {
                        let k = (k[0] + 3. * (k[1] + k[2]) + k[3]) / 8.;
                        let t = (t[0] + 4. * (t[1] + t[3]) + 6. * t[2] + t[4]) / 16.;
                        let mut c = [[[0.; N]; N]; 2];
                        c[0][0][0] = k * delta[i][0] + 0.5 * t * q[i][0] * q[i][0];
                        c[1][0][0] = k * q[i][0];
                        ensure!(
                            c[0][0][0].is_finite() && c[1][0][0].is_finite(),
                            "non-finite singlet LDA curvature at point {i}"
                        );
                        Ok(c)
                    })
                    .collect();
            }
            Self::Gga(g) => return g.singlet_changes(z, delta, q),
            Self::Tau(m) => m,
        };
        ensure!(
            N == 5 && z.len() == q.len() && z.len() == delta.len(),
            "invalid singlet meta-GGA grid dimensions"
        );
        let u = invariants(z);
        if let Some(partials) = m.orbital_partials(&u[0], &u[2], &u[5]) {
            return partials
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let pair = a.changes::<N>(&z[i], &delta[i], &q[i]).0;
                    ensure!(
                        pair.iter().flatten().flatten().all(|v| v.is_finite()),
                        "non-finite iso-orbital curvature at batch point {i}"
                    );
                    Ok(pair)
                })
                .collect();
        }
        let mut f = vec![RestrictedMggaKernelOutput::default(); z.len()];
        let mut k = vec![RestrictedMggaThirdDerivativeOutput::default(); z.len()];
        m.evaluate_restricted_kernel_batch(&u[0], &u[2], &u[5], &mut f)?;
        m.evaluate_restricted_third_derivative_batch(&u[0], &u[2], &u[5], &mut k)?;
        let l = m.restricted_lxc(&u[0], &u[2], &u[5])?;
        (0..z.len())
            .map(|p| {
                let pair = contract(&z[p], &delta[p], &q[p], &f[p], &k[p], &l[p]);
                ensure!(
                    pair.iter().flatten().flatten().all(|v| v.is_finite()),
                    "non-finite singlet meta-GGA curvature at batch point {p}"
                );
                Ok(pair)
            })
            .collect()
    }
}

/// Pack unpolarized LibXC invariants into the existing SCF derivative layout.
/// n, sigma=grad n dot grad n, tau have units bohr^-3, bohr^-8, bohr^-5.
fn invariants(z: &[Descriptor]) -> [Vec<f64>; 7] {
    let mut u: [Vec<f64>; 7] = Default::default();
    u[0] = z.iter().map(|p| p[0]).collect();
    u[2] = z
        .iter()
        .map(|p| p[1..4].iter().map(|x| x * x).sum())
        .collect();
    u[5] = z.iter().map(|p| p[4]).collect();
    u
}

/// Chain rule for F(n, |g|^2, tau). Only sigma has nonzero second
/// derivative B(a,b)=2 a_g dot b_g. First contract the invariant derivatives
/// with Jp, Jq. Then add every B*F''', B*F'' and B*B*F'' partition. This
/// avoids constructing rank-three or rank-four Cartesian tensors per point.
fn contract<const N: usize>(
    z: &Descriptor,
    p: &Descriptor,
    q: &Descriptor,
    f: &RestrictedMggaKernelOutput,
    k: &RestrictedMggaThirdDerivativeOutput,
    l: &[f64; 15],
) -> SingletChange<N> {
    let s = [f.density_sigma, f.sigma_sigma, f.sigma_tau];
    let k = [
        k.rrr, k.rrs, k.rrt, k.rss, k.rst, k.rtt, k.sss, k.sst, k.stt, k.ttt,
    ];
    let bilinear = |a: &Descriptor, b: &Descriptor| 2. * (a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
    let jac = |a: &Descriptor| [a[0], bilinear(z, a), a[4]];
    let (jp, jq, bqq) = (jac(p), jac(q), bilinear(q, q));
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut kp = [[0.; 3]; 3];
    let mut kq = kp;
    let mut lqq = kp;
    for a in 0..3 {
        for b in 0..=a {
            for c in 0..3 {
                let v = k[packed([a, b, c])];
                kp[a][b] += v * jp[c];
                kq[a][b] += v * jq[c];
                for d in 0..3 {
                    lqq[a][b] += l[packed([a, b, c, d])] * jq[c] * jq[d];
                }
            }
            kp[b][a] = kp[a][b];
            kq[b][a] = kq[a][b];
            lqq[b][a] = lqq[a][b];
        }
    }
    let col = |i: usize| match i {
        0 => (0, 1., 0., 0.),
        4 => (2, 1., 0., 0.),
        _ => (1, 2. * z[i], 2. * p[i], 2. * q[i]),
    };
    let mut out = [[[0.; N]; N]; 2];
    for i in 0..N {
        let (a, x, pi, qi) = col(i);
        for j in 0..=i {
            let (b, y, pj, qj) = col(j);
            let bij = if i == j && a == 1 { 2. } else { 0. };
            let dp = x * y * kp[a][b] + bij * dot(s, jp) + pi * y * s[b] + pj * x * s[a];
            let dq = x * y * kq[a][b] + bij * dot(s, jq) + qi * y * s[b] + qj * x * s[a];
            let dqq = x * y * lqq[a][b]
                + bij * dot(kq[1], jq)
                + bqq * x * y * k[packed([1, a, b])]
                + 2. * (qi * y * kq[1][b] + qj * x * kq[1][a])
                + s[1] * (bij * bqq + 2. * qi * qj);
            out[0][i][j] = dp + 0.5 * dqq;
            out[1][i][j] = dq;
            out[0][j][i] = out[0][i][j];
            out[1][j][i] = out[1][i][j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Differentiate the Cartesian SCF kernel and an independent cubic
    /// direction in tests only. A non-axial gradient, signed tau changes
    /// and a three-point batch exercise every mixed partial and FFI stride.
    #[test]
    fn tau_singlet_local_derivatives() -> Result<()> {
        for spec in [
            "mgga_x_m06_l+mgga_c_m06_l",
            "mgga_x_scan+mgga_c_scan",
            "mgga_x_r2scan+mgga_c_r2scan",
            "hyb_mgga_xc_r2scanh",
            "hyb_mgga_xc_r2scan0",
            "hyb_mgga_xc_r2scan50",
            "hyb_mgga_x_scan0+mgga_c_scan",
            "hyb_mgga_xc_b88b95",
            "hyb_mgga_x_m05+mgga_c_m05",
            "hyb_mgga_x_m05_2x+mgga_c_m05_2x",
            "hyb_mgga_x_m06+mgga_c_m06",
            "hyb_mgga_x_m06_2x+mgga_c_m06_2x",
            "hyb_mgga_x_m06_hf+mgga_c_m06_hf",
            "hyb_mgga_x_m08_hx+mgga_c_m08_hx",
            "hyb_mgga_x_m08_so+mgga_c_m08_so",
            "hyb_mgga_x_revm06+mgga_c_revm06",
            "hyb_mgga_x_mn15+mgga_c_mn15",
            "hyb_mgga_xc_pw6b95",
            "hyb_mgga_x_m11+mgga_c_m11",
            "hyb_mgga_x_revm11+mgga_c_revm11",
            "hyb_mgga_x_mn12_sx+mgga_c_mn12_sx",
            "hyb_mgga_x_m06_sx+mgga_c_m06_sx",
            "hyb_mgga_x_wr2scan+mgga_c_r2scan",
            "hyb_mgga_xc_lc_tmlyp",
            "mgga_x_tpss+mgga_c_tpss",
            "mgga_x_revtpss+mgga_c_revtpss",
            "hyb_mgga_xc_tpssh",
            "hyb_mgga_xc_revtpssh",
            "hyb_mgga_xc_tpss0",
        ] {
            let f = ResponseXc::for_excitation(spec)?;
            assert!(f.has_fourth(), "{spec}");
            let z = [
                [0.36, -0.07, 0.04, 0.09, 0.31, 0., 0., 0., 0., 0.],
                [0.71, 0.17, 0.08, -0.11, 1.94, 0., 0., 0., 0., 0.],
                // alpha > 2.5 exercises the exponential continuation.
                [0.24, 0.04, -0.01, 0.05, 0.91, 0., 0., 0., 0., 0.],
            ];
            let p = [[0.12, 0.03, -0.02, 0.1, 0.06, 0., 0., 0., 0., 0.]; 3];
            let q = [[-0.06, 0.14, -0.03, 0.02, -0.07, 0., 0., 0., 0., 0.]; 3];
            let zero = [[0.; 10]; 3];
            let calc = f.singlet_changes::<5>(&z, &p, &q)?;
            // The independently contracted K[Q,Q] used by both parts of
            // the gradient must agree with the Hessian's K[Q] times Q.
            let ResponseXc::Tau(tau) = &f else {
                unreachable!()
            };
            let u = invariants(&z);
            let mut kernel = [RestrictedMggaKernelOutput::default(); 3];
            tau.evaluate_restricted_kernel_batch(&u[0], &u[2], &u[5], &mut kernel)?;
            let kqq =
                tau.evaluate_restricted_potential_curvature(&u[0], &u[2], &u[5], &kernel, &|r| {
                    (
                        std::array::from_fn(|i| z[r][i + 1]),
                        std::array::from_fn(|i| q[r][i]),
                    )
                })?;
            let shift = |d: &[Descriptor; 3], s: f64| -> [Descriptor; 3] {
                std::array::from_fn(|r| std::array::from_fn(|i| z[r][i] + s * d[r][i]))
            };
            let mut err = 0.0_f64;
            let h = 2e-5;
            let lo = f.local(&shift(&q, -h), 1)?;
            let hi = f.local(&shift(&q, h), 1)?;
            let plo = f.local(&shift(&p, -h), 1)?;
            let phi = f.local(&shift(&p, h), 1)?;
            let klo = f.singlet_changes::<5>(&shift(&q, -h), &q, &zero)?;
            let khi = f.singlet_changes::<5>(&shift(&q, h), &q, &zero)?;
            for r in 0..3 {
                for i in 0..5 {
                    let k = (0..5).map(|j| calc[r][1][i][j] * q[r][j]).sum::<f64>();
                    assert!(
                        (k - kqq[r][i]).abs() < 2e-10 * (1. + k.abs()),
                        "{spec} inconsistent potential variation K[Q,Q] at {r}/{i}"
                    );
                    for j in 0..5 {
                        let kp = (phi[r].f[i][j] - plo[r].f[i][j]) / (2. * h);
                        let kq = (hi[r].f[i][j] - lo[r].f[i][j]) / (2. * h);
                        let lqq = (khi[r][0][i][j] - klo[r][0][i][j]) / (2. * h);
                        for (a, b) in [calc[r][0][i][j], calc[r][1][i][j]]
                            .into_iter()
                            .zip([kp + 0.5 * lqq, kq])
                        {
                            let e = (a - b).abs() / (1. + a.abs());
                            assert!(
                                e < 2e-7,
                                "{spec} r={r} ij={i},{j} analytical {a}, FD {b}, error {e}"
                            );
                            err = err.max(e);
                        }
                    }
                }
            }
            eprintln!("{spec} local max scaled error {err:.3e}");
        }
        Ok(())
    }
}
