//! Contract the order-four Cartesian GGA derivative on a closed-shell
//! transition density. See the analytical TDDFT note, sections 4.2–4.3,
//! and Liu & Liang, JCP 135, 184111 (2011), doi:10.1063/1.3659312.
//!
//! The invariant map is u(z)=(rho, |grad rho|²). Its first two variations
//! J and B are nonzero. Composing with LibXC produces one lxc term, six
//! kxc terms and three fxc terms. All of them are needed even when sigma
//! is small. Only two 4 by 4 curvatures per point are retained.

use super::{directional, invariants, Change, Descriptor, WeightedGga};
use crate::correlation::dft::functionals::{
    GgaThirdDerivativeFunctional, LibxcGga, LibxcHybridGga, RestrictedGgaThirdDerivativeOutput,
    SpinGgaThirdDerivativeOutput,
};
use anyhow::{ensure, Result};

/// Symmetric derivative of f(rho,sigma) contracted into N two-component
/// directions. Entry k contains the partial with k sigma indices. This
/// short polynomial multiplication accounts for all distinct permutations.
#[inline]
fn poly<const N: usize>(deriv: &[f64], args: [[f64; 2]; N]) -> f64 {
    debug_assert_eq!(deriv.len(), N + 1);
    let mut coeff = [0.; 5];
    coeff[0] = 1.;
    for (n, [a, b]) in args.into_iter().enumerate() {
        for i in (0..=n).rev() {
            coeff[i + 1] += b * coeff[i];
            coeff[i] *= a;
        }
    }
    deriv.iter().zip(coeff).map(|(f, c)| f * c).sum()
}

/// Element-wise second directional change of the GGA kernel f_zz.
/// Both external fixed directions are t=(rho_Q,grad rho_Q). The factor
/// 1/2 of the spin-adapted Lagrangian is applied by the caller.
fn contract(z: &Descriptor, t: &Descriptor, ss: f64, kxc: [f64; 4], lxc: [f64; 5]) -> Change {
    let sigma = |p: &Descriptor| 2. * (1..4).map(|i| p[i] * t[i]).sum::<f64>();
    let jt = [t[0], sigma(z)];
    let btt = sigma(t);
    let mut h = [[0.; 8]; 8];
    let col = |i: usize| if i == 0 { [1., 0.] } else { [0., 2. * z[i]] };
    let mixed = |i: usize| if i == 0 { 0. } else { 2. * t[i] };
    for i in 0..4 {
        for j in 0..=i {
            let bij = if i == j && i > 0 { 2. } else { 0. };
            let (a, b) = (col(i), col(j));
            let (u, v) = (mixed(i), mixed(j));
            let value = poly(&lxc, [a, b, jt, jt])
                + bij * poly(&kxc[1..], [jt, jt])
                + btt * poly(&kxc[1..], [a, b])
                + 2. * u * poly(&kxc[1..], [b, jt])
                + 2. * v * poly(&kxc[1..], [a, jt])
                + ss * (bij * btt + 2. * u * v);
            h[i][j] = value;
            h[j][i] = value;
        }
    }
    h
}

use super::super::SingletChange;

impl WeightedGga {
    /// Resolve exactly the LibXC components used by the singlet gradient.
    /// A complete hybrid already includes its semilocal component scales.
    /// The nonlocal ERIs are treated separately with the SCF kernel.
    pub(crate) fn for_excitation(spec: &str) -> Result<Self> {
        let parts = if spec.to_ascii_lowercase().starts_with("hyb_gga_") {
            let h = LibxcHybridGga::new_for_scf(spec)?;
            ensure!(
                h.vv10_parameters()?.is_none(),
                "nonlocal VV10 response is unavailable for TDDFT Hessians"
            );
            vec![(h.gga_part().clone(), 1.)]
        } else {
            spec.split('+')
                .map(|x| Ok((LibxcGga::new(x.trim())?, 1.)))
                .collect::<Result<Vec<_>>>()?
        };
        ensure!(
            (1..=2).contains(&parts.len()),
            "expected one GGA or exchange plus correlation"
        );
        for (f, _) in &parts {
            ensure!(
                f.vv10_parameters()?.is_none(),
                "nonlocal VV10 response is unavailable for TDDFT Hessians"
            );
        }
        Ok(Self { parts })
    }

    /// Check the initialized handles before choosing the analytical path.
    pub(crate) fn has_fourth(&self) -> bool {
        self.parts
            .iter()
            .all(|(f, w)| *w == 0. || f.supports_restricted_lxc())
    }

    /// Triplet transition curvature needs the spin derivatives even for
    /// a closed-shell determinant. A charge-only tensor cannot supply them.
    pub(crate) fn has_spin_fourth(&self) -> bool {
        self.parts
            .iter()
            .all(|(f, w)| *w == 0. || f.supports_spin_lxc())
    }

    /// Evaluate each component functional once per derivative order and
    /// batch. Contract the same fxc and kxc into the two density directions
    /// P and Q, and the same kxc into the lxc chain rule. P is the relaxed
    /// difference density, Q the spin-summed symmetric transition density.
    /// Both can have either sign. Only D enters the LibXC density arguments.
    pub(crate) fn singlet_changes<const N: usize>(
        &self,
        z: &[Descriptor],
        delta: &[Descriptor],
        t: &[Descriptor],
    ) -> Result<Vec<SingletChange<N>>> {
        ensure!(N == 4, "GGA response requires four Cartesian descriptors");
        ensure!(
            z.len() == t.len() && z.len() == delta.len(),
            "inconsistent singlet GGA density grid lengths"
        );
        let u = invariants(z, 1);
        let mut third = vec![[0.; 4]; z.len()];
        let mut fourth = vec![[0.; 5]; z.len()];
        for (f, w) in &self.parts {
            if *w == 0. {
                continue;
            }
            let mut k = vec![RestrictedGgaThirdDerivativeOutput::default(); z.len()];
            f.evaluate_restricted_third_derivative_batch(&u[0], &u[2], &mut k)?;
            for (p, (a, b)) in k
                .into_iter()
                .zip(f.restricted_lxc(&u[0], &u[2])?)
                .enumerate()
            {
                for (d, v) in third[p].iter_mut().zip([a.rrr, a.rrs, a.rss, a.sss]) {
                    *d += w * v;
                }
                for (d, v) in fourth[p].iter_mut().zip(b) {
                    *d += w * v;
                }
            }
        }
        self.raw(&u, 1)?
            .iter()
            .enumerate()
            .map(|(p, r)| {
                let h = contract(&z[p], &t[p], r.f[2][2], third[p], fourth[p]);
                let mut g = SpinGgaThirdDerivativeOutput::default();
                g.rho3[0] = third[p][0];
                g.rho2_sigma[0] = third[p][1];
                g.rho_sigma2[0] = third[p][2];
                g.sigma3[0] = third[p][3];
                let kp = directional(r, &g, &z[p], &delta[p], 1);
                let kq = directional(r, &g, &z[p], &t[p], 1);
                let pair: SingletChange<N> = [
                    std::array::from_fn(|i| std::array::from_fn(|j| kp[i][j] + 0.5 * h[i][j])),
                    std::array::from_fn(|i| std::array::from_fn(|j| kq[i][j])),
                ];
                ensure!(
                    pair.iter().flatten().flatten().all(|v| v.is_finite()),
                    "non-finite singlet GGA curvature at point {p}"
                );
                Ok(pair)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Validate every Cartesian coordinate pair against the derivative of
    /// the pre-existing double-hybrid kernel change. The second point
    /// tests the sigma curvature in the near-uniform limit.
    #[test]
    fn singlet_quartic_matches_cartesian_cubic_change() -> Result<()> {
        for spec in [
            "gga_x_pbe+gga_c_pbe",
            "hyb_gga_xc_pbeh",
            "hyb_gga_xc_b3lyp",
            "hyb_gga_xc_cam_b3lyp",
        ] {
            let f = WeightedGga::for_excitation(spec)?;
            assert!(f.has_fourth(), "{spec}");
            let t = [0.1, 0.07, -0.05, 0.12, 0., 0., 0., 0., 0., 0.];
            for g in [0.07, 0.0007] {
                let z = [0.36, -g, 0.5 * g, g, 0., 0., 0., 0., 0., 0.];
                let shift = |s: f64| std::array::from_fn(|i| z[i] + s * t[i]);
                let h = 1e-4;
                let k = f.cubic(&[shift(-h), shift(h)], &[t, t], 1)?;
                let delta = [-0.04, 0.12, 0.02, -0.01, 0., 0., 0., 0., 0., 0.];
                let [sum, kq] = f.singlet_changes::<4>(&[z], &[delta], &[t])?[0];
                let kd = f.cubic(&[z], &[delta], 1)?[0];
                let check = f.cubic(&[z], &[t], 1)?[0];
                for i in 0..4 {
                    for j in 0..4 {
                        assert!((kq[i][j] - check[i][j]).abs() < 1e-12);
                        let q = 2. * (sum[i][j] - kd[i][j]);
                        let fd = (k[1][i][j] - k[0][i][j]) / (2. * h);
                        assert!(
                            (fd - q).abs() < 4e-7 * (1. + fd.abs()),
                            "{spec} ({i},{j}) derivative {fd} vs {}",
                            q
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
