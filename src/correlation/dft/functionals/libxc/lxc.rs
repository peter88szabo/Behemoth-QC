//! Fourth derivatives for closed-shell adiabatic response.
//!
//! The molecular Hessian of a TDA or TDDFT excitation contains the
//! second variation of the XC kernel. See Liu & Liang, JCP 135, 184111
//! (2011), doi:10.1063/1.3659312, and the Behemoth derivation, section 4.

use super::{ffi, LibxcGga, LibxcHybridGga};
use anyhow::{ensure, Result};

impl LibxcHybridGga {
    /// Borrow the semilocal GGA inside a complete hybrid. This handle has
    /// the original component weights and any range overrides. Nonlocal
    /// exchange is differentiated independently by the ERI engine.
    pub(crate) fn gga_part(&self) -> &LibxcGga {
        &self.semilocal
    }
}

impl LibxcGga {
    /// Require every order consumed on the unpolarized response grid.
    /// The presence of xc_gga_lxc in the binary is insufficient. Individual
    /// generated functionals can have a lower ceiling than MAXORDER.
    pub(crate) fn supports_restricted_lxc(&self) -> bool {
        let needed = ffi::XC_FLAGS_HAVE_EXC
            | ffi::XC_FLAGS_HAVE_VXC
            | ffi::XC_FLAGS_HAVE_FXC
            | ffi::XC_FLAGS_HAVE_KXC
            | ffi::XC_FLAGS_HAVE_LXC;
        self.unpolarized_handle.flags() & needed == needed
    }

    /// Return the five independent fourth derivatives of e = rho * eps_xc
    /// per point, in increasing number of sigma derivatives. Inputs are
    /// total density (bohr^-3) and squared density gradient (bohr^-8).
    /// LibXC differentiates e directly. Never multiply LXC by rho again.
    pub(crate) fn restricted_lxc(&self, rho: &[f64], sigma: &[f64]) -> Result<Vec<[f64; 5]>> {
        ensure!(
            rho.len() == sigma.len(),
            "GGA lxc density and sigma lengths differ"
        );
        ensure!(
            self.supports_restricted_lxc(),
            "LibXC functional {} lacks a derivative required through restricted GGA lxc",
            self.name
        );
        let n = rho.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let [mut a, mut b, mut c, mut d, mut e]: [Vec<f64>; 5] =
            std::array::from_fn(|_| vec![0.; n]);
        // SAFETY: the unpolarized handle accepts one density and one
        // invariant per point and writes n doubles to each distinct array.
        // No polarized LibXC output may be passed to these buffers.
        unsafe {
            ffi::xc_gga_lxc(
                self.unpolarized_handle.pointer,
                n,
                rho.as_ptr(),
                sigma.as_ptr(),
                a.as_mut_ptr(),
                b.as_mut_ptr(),
                c.as_mut_ptr(),
                d.as_mut_ptr(),
                e.as_mut_ptr(),
            );
        }
        (0..n)
            .map(|p| {
                let row = [a[p], b[p], c[p], d[p], e[p]];
                ensure!(
                    row.iter().all(|v| v.is_finite()),
                    "non-finite GGA lxc for {} at point {p}",
                    self.name
                );
                Ok(row)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::functionals::{
        GgaThirdDerivativeFunctional, RestrictedGgaThirdDerivativeOutput,
    };

    /// Reference the existing third-order calls at two finite densities.
    /// Both possible routes to every mixed partial must agree with the
    /// same native fourth derivative, including weighted hybrid mixtures.
    #[test]
    fn restricted_lxc_matches_differentiated_kxc() -> Result<()> {
        for name in [
            "gga_x_pbe",
            "gga_c_pbe",
            "hyb_gga_xc_pbeh",
            "hyb_gga_xc_b3lyp",
            "hyb_gga_xc_cam_b3lyp",
        ] {
            let g = if name.starts_with("hyb") {
                LibxcHybridGga::new_for_scf(name)?.gga_part().clone()
            } else {
                LibxcGga::new(name)?
            };
            assert!(g.supports_restricted_lxc(), "{name}");
            assert!(g.restricted_lxc(&[0.2], &[]).is_err());
            assert!(g.restricted_lxc(&[], &[])?.is_empty());
            let rho = [0.35, 0.12];
            let sigma = [0.07, 0.027];
            let rows = g.restricted_lxc(&rho, &sigma)?;
            for i in 0..2 {
                let k = |r, s| -> Result<[f64; 4]> {
                    let mut a = [RestrictedGgaThirdDerivativeOutput::default()];
                    g.evaluate_restricted_third_derivative_batch(&[r], &[s], &mut a)?;
                    Ok([a[0].rrr, a[0].rrs, a[0].rss, a[0].sss])
                };
                for j in 0..2 {
                    let h = 2.0e-6_f64;
                    let (dr, ds) = if j == 0 { (h, 0.) } else { (0., h) };
                    let a = k(rho[i] + dr, sigma[i] + ds)?;
                    let b = k(rho[i] - dr, sigma[i] - ds)?;
                    for v in 0..4 {
                        let fd = (a[v] - b[v]) / (2. * h);
                        let exact = rows[i][v + j];
                        assert!(
                            (fd - exact).abs() < 2.0e-6 * (1. + exact.abs()),
                            "{name} point {i} sigma order {}: {fd} vs {exact}",
                            v + j
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
