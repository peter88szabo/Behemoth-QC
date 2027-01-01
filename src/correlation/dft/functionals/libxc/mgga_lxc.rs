//! High-order tau-meta-GGA kernels for charge and spin response.
//!
//! For singlets use the spin-summed variables (rho, sigma = |grad rho|², tau) in
//! atomic units. LibXC differentiates rho * epsilon_xc. These derivatives
//! are the semilocal part only, including the functional's own weights.
//! The Coulomb and (possibly screened) Fock channels enter separately.
//! See the bundled LibXC xc.h, xc_mgga_lxc and MGGA_OUT_PARAMS_NO_EXC.

mod local;
mod orbital;
mod scan;
mod spin;
mod taylor;
#[cfg(test)]
mod tests;
mod tpss;

use super::{
    ffi, libxc_semilocal_family, LibxcAssembledHybridMgga, LibxcAssembledMgga, LibxcMgga,
    LibxcSemilocalFamily,
};
use crate::integrals::range_separated::CoulombKernel;
use anyhow::{bail, ensure, Result};

/// The 15 independent fourth partials in lexicographic multiset order
/// rrrr, rrrs, rrrt, rrss, rrst, rrtt, rsss, rsst, rstt, rttt,
/// ssss, ssst, sstt, sttt, tttt. They contain no factorial weights.
type Fourth = [f64; 15];

/// SCAN energy-density derivatives in the three coordinates n, sigma
/// and u=tau-tau_W. Keep these coordinates internal to the restricted
/// contraction. Ordinary LibXC interfaces always mean the original tau.
pub(crate) struct OrbitalPartials {
    pub v: [f64; 3],
    pub f: [f64; 6],
    pub k: [f64; 10],
    pub l: [f64; 15],
}

impl LibxcAssembledMgga {
    /// For SCAN or SCAN0 take derivatives at fixed Pauli kinetic-energy
    /// density, before multiplying by the actual transition direction.
    /// This avoids losing every significant digit in the cancellation of
    /// raw fourth partials in an exponential tail. Low-order SCF and
    /// response kernels are still supplied by the original functional.
    pub(crate) fn orbital_partials(
        &self,
        rho: &[f64],
        sigma: &[f64],
        tau: &[f64],
    ) -> Option<Vec<OrbitalPartials>> {
        let Self::Pair(pair) = self else { return None };
        if !matches!(pair.exchange.number, 263 | 264) || pair.correlation.number != 267 {
            return None;
        }
        let x = 1. - pair.exact_exchange_fraction();
        Some(
            rho.iter()
                .zip(sigma)
                .zip(tau)
                .map(|((&r, &s), &t)| {
                    let j = scan::energy(r, s, t, false, true, x, 1.);
                    OrbitalPartials {
                        v: j.derivatives(1),
                        f: j.derivatives(2),
                        k: j.derivatives(3),
                        l: j.derivatives(4),
                    }
                })
                .collect(),
        )
    }

    /// Resolve a pure, global or fixed-range hybrid for the adiabatic
    /// response. This adapter also accepts hybrid exchange plus a separate
    /// correlation functional, in either order. Return the semilocal
    /// functional, the SCF HF fraction (short-range for a separated
    /// hybrid), and the actual exchange kernel. An already weighted
    /// screened ERI contraction must have a unit external coefficient.
    /// VV10 and Laplacian-dependent terms lack the required response.
    pub fn for_response(spec: &str) -> Result<(Self, f64, Option<CoulombKernel>)> {
        match libxc_semilocal_family(spec)? {
            LibxcSemilocalFamily::Mgga => Ok((Self::parse(spec)?, 0., None)),
            LibxcSemilocalFamily::HybridMgga => {
                let f = LibxcAssembledHybridMgga::parse_for_scf(spec)?;
                ensure!(
                    f.vv10_parameters()?.is_none(),
                    "nonlocal VV10 response is not available for {spec}"
                );
                let ax = f.exact_exchange_fraction();
                let range = f.range_separation();
                let local = match f {
                    LibxcAssembledHybridMgga::Single(x) => Self::Single(x.semilocal),
                    LibxcAssembledHybridMgga::Pair(x) => Self::Pair(x),
                };
                Ok((local, ax, range))
            }
            _ => bail!("expected a tau-meta-GGA or hybrid tau-meta-GGA, got {spec}"),
        }
    }

    /// Check every local component before a molecular Hessian starts.
    pub(crate) fn supports_restricted_lxc(&self) -> bool {
        match self {
            Self::Single(f) => f.has_lxc(),
            Self::Pair(pair) => pair.exchange.has_lxc() && pair.correlation.has_lxc(),
        }
    }

    /// Evaluate the fourth derivatives on the same restricted density
    /// and quadrature slice used for fxc and kxc. The components add
    /// linearly even for hybrid pairs.
    pub(crate) fn restricted_lxc(
        &self,
        rho: &[f64],
        sigma: &[f64],
        tau: &[f64],
    ) -> Result<Vec<Fourth>> {
        ensure!(
            rho.len() == sigma.len() && rho.len() == tau.len(),
            "inconsistent meta-GGA lxc batch lengths"
        );
        let mut out = vec![[0.; 15]; rho.len()];
        match self {
            Self::Single(f) => f.add_lxc(rho, sigma, tau, &mut out)?,
            Self::Pair(pair) => {
                pair.exchange.add_lxc(rho, sigma, tau, &mut out)?;
                pair.correlation.add_lxc(rho, sigma, tau, &mut out)?;
            }
        }
        Ok(out)
    }
}

impl LibxcMgga {
    /// On a single real doubly occupied orbital, sigma=8*n*tau exactly.
    /// The LibXC TPSS correlation expression (maple/tpss_c.mpl) uses
    /// z=min(sigma/(8*n*tau),1). At equality two equivalent AO reductions
    /// can select different derivatives of min, even for the same geometry.
    /// The correct restricted limit comes from nonnegative Pauli kinetic
    /// energy, i.e. z -> 1 from below. Select that side at machine precision
    /// in *every* order, including the potential used to generate the orbitals.
    ///
    /// The usual LibXC bound on sigma (bohr^-8) is moved inward by 32 machine
    /// epsilons to cover rounding in the spin scaling and the quotient.
    /// This does not introduce a finite-difference derivative. Ordinary
    /// interior points, unrelated functionals and spin-polarized calls are
    /// unchanged. Borrow the input unless a point actually hits the bound.
    pub(super) fn restricted_tpss_sigma<'a>(
        &self,
        density: &[f64],
        sigma: &'a [f64],
        tau: &[f64],
    ) -> std::borrow::Cow<'a, [f64]> {
        let mut out = std::borrow::Cow::Borrowed(sigma);
        if matches!(self.number, 231 | 241 | 396 | 457 | 458) {
            for (i, ((&n, &s), &t)) in density.iter().zip(sigma).zip(tau).enumerate() {
                let bound = 8. * n * t.max(1e-20) * (1. - 32. * f64::EPSILON);
                if n > 0. && s > bound && s.is_finite() && t.is_finite() {
                    out.to_mut()[i] = bound;
                }
            }
        }
        out
    }

    /// The bundled r²SCAN implementations stop at the second derivative.
    /// These IDs share eta=0.001 and the same two switching polynomials.
    /// In particular the r²SCAN01 and deorbitalized models do not qualify.
    pub(super) fn has_restricted_r2scan(&self) -> bool {
        matches!(self.number, 497 | 498 | 659..=661)
    }

    /// Taylor expansion of the unpolarized semilocal energy density at
    /// (n, |grad n|², tau) in atomic units, keeping the hybrid exchange
    /// fraction out of the Fock-independent part. Never infer polarized
    /// coefficients from these three variables.
    fn r2scan_series(&self, n: f64, s: f64, t: f64) -> taylor::Jet {
        let (x, c) = match self.number {
            497 => (1., 0.),
            498 => (0., 1.),
            659..=661 => (1. - self.unpolarized_handle.exact_exchange_fraction(), 1.),
            _ => unreachable!("checked restricted r²SCAN family"),
        };
        scan::energy(n, s, t, true, false, x, c)
    }

    /// Third derivatives for the singlet gradient and the Hessian.
    /// The series gives derivatives of n*epsilon, in unscaled LibXC
    /// order, with all factorials restored by Jet::derivatives.
    pub(super) fn r2scan_kxc(
        &self,
        rho: &[f64],
        sigma: &[f64],
        tau: &[f64],
        output: &mut [super::RestrictedMggaThirdDerivativeOutput],
    ) -> Result<()> {
        for (i, dst) in output.iter_mut().enumerate() {
            let [rrr, rrs, rrt, rss, rst, rtt, sss, sst, stt, ttt] =
                self.r2scan_series(rho[i], sigma[i], tau[i]).derivatives(3);
            *dst = super::RestrictedMggaThirdDerivativeOutput {
                rrr,
                rrs,
                rrt,
                rss,
                rst,
                rtt,
                sss,
                sst,
                stt,
                ttt,
            };
            ensure!(
                dst.is_finite(),
                "non-finite restricted r²SCAN third derivative at batch point {i}"
            );
        }
        Ok(())
    }

    /// C symbols remain present even for generated kernels whose
    /// analytical derivative order has been capped. Require all orders.
    fn has_lxc(&self) -> bool {
        let scf = ffi::XC_FLAGS_HAVE_EXC | ffi::XC_FLAGS_HAVE_VXC | ffi::XC_FLAGS_HAVE_FXC;
        let needed = if self.has_restricted_r2scan() {
            scf
        } else if matches!(self.number, 231 | 241 | 396 | 457 | 458) {
            scf | ffi::XC_FLAGS_HAVE_KXC
        } else {
            scf | ffi::XC_FLAGS_HAVE_KXC | ffi::XC_FLAGS_HAVE_LXC
        };
        self.unpolarized_handle.flags() & needed == needed
    }

    /// Add each required unpolarized partial exactly once. LibXC has a
    /// fourth invariant, the Laplacian, so its ABI requires all 35 output
    /// pointers even for a tau-only functional. Reject Laplacian functionals
    /// at construction and retain only the 15 active channels.
    fn add_lxc(&self, rho: &[f64], sigma: &[f64], tau: &[f64], out: &mut [Fourth]) -> Result<()> {
        ensure!(
            self.has_lxc(),
            "{} lacks fourth derivatives for an analytical singlet Hessian",
            self.name
        );
        let n = rho.len();
        if n == 0 {
            return Ok(());
        }
        if self.has_restricted_r2scan() {
            for (p, row) in out.iter_mut().enumerate() {
                ensure!(
                    !scan::at_join(rho[p], sigma[p], tau[p]),
                    "r²SCAN has no unique fourth derivative at alpha=2.5 (batch point {p})"
                );
                let d = self
                    .r2scan_series(rho[p], sigma[p], tau[p])
                    .derivatives::<15>(4);
                for i in 0..15 {
                    row[i] += d[i];
                }
                ensure!(
                    row.iter().all(|v| v.is_finite()),
                    "non-finite restricted r²SCAN fourth derivative at batch point {p}"
                );
            }
            return Ok(());
        }
        // The bundled generator caps TPSS correlation at KXC. Combined
        // hybrids mix in the unscaled correlation term, plus the same
        // TPSS exchange as a standalone functional with weight 1-a_x.
        if matches!(self.number, 231 | 241 | 396 | 457 | 458) {
            let sigma = self.restricted_tpss_sigma(rho, sigma, tau);
            let revised = matches!(self.number, 241 | 458);
            let name = if revised {
                "mgga_x_revtpss"
            } else {
                "mgga_x_tpss"
            };
            let mut dx = vec![[0.; 15]; n];
            let ax = if matches!(self.number, 396 | 457 | 458) {
                LibxcMgga::new(name)?.add_lxc(rho, &sigma, tau, &mut dx)?;
                self.unpolarized_handle.exact_exchange_fraction()
            } else {
                0.
            };
            for (p, row) in out.iter_mut().enumerate() {
                let dc = tpss::energy(revised, rho[p], sigma[p], tau[p]).derivatives::<15>(4);
                for i in 0..15 {
                    row[i] += dc[i] + (1. - ax) * dx[p][i];
                }
                ensure!(
                    row.iter().all(|v| v.is_finite()),
                    "non-finite TPSS fourth derivative at batch point {p}"
                );
            }
            return Ok(());
        }
        let lapl = vec![0.; n];
        let mut storage = vec![0.; 35 * n];
        let mut fields = storage.chunks_exact_mut(n);
        let arrays: [*mut f64; 35] = std::array::from_fn(|_| fields.next().unwrap().as_mut_ptr());
        // SAFETY: the live unpolarized handle and all four inputs span
        // this call. The wrapper verifies the lengths. Each separate C
        // output has exactly n initialized, non-overlapping f64 elements.
        unsafe {
            ffi::xc_mgga_lxc(
                self.unpolarized_handle.pointer,
                n,
                rho.as_ptr(),
                sigma.as_ptr(),
                lapl.as_ptr(),
                tau.as_ptr(),
                arrays[0],  // v4rho4
                arrays[1],  // v4rho3sigma
                arrays[2],  // v4rho3lapl
                arrays[3],  // v4rho3tau
                arrays[4],  // v4rho2sigma2
                arrays[5],  // v4rho2sigmalapl
                arrays[6],  // v4rho2sigmatau
                arrays[7],  // v4rho2lapl2
                arrays[8],  // v4rho2lapltau
                arrays[9],  // v4rho2tau2
                arrays[10], // v4rhosigma3
                arrays[11], // v4rhosigma2lapl
                arrays[12], // v4rhosigma2tau
                arrays[13], // v4rhosigmalapl2
                arrays[14], // v4rhosigmalapltau
                arrays[15], // v4rhosigmatau2
                arrays[16], // v4rholapl3
                arrays[17], // v4rholapl2tau
                arrays[18], // v4rholapltau2
                arrays[19], // v4rhotau3
                arrays[20], // v4sigma4
                arrays[21], // v4sigma3lapl
                arrays[22], // v4sigma3tau
                arrays[23], // v4sigma2lapl2
                arrays[24], // v4sigma2lapltau
                arrays[25], // v4sigma2tau2
                arrays[26], // v4sigmalapl3
                arrays[27], // v4sigmalapl2tau
                arrays[28], // v4sigmalapltau2
                arrays[29], // v4sigmatau3
                arrays[30], // v4lapl4
                arrays[31], // v4lapl3tau
                arrays[32], // v4lapl2tau2
                arrays[33], // v4lapltau3
                arrays[34], // v4tau4
            );
        }
        const ACTIVE: [usize; 15] = [0, 1, 3, 4, 6, 9, 10, 12, 15, 19, 20, 22, 25, 29, 34];
        for (p, row) in out.iter_mut().enumerate() {
            for (v, k) in row.iter_mut().zip(ACTIVE) {
                *v += storage[k * n + p];
            }
            ensure!(
                row.iter().all(|v| v.is_finite()),
                "non-finite unpolarized meta-GGA lxc for {} at point {p}",
                self.name
            );
        }
        Ok(())
    }
}
