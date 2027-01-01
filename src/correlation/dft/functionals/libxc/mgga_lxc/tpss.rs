//! Fourth derivatives for the local correlation part of TPSS and revTPSS.
//!
//! Tao et al., Phys. Rev. Lett. 91, 146401 (2003) and Perdew et al.,
//! Phys. Rev. Lett. 103, 026403 (2009). The expression below specializes
//! their correlation to n_up=n_down=n/2 with equal spin gradients. Cross-
//! checked against the bundled LibXC mgga_c_tpss and mgga_c_revtpss
//! unpolarized energy, potential, kernel and third derivatives.

use super::{
    local::{self, BETA, GAMMA},
    taylor::Jet,
};

/// PBE-like correlation of the full density or the single-spin half
/// density. At the polarized endpoint match LibXC's floor in phi, which
/// matters even after taking a power of the machine epsilon.
fn pbe(n: Jet, sigma: Jet, polarized: bool, revised: bool) -> Jet {
    let rs = local::radius(n);
    let phi = if polarized {
        (2_f64.powf(2. / 3.) + f64::EPSILON.powf(2. / 3.)) * 0.5
    } else {
        1.
    };
    let t2 = local::reduced(n, sigma, phi);
    let eps = local::pw(rs, polarized).0;
    let beta = if revised {
        local::beta(rs)
    } else {
        Jet::scalar(BETA)
    };
    let b = GAMMA * phi.powi(3);
    let a = beta / (GAMMA * ((-1. / b) * eps).exp_m1());
    let f = t2 * (1. + a * t2);
    eps + b * ((1. / GAMMA) * beta * f / (1. + a * f)).ln_1p()
}

/// Evaluate n*epsilon_c and its complete unpolarized Taylor series.
/// The single-spin gradient invariant is sigma/4. The C(zeta,xi) factor
/// at zero spin polarization and spin gradient reduces to C(0,0).
/// Use the same low-density and min/max branches as the SCF functional.
/// Inputs are in atomic units with tau = sum |grad phi|²/2.
pub(super) fn energy(revised: bool, rho: f64, sigma: f64, tau: f64) -> Jet {
    let (threshold, c): (f64, f64) = if revised {
        (1e-13, 0.59)
    } else {
        (1e-15, 0.53)
    };
    if rho < threshold {
        return Jet::scalar(0.);
    }
    let [n, s, t] = Jet::variables(
        rho,
        // The bundled LibXC enables XC_ENFORCE_FERMI_HOLE_CURVATURE.
        // Match work_mgga_inc.c before differentiating the clamped point.
        sigma
            .max(threshold.powf(4. / 3.).powi(2))
            .min(8. * rho * tau.max(1e-20)),
        tau.max(1e-20),
    );
    let unpol = pbe(n, s, false, revised);
    let parallel = if rho * 0.5 <= threshold {
        unpol
    } else {
        let single = pbe(0.5 * n, 0.25 * s, true, revised);
        if single.value() > unpol.value() {
            single
        } else {
            unpol
        }
    };
    // sigma has already been bounded by 8*n*t. Preserve derivatives
    // from the physical side even if the final division rounds above 1.
    let z = 0.125 * s / (n * t);
    let ec = unpol + z * z * (c * unpol - (1. + c) * parallel);
    n * ec * (1. + 2.8 * ec * z * z * z)
}
