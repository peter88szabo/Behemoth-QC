//! Restricted SCAN-family higher derivatives at fixed density invariants.
//!
//! Sun, Ruzsinszky and Perdew, Phys. Rev. Lett. 115, 036402 (2015).
//! Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020) and erratum.
//! The unpolarized forms follow the definitions in the bundled LibXC
//! mgga_{x,c}_{scan,r2scan}, including the spin and density thresholds.
//!
//! SCAN depends on the small Pauli kinetic-energy density u=tau-tau_W.
//! Its raw fourth partials can be enormous in the tail even when the
//! directional derivative is regular. Keep u independent until the actual
//! transition directions are available. The parameter eta distinguishes
//! the r²SCAN alpha denominator. It is never introduced into SCAN.

use super::{
    local::{self, GAMMA},
    taylor::Jet,
};
use std::f64::consts::PI;

/// r²SCAN switch coefficients ordered from constant to seventh power.
/// These are functional parameters, never fitted to numerical Hessians.
const X: [f64; 8] = [
    1.,
    -0.667,
    -0.4445555,
    -0.663086601049,
    1.451297044490,
    -0.887998041597,
    0.234528941479,
    -0.023185843322,
];
pub(super) const C: [f64; 8] = [
    1.,
    -0.64,
    -0.4352,
    -1.535685604549,
    3.061560252175,
    -1.915710236206,
    0.516884468372,
    -0.051848879792,
];

/// Evaluate the iso-orbital interpolation on its actual branch. The
/// SCAN cutoffs reproduce LibXC's machine-precision plateau at one.
fn switch(a: Jet, exchange: bool, regular: bool) -> Jet {
    let (b, c, d, f) = if exchange {
        (0.667, 0.8, 1.24, X)
    } else {
        (0.64, 1.5, 0.7, C)
    };
    let alpha = a.value();
    // Orbital densities have tau >= tau_W. At the physical boundary
    // take the polynomial limit from the allowed side, including roundoff
    // in the subtraction after enforcing the von Weizsaecker bound.
    if regular && alpha >= -64. * f64::EPSILON && alpha <= 2.5 {
        return f.iter().rev().fold(Jet::scalar(0.), |p, k| p * a + *k);
    }
    if alpha <= 1. {
        let log = -f64::EPSILON.ln();
        if alpha > log / (log + b) {
            Jet::scalar(0.)
        } else {
            (-b * a / (1. - a)).exp()
        }
    } else {
        let log = -(f64::EPSILON / d).ln();
        if alpha < (log + c) / log {
            Jet::scalar(0.)
        } else {
            -d * (c / (1. - a)).exp()
        }
    }
}

/// Dimensionless exchange enhancement with p=s². Algebraically identical
/// to the SCAN and r²SCAN expansions in the zero-current spin singlet.
fn exchange(p: Jet, a: Jet, regular: bool) -> Jet {
    let k = 0.065;
    let mu = 10. / 81.;
    let h0 = 1.174;
    let y = if regular {
        let c2 = (h0 - 1.)
            * X.iter()
                .enumerate()
                .map(|(i, f)| (i + 1) as f64 * f)
                .sum::<f64>();
        let cn = 20. / 27. + 0.001 * 5. / 3.;
        (mu + cn * c2 * (-0.361_f64.powi(-4) * p * p).exp()) * p
    } else {
        let b2 = (5913.0_f64 / 405000.).sqrt();
        let b1 = 511. / (27000. * b2);
        let b4 = mu * mu / k - 1606. / 18225. - b1 * b1;
        let h = 1. - a;
        let b = b1 * p + b2 * h * (-0.5 * h * h).exp();
        mu * p + b4 * p * p * ((-b4 / mu) * p).exp() + b * b
    };
    let h = 1. + k * y / (k + y);
    let g = -(-4.9479 * p.pow(-0.25)).exp_m1();
    (h + switch(a, true, regular) * (h0 - h)) * g
}

/// Correlation per electron in Eh. The r²SCAN correction restores the
/// second-order gradient expansion, including the radial derivative
/// of the difference of the two uniform reference energies.
fn correlation(n: Jet, s: Jet, p: Jet, a: Jet, regular: bool) -> Jet {
    let rs = local::radius(n);
    let root = rs.pow(0.5);
    let b = 0.0285764;
    let d = 1. + 0.0889 * root + 0.125541 * rs;
    let e0 = -b / d;
    let g0 = -(-0.25 * ((4. * 0.12802585262625815) * p).ln_1p()).exp_m1();
    let ec0 = e0 + b * (((-1. / b) * e0).exp_m1() * g0).ln_1p();
    let (e1, de1) = local::pw(rs, false);
    let w = ((-1. / GAMMA) * e1).exp_m1();
    let t2 = local::reduced(n, s, 1.);
    let mut y = local::beta(rs) * t2 / (GAMMA * w);
    if regular {
        let de0 = b * (0.04445 / root + 0.125541) / (d * d);
        let fc = C.iter().enumerate().map(|(i, f)| i as f64 * f).sum::<f64>();
        let dy = (fc / (27. * GAMMA))
            * (20. * rs * (de0 - de1) - 0.045 * (e0 - e1))
            * p
            * (-0.361_f64.powi(-4) * p * p).exp()
            / w;
        y = y - dy;
    }
    let g1 = -(-0.25 * (4. * y).ln_1p()).exp_m1();
    let ec1 = e1 + GAMMA * (w * g1).ln_1p();
    ec1 + switch(a, false, regular) * (ec0 - ec1)
}

/// Evaluate n epsilon_xc with the derivative variables (n,sigma,u) or
/// (n,sigma,tau) as selected by the caller. In either case the argument
/// values are (n,sigma,tau). Apply independent exchange and correlation
/// density thresholds exactly as in a LibXC mixture. No tail truncation
/// beyond the original functional's own thresholds is performed here.
pub(super) fn energy(
    rho: f64,
    sigma: f64,
    tau: f64,
    regular: bool,
    orbital: bool,
    ax: f64,
    ac: f64,
) -> Jet {
    let xlim: f64 = if regular { 1e-11 } else { 1e-15 };
    let exchange_active = ax != 0. && rho * 0.5 > xlim;
    let correlation_active = ac != 0. && rho >= 1e-15;
    if !exchange_active && !correlation_active {
        return Jet::scalar(0.);
    }
    let tau = tau.max(1e-20);
    let s0 = sigma.max(1e-40).min(8. * rho * tau);
    let var = if orbital { tau - 0.125 * s0 / rho } else { tau };
    let [n, s, t] = Jet::variables(rho, s0, var);
    let k = (3. * PI * PI * n).pow(1. / 3.);
    let k2 = k * k;
    let tu = 0.3 * k2 * n;
    let args = |s: Jet| {
        let p = 0.25 * s / (k2 * n * n);
        let w = 0.125 * s / n;
        let u = if orbital { t } else { t - w };
        let alpha = if regular {
            u / (tu + 0.001 * w)
        } else {
            u / tu
        };
        (p, alpha)
    };
    let (p, a) = args(s);
    let mut eps = Jet::scalar(0.);
    if exchange_active {
        let xfloor = xlim.powf(4. / 3.).powi(2);
        let (p, a) = if s0 < xfloor {
            args(s + (xfloor.min(8. * rho * tau) - s0))
        } else {
            (p, a)
        };
        eps = eps + ((-0.75 / PI) * ax) * k * exchange(p, a, regular);
    }
    if correlation_active {
        eps = eps + ac * correlation(n, s, p, a, regular);
    }
    n * eps
}

/// At the polynomial/exponential join, r²SCAN matches through the
/// third derivative only. Test the dimensionless switch argument
/// without division, allowing rounding in the orbital subtraction.
pub(super) fn at_join(rho: f64, sigma: f64, tau: f64) -> bool {
    if rho < 1e-15 {
        return false;
    }
    let t = tau.max(1e-20);
    let w = 0.125 * sigma.max(1e-40).min(8. * rho * t) / rho;
    let u = 0.3 * (3. * PI * PI * rho).powf(2. / 3.) * rho;
    ((t - w) - 2.5 * (u + 0.001 * w)).abs() <= 64. * f64::EPSILON * (t + w + u)
}
