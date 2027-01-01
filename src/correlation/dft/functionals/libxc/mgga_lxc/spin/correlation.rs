//! Spin correlation formulas for analytic differentiation through
//! fourth order. See Tao et al., Phys. Rev. Lett. 91, 146401 (2003),
//! Perdew et al., Phys. Rev. Lett. 103, 026403 (2009), Furness et al.,
//! J. Phys. Chem. Lett. 11, 8208 (2020) and erratum. Match the parameters
//! in the bundled LibXC tpss_c, mgga_c_r2scan and lda_c_pw definitions.
//! All arguments are spin invariants in Hartree atomic units.
use super::super::{
    local::{BETA, GAMMA},
    scan,
    taylor::Series as S,
};
use anyhow::{ensure, Result};
use std::f64::consts::PI;

/// Apply the LibXC density, kinetic and Fermi-hole bounds at the
/// evaluation point, before seeding the independent invariant variables.
fn point(mut y: [f64; 7], floor: f64) -> [f64; 7] {
    for i in 0..2 {
        y[i] = y[i].max(floor);
        y[5 + i] = y[5 + i].max(1e-20);
        y[2 + i * 2] = y[2 + i * 2]
            .max(floor.powf(4. / 3.).powi(2))
            .min(8. * y[i] * y[5 + i]);
    }
    let ave = 0.5 * (y[2] + y[4]);
    y[3] = y[3].max(-ave).min(ave);
    y
}

/// Constant plus one unit perturbation, never a displaced evaluation.
fn var<const N: usize>(x: f64, i: usize) -> S<N> {
    let mut t = S::scalar(x);
    t.0[i + 1] = 1.;
    t
}

/// PW92 auxiliary function and its radial derivative at fixed spin
/// polarization. The third parametrization describes the spin stiffness.
fn pw<const N: usize>(r: S<N>, i: usize) -> (S<N>, S<N>) {
    let (a, b, c, d, e, l) = match i {
        0 => (0.0310907, 7.5957, 3.5876, 1.6382, 0.49294, 0.2137),
        1 => (0.01554535, 14.1189, 6.1977, 3.3662, 0.62517, 0.20548),
        _ => (0.0168869, 10.357, 3.6231, 0.88026, 0.49671, 0.11125),
    };
    let s = r.pow(0.5);
    let u = 2. * a * (b * s + c * r + d * r * s + e * r * r);
    let du = 2. * a * (0.5 * b / s + c + 1.5 * d * s + 2. * e * r);
    let g = (1. / u).ln_1p();
    let v = -2. * a * (1. + l * r) * g;
    let dr = -2. * a * (l * g - (1. + l * r) * du / (u * (u + 1.)));
    (v, dr)
}

/// Density radius, scaled spin fractions 1+/-zeta and the PW92 spin
/// interpolation f(zeta), phi and correlation (value and radial slope).
/// Compute the fractions as 2 n_s/n to preserve the minority-spin tail.
struct Local<const N: usize> {
    r: S<N>,
    z: S<N>,
    a: S<N>,
    b: S<N>,
    f: S<N>,
    phi: S<N>,
    e: S<N>,
    de: S<N>,
}
fn local<const N: usize>(a: S<N>, b: S<N>) -> Local<N> {
    let n = a + b;
    let z = (a - b) / n;
    let r = (3. / (4. * PI) / n).pow(1. / 3.);
    let frac = |v: S<N>| {
        let x = 2. * v / n;
        if x.value() <= f64::EPSILON {
            S::scalar(f64::EPSILON)
        } else {
            x
        }
    };
    let a = frac(a);
    let b = frac(b);
    let f = (a.pow(4. / 3.) + b.pow(4. / 3.) - 2.) * (1. / (2_f64.powf(4. / 3.) - 2.));
    let phi = 0.5 * (a.pow(2. / 3.) + b.pow(2. / 3.));
    let (e0, d0) = pw(r, 0);
    let (e1, d1) = pw(r, 1);
    let (ec, dc) = pw(r, 2);
    let z2 = z * z;
    let p = f * z2 * z2;
    let t = (1. / 1.7099209341613656) * (p - f);
    Local {
        r,
        z,
        a,
        b,
        f,
        phi,
        e: e0 + p * (e1 - e0) + t * ec,
        de: d0 + p * (d1 - d0) + t * dc,
    }
}

/// PBE and the Hu-Langreth variant for TPSS/revTPSS. Supply the
/// polarized endpoint explicitly for the single-spin term.
fn pbe<const N: usize>(n: S<N>, sigma: S<N>, revised: bool, gas: Option<&Local<N>>) -> S<N> {
    let (r, phi, e) = if let Some(l) = gas {
        (l.r, l.phi, l.e)
    } else {
        let r = (3. / (4. * PI) / n).pow(1. / 3.);
        let phi = S::scalar(0.5 * (2_f64.powf(2. / 3.) + f64::EPSILON.powf(2. / 3.)));
        (r, phi, pw(r, 1).0)
    };
    let beta = if revised {
        BETA * (1. + 0.1 * r) / (1. + 0.1778 * r)
    } else {
        S::scalar(BETA)
    };
    let b = GAMMA * phi * phi * phi;
    let t2 = (PI / 16.) * sigma / (phi * phi * n * n * (3. * PI * PI * n).pow(1. / 3.));
    let a = beta / (GAMMA * (-e / b).exp_m1());
    let f = t2 * (1. + a * t2);
    e + b * ((1. / GAMMA) * beta * f / (1. + a * f)).ln_1p()
}

/// TPSS equations 24-25 and 33-34. The spin-gradient invariant xi²
/// is written with the full gradient and the two spin gradients. It
/// vanishes for equal spin densities but contributes spin derivatives.
pub(super) fn tpss(y: [f64; 7], revised: bool) -> S<210> {
    let (floor, c) = if revised {
        (1e-13, [0.59, 0.9269, 0.6225, 2.1540])
    } else {
        (1e-15, [0.53, 0.87, 0.50, 2.26])
    };
    if y[0] + y[1] < floor {
        return S::scalar(0.);
    }
    let y = point(y, floor);
    let a = var(y[0], 0);
    let b = var(y[1], 1);
    let (u, v, w) = (var(y[2], 2), var(y[3], 3), var(y[4], 4));
    let t = var(y[5] + y[6], 5);
    let n = a + b;
    let g = u + 2. * v + w;
    let l = local(a, b);
    let z2 = l.z * l.z;
    let k = (3. * PI * PI * n).pow(1. / 3.);
    let c0 = if 1. - l.z.value().abs() <= 1e-12 {
        S::scalar(c.iter().sum())
    } else {
        let xi = (1. - z2) * (n * (u / a + w / b) - g) / (4. * k * k * n * n);
        let den = 1. + 0.5 * xi * (l.a.pow(-4. / 3.) + l.b.pow(-4. / 3.));
        let den2 = den * den;
        (c[0] + z2 * (c[1] + z2 * (c[2] + z2 * c[3]))) / (den2 * den2)
    };
    let e = pbe(n, g, revised, Some(&l));
    let par = |s: S<210>, grad: S<210>| {
        let single = if s.value() > floor {
            pbe(s, grad, revised, None)
        } else {
            e
        };
        s * (if single.value() > e.value() {
            single
        } else {
            e
        })
    };
    let ep = (par(a, u) + par(b, w)) / n;
    let z = 0.125 * g / (n * t);
    let z = if z.value() > 1. + 32. * f64::EPSILON {
        S::scalar(1.)
    } else {
        z
    };
    let ec = e + z * z * (c0 * e - (1. + c0) * ep);
    n * ec * (1. + 2.8 * ec * z * z * z)
}

/// Spin r²SCAN, equations S24-S41, including the gradient-restoring
/// radial correction to y. Only the two density variables, sigma_total
/// and tau_total enter this branch. At the high-alpha join the fourth
/// derivative is unspecified and must not silently select one side.
pub(super) fn r2scan(y: [f64; 7], fourth: bool) -> Result<S<70>> {
    if y[0] + y[1] < 1e-15 {
        return Ok(S::scalar(0.));
    }
    let y = point(y, 1e-15);
    let (a, b) = (var(y[0], 0), var(y[1], 1));
    let s = var(y[2] + 2. * y[3] + y[4], 2);
    let t = var(y[5] + y[6], 3);
    let n = a + b;
    let l = local(a, b);
    let k = (3. * PI * PI * n).pow(1. / 3.);
    let p = 0.25 * s / (k * k * n * n);
    let tw = 0.125 * s / n;
    let spin = 0.5 * (l.a.pow(5. / 3.) + l.b.pow(5. / 3.));
    let tu = 0.3 * k * k * n * spin;
    let alpha = (t - tw) / (tu + 0.001 * tw);
    ensure!(
        !fourth || (alpha.value() - 2.5).abs() > 1e-12,
        "r²SCAN has no unique fourth derivative at the correlation switch"
    );
    let switch = if alpha.value() > 2.5 {
        -0.7 * (1.5 / (1. - alpha)).exp()
    } else if alpha.value() < -64. * f64::EPSILON {
        (-0.64 * alpha / (1. - alpha)).exp()
    } else {
        scan::C
            .iter()
            .rev()
            .fold(S::scalar(0.), |p, k| p * alpha + *k)
    };
    let z2 = l.z * l.z;
    let z6 = z2 * z2 * z2;
    let g = (1. - (2.363 * (2_f64.powf(1. / 3.) - 1.)) * l.f) * (1. - z6 * z6);
    let b = 0.0285764;
    let root = l.r.pow(0.5);
    let d = 1. + 0.0889 * root + 0.125541 * l.r;
    let e = -b / d;
    let e0 = e * g;
    let de0 = g * b * (0.04445 / root + 0.125541) / (d * d);
    let g0 = -(-0.25 * ((4. * 0.12802585262625815) * p).ln_1p()).exp_m1();
    let ecz = g * (e + b * (((-1. / b) * e).exp_m1() * g0).ln_1p());
    let h = GAMMA * l.phi * l.phi * l.phi;
    let w = (-l.e / h).exp_m1();
    let t2 = (PI / 16.) * s / (l.phi * l.phi * n * n * k);
    let beta = BETA * (1. + 0.1 * l.r) / (1. + 0.1778 * l.r);
    let fc = scan::C
        .iter()
        .enumerate()
        .map(|(i, f)| i as f64 * f)
        .sum::<f64>();
    let dy = (fc / 27.)
        * (20. * l.r * (de0 - l.de) - 0.045 * (e0 - l.e))
        * p
        * (-0.361_f64.powi(-4) * p * p).exp()
        / (h * spin * w);
    let yy = beta * t2 / (GAMMA * w) - dy;
    let g1 = -(-0.25 * (4. * yy).ln_1p()).exp_m1();
    let eco = l.e + h * (w * g1).ln_1p();
    Ok(n * (eco + switch * (ecz - eco)))
}
