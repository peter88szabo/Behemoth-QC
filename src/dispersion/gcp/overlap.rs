//! Normalized s-type Slater overlap and its first two radial derivatives.
//!
//! This is the compact auxiliary-integral form used by current s-dftd3.  It
//! covers the effective 1s, 2s, and 3s shells used by the gCP model.

use anyhow::{bail, Result};

/// Return the normalized overlap and its derivative per bohr for gCP.
/// Use the same auxiliary moments for energy, forces and force constants.
pub(crate) fn slater_overlap(
    distance: f64,
    z_a: usize,
    z_b: usize,
    exponent_a: f64,
    exponent_b: f64,
) -> Result<(f64, f64)> {
    let (s, ds, _) = slater_overlap_curvature(distance, z_a, z_b, exponent_a, exponent_b)?;
    Ok((s, ds))
}

/// Slater s-shell overlap, slope and curvature with respect to the
/// internuclear distance in bohr. A_p'=-A_{p+1}, B_q'=-B_{q+1}.
/// The largest p or q is six, so the existing nine moments suffice.
/// Near equal exponents the B moments use a parity series converged
/// through the highest moment needed for the second derivative.
pub(super) fn slater_overlap_curvature(
    distance: f64,
    z_a: usize,
    z_b: usize,
    exponent_a: f64,
    exponent_b: f64,
) -> Result<(f64, f64, f64)> {
    if distance <= 0.0 || exponent_a <= 0.0 || exponent_b <= 0.0 {
        bail!("gCP Slater overlap requires positive distance and exponents");
    }

    let shell_a = shell(z_a)?;
    let shell_b = shell(z_b)?;
    let (mut za, mut zb) = (exponent_a, exponent_b);

    let (m, weights, pa, qb, normalization): (i32, &[f64], &[usize], &[usize], f64) =
        match shell_a * shell_b {
            1 => (
                3,
                &[1.0, -1.0],
                &[2, 0],
                &[0, 2],
                0.25 * (za * zb).powi(3).sqrt(),
            ),
            2 => {
                if shell_a >= shell_b {
                    std::mem::swap(&mut za, &mut zb);
                }
                (
                    4,
                    &[1.0, -1.0, 1.0, -1.0],
                    &[3, 0, 2, 1],
                    &[0, 3, 1, 2],
                    (1.0_f64 / 3.0).sqrt() * (za.powi(3) * zb.powi(5)).sqrt() * 0.125,
                )
            }
            3 => {
                if shell_a >= shell_b {
                    std::mem::swap(&mut za, &mut zb);
                }
                (
                    5,
                    &[1.0, -1.0, 2.0, -2.0],
                    &[4, 0, 3, 1],
                    &[0, 4, 1, 3],
                    (za.powi(3) * zb.powi(7) / 7.5).sqrt() * 0.0625 / 3.0_f64.sqrt(),
                )
            }
            4 => (
                5,
                &[1.0, 1.0, -2.0],
                &[4, 0, 2],
                &[0, 4, 2],
                (za * zb).powi(5).sqrt() * 0.0625 / 3.0,
            ),
            6 => {
                if shell_a >= shell_b {
                    std::mem::swap(&mut za, &mut zb);
                }
                (
                    6,
                    &[1.0, 1.0, -2.0, -2.0, 1.0, 1.0],
                    &[5, 4, 3, 2, 1, 0],
                    &[0, 1, 2, 3, 4, 5],
                    (za.powi(5) * zb.powi(7) / 7.5).sqrt() * 0.03125 / 3.0,
                )
            }
            9 => (
                7,
                &[1.0, -3.0, 3.0, -1.0],
                &[6, 4, 2, 0],
                &[0, 2, 4, 6],
                (za * zb).powi(7).sqrt() / 1440.0,
            ),
            _ => unreachable!("only effective 1s, 2s, and 3s shells are used"),
        };

    let ha = 0.5 * (za + zb);
    let hb = 0.5 * (zb - za);
    let a = a_auxiliary(ha * distance);
    let b = b_auxiliary(hb * distance);

    let mut f0 = 0.0;
    let mut f1 = 0.0;
    let mut f2 = 0.0;
    for term in 0..weights.len() {
        let p = pa[term];
        let q = qb[term];
        f0 += weights[term] * a[p] * b[q];
        f1 -= weights[term] * (ha * a[p + 1] * b[q] + hb * a[p] * b[q + 1]);
        f2 += weights[term]
            * (ha * ha * a[p + 2] * b[q]
                + 2. * ha * hb * a[p + 1] * b[q + 1]
                + hb * hb * a[p] * b[q + 2]);
    }

    let r_m = distance.powi(m);
    let overlap = normalization * r_m * f0;
    let derivative = normalization * (f64::from(m) * distance.powi(m - 1) * f0 + r_m * f1);
    let curvature = normalization
        * (f64::from(m * (m - 1)) * distance.powi(m - 2) * f0
            + 2. * f64::from(m) * distance.powi(m - 1) * f1
            + r_m * f2);
    Ok((overlap, derivative, curvature))
}

fn shell(z: usize) -> Result<usize> {
    match z {
        1..=2 => Ok(1),
        3..=10 => Ok(2),
        11..=36 => Ok(3),
        _ => bail!("invalid effective atomic number Z={z} in gCP overlap"),
    }
}

fn a_auxiliary(x: f64) -> [f64; 9] {
    let exponential = (-x).exp();
    let reciprocal = x.recip();
    let mut a = [0.0; 9];
    a[0] = exponential * reciprocal;
    for k in 1..a.len() {
        a[k] = (k as f64 * a[k - 1] + exponential) * reciprocal;
    }
    a
}

/// B_k(x) = integral from -1 to 1 of t^k exp(-x t) dt. Cancellation
/// in the finite formula is controlled by |x| = |ζ_b-ζ_a| R/2.
/// Using only the exponent difference loses precision at short R,
/// especially for the eighth moment required by a 3s–3s curvature.
fn b_auxiliary(x: f64) -> [f64; 9] {
    if x.abs() <= 2. {
        return b_integral(x);
    }
    let positive = x.exp();
    let negative = (-x).exp();
    let reciprocal = x.recip();
    let mut b = [0.0; 9];
    for (k, value) in b.iter_mut().enumerate() {
        let mut term = reciprocal;
        let mut sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let mut sum_positive = sign * term;
        let mut sum_negative = term;
        for j in 1..=k {
            term *= (k - j + 1) as f64 * reciprocal;
            sign = -sign;
            sum_positive += sign * term;
            sum_negative += term;
        }
        *value = positive * sum_positive - negative * sum_negative;
    }
    b
}

/// Inside |x| <= 2 the omitted integrated terms beyond degree 32
/// are below 1e-25. Within each parity all nonzero terms have the
/// same sign. The x=0 limit of every moment follows directly.
fn b_integral(x: f64) -> [f64; 9] {
    let mut b = [0.0; 9];
    if x == 0.0 {
        for k in (0..b.len()).step_by(2) {
            b[k] = 2.0 / (k as f64 + 1.0);
        }
        return b;
    }

    let mut powers = [0.0; 33];
    powers[0] = 1.0;
    for i in 1..powers.len() {
        powers[i] = powers[i - 1] * (-x) / i as f64;
    }
    for (k, value) in b.iter_mut().enumerate() {
        let mut sum = 0.0;
        for i in ((k % 2)..powers.len()).step_by(2) {
            sum += powers[i] / (k + i + 1) as f64;
        }
        *value = 2.0 * sum;
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_is_symmetric() {
        let ab = slater_overlap(2.7, 1, 8, 1.3, 2.1).unwrap();
        let ba = slater_overlap(2.7, 8, 1, 2.1, 1.3).unwrap();
        assert!((ab.0 - ba.0).abs() < 1.0e-12);
        assert!((ab.1 - ba.1).abs() < 1.0e-12);
    }

    #[test]
    fn radial_derivative_matches_finite_difference() {
        let distance = 3.1;
        let step = 1.0e-5;
        let (_, derivative) = slater_overlap(distance, 6, 8, 1.7, 2.2).unwrap();
        let plus = slater_overlap(distance + step, 6, 8, 1.7, 2.2).unwrap().0;
        let minus = slater_overlap(distance - step, 6, 8, 1.7, 2.2).unwrap().0;
        assert!((derivative - (plus - minus) / (2.0 * step)).abs() < 1.0e-8);
    }

    /// Cover every effective shell pair, including near-coincident
    /// exponents and the boundary between the two moment evaluations.
    #[test]
    fn slater_curvature_all_gcp_shells() {
        for za in [1, 6, 16] {
            for zb in [1, 8, 17] {
                for (r, delta) in [(1., 0.11), (3.4, 0.), (3.4, 0.03), (4., 1.), (5., 1.2)] {
                    let value = |x| slater_overlap_curvature(x, za, zb, 1.3, 1.3 + delta).unwrap();
                    let (_, g, h) = value(r);
                    let step = 1e-4;
                    let a = value(r + step);
                    let b = value(r - step);
                    assert!((g - (a.0 - b.0) / (2. * step)).abs() < 1e-8);
                    assert!((h - (a.1 - b.1) / (2. * step)).abs() < 1e-8);
                }
            }
        }
    }
}
