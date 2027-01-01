//! Geometry derivatives of the Gaussian conductor. All positions are in bohr.
//! The width follows the *exposed* area. Holding it fixed changes both
//! the explicit second derivative and the right hand sides for dq/dR.

use super::{Channels, Mat, SIGNS};
use crate::molecule::Molecule;
use crate::numeric::boys::boys_sequence;
use crate::solvation::conductor::{GAUSSIAN_EXPONENT_SCALE, SELF_ENERGY_SCALE};
use crate::solvation::{switch_and_derivative, Cavity, Tessera};
use std::f64::consts::{FRAC_2_SQRT_PI, PI};

type Direction = (usize, f64);

/// Scatter a 3x3 derivative of a relative vector R_a - R_b. The two
/// mixed blocks have the negative sign required by translation invariance.
pub(super) fn radial(
    h: &mut Mat,
    a: usize,
    b: usize,
    unit: [f64; 3],
    parallel: f64,
    transverse: f64,
) {
    if a == b {
        return;
    }
    for i in 0..3 {
        for j in 0..3 {
            let v =
                (parallel - transverse) * unit[i] * unit[j] + if i == j { transverse } else { 0. };
            h[(3 * a + i, 3 * a + j)] += v;
            h[(3 * b + i, 3 * b + j)] += v;
            h[(3 * a + i, 3 * b + j)] -= v;
            h[(3 * b + i, 3 * a + j)] -= v;
        }
    }
}

/// Add c x y^T. A switched tessera moves with its owner and only the
/// neighbouring spheres whose smooth shells contain the point.
fn outer(h: &mut Mat, x: &[Direction], y: &[Direction], c: f64) {
    if c != 0. {
        for &(i, u) in x {
            for &(j, v) in y {
                h[(i, j)] += c * u * v;
            }
        }
    }
}

/// A_i is a constant Lebedev area times a product of quintic switches.
/// d^2 A = dA dA^T / A + A sum d^2 log(s). Only retained tesserae enter
/// (every factor is positive). This also includes cross-sphere derivatives.
fn area_second(
    mol: &Molecule,
    cavity: &Cavity,
    t: &Tessera,
    da: &[Direction],
    weight: f64,
    h: &mut Mat,
) {
    if da.is_empty() || weight == 0. {
        return;
    }
    outer(h, da, da, weight / t.area);
    for &(b, _) in &t.weight_gradient {
        if t.atom == b {
            continue;
        }
        let d: [f64; 3] = std::array::from_fn(|i| t.position[i] - mol.atom[b].coord[i]);
        let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        let radius = cavity.radii[b];
        let width = cavity.switching_width;
        let (s, ds) = switch_and_derivative(r, radius, width);
        if ds == 0. {
            continue;
        }
        let span = 2. * radius * width;
        let u = (r - (radius - radius * width)) / span;
        let d2s = 60. * u * (u - 1.) * (2. * u - 1.) / (span * span);
        let k = weight * t.area;
        radial(
            h,
            t.atom,
            b,
            d.map(|x| x / r),
            k * (d2s / s - (ds / s).powi(2)),
            k * ds / (r * s),
        );
    }
}

/// Accumulate (S_x q)/f, and contract q^T S_xy q/(2f) directly into H.
/// S_ij = 2 z F0(z^2 u)/sqrt(pi), u = |r_i-r_j|^2, z = k/sqrt(s),
/// s = A_i+A_j. Differentiating with respect to s gives a Gaussian,
/// avoiding cancellation of the F0 and F1 terms at large separation.
/// Ward sums are local, and no family of surface derivative matrices is stored.
pub(super) fn contract(
    mol: &Molecule,
    cavity: &Cavity,
    scale: f64,
    q: &Channels<Vec<f64>>,
    b: &mut Channels<Mat>,
    h: &mut Mat,
) {
    let sites = &cavity.tesserae;
    let areas: Vec<Vec<Direction>> = sites
        .iter()
        .map(|t| {
            t.weight_gradient
                .iter()
                .flat_map(|(atom, g)| {
                    g.iter()
                        .enumerate()
                        .map(move |(k, x)| (3 * atom + k, x * (t.area / t.weight)))
                })
                .collect()
        })
        .collect();
    let mut second = vec![0.; sites.len()];
    let pair_weight =
        |i: usize, j: usize| (0..3).map(|c| SIGNS[c] * q[c][i] * q[c][j]).sum::<f64>() / scale;
    let mut ds = Vec::new();
    let mut du = Vec::with_capacity(6);
    for (i, t) in sites.iter().enumerate() {
        let w = 0.5 * pair_weight(i, i);
        let sii = SELF_ENERGY_SCALE * (4. * PI / t.area).sqrt();
        let fa = -0.5 * sii / t.area;
        second[i] += w * fa;
        outer(h, &areas[i], &areas[i], 0.75 * w * sii / t.area.powi(2));
        for &(x, d) in &areas[i] {
            for c in 0..3 {
                b[c][(x, i)] += fa * d * q[c][i] / scale;
            }
        }
        for (j, p) in sites[..i].iter().enumerate() {
            ds.clear();
            ds.extend_from_slice(&areas[i]);
            ds.extend_from_slice(&areas[j]);
            if t.atom == p.atom && ds.is_empty() {
                continue;
            }
            let delta: [f64; 3] = std::array::from_fn(|k| t.position[k] - p.position[k]);
            let u = delta.iter().map(|r| r * r).sum::<f64>();
            du.clear();
            if t.atom != p.atom {
                for (k, d) in delta.iter().enumerate() {
                    du.push((3 * t.atom + k, 2. * d));
                    du.push((3 * p.atom + k, -2. * d));
                }
            }
            let s = t.area + p.area;
            let z = GAUSSIAN_EXPONENT_SCALE / s.sqrt();
            let arg = z * z * u;
            let mut boys = [0.; 3];
            boys_sequence(2, arg, &mut boys);
            let fu = -FRAC_2_SQRT_PI * z.powi(3) * boys[1];
            let fuu = FRAC_2_SQRT_PI * z.powi(5) * boys[2];
            let fs = -0.5 * FRAC_2_SQRT_PI * z * (-arg).exp() / s;
            let fss = fs * (arg - 1.5) / s;
            let fus = -z * z * fs;
            let w = pair_weight(i, j);
            second[i] += w * fs;
            second[j] += w * fs;
            for (list, fac) in [(&du, fu), (&ds, fs)] {
                for &(x, d) in list {
                    let k = fac * d / scale;
                    for c in 0..3 {
                        b[c][(x, i)] += k * q[c][j];
                        b[c][(x, j)] += k * q[c][i];
                    }
                }
            }
            outer(h, &du, &du, w * fuu);
            outer(h, &ds, &ds, w * fss);
            outer(h, &du, &ds, w * fus);
            outer(h, &ds, &du, w * fus);
            radial(h, t.atom, p.atom, [0.; 3], 2. * w * fu, 2. * w * fu);
        }
    }
    for (i, t) in sites.iter().enumerate() {
        area_second(mol, cavity, t, &areas[i], second[i], h);
    }
}
