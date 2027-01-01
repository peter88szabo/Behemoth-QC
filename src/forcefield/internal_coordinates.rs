//! Energy and gradient of the internal coordinates every classical force
//! field is built from: a bond length, a bond angle and a dihedral angle.
//!
//! Each function takes the full flat geometry in bohr, accumulates Hartree per
//! bohr into `grad`, and returns the energy in Hartree. Keeping them here
//! means the dihedral derivative, which is the one that is easy to get
//! subtly wrong, exists once and is tested once.

use anyhow::{ensure, Result};

pub fn separation(x: &[f64], i: usize, j: usize) -> [f64; 3] {
    [x[3 * i] - x[3 * j], x[3 * i + 1] - x[3 * j + 1], x[3 * i + 2] - x[3 * j + 2]]
}

pub fn add(grad: &mut [f64], i: usize, g: [f64; 3]) {
    for k in 0..3 {
        grad[3 * i + k] += g[k];
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// `E = k (r - r0)^2`. Note the convention: no one-half, as OPLS-AA and AMBER
/// tabulate it.
pub fn harmonic_stretch(x: &[f64], grad: &mut [f64], i: usize, j: usize, k: f64, r0: f64) -> Result<f64> {
    let d = separation(x, i, j);
    let r2 = dot(d, d);
    ensure!(r2 > 0.0, "bonded atoms {i} and {j} coincide");
    let r = r2.sqrt();
    let delta = r - r0;
    let energy = k * delta * delta;
    let g = scale(d, 2.0 * k * delta / r);
    add(grad, i, g);
    add(grad, j, scale(g, -1.0));
    Ok(energy)
}

/// `E = k (theta - theta0)^2` for the angle at `j` between `i` and `k`.
pub fn harmonic_bend(
    x: &[f64],
    grad: &mut [f64],
    i: usize,
    j: usize,
    k: usize,
    k_theta: f64,
    theta0: f64,
) -> Result<f64> {
    let u = separation(x, i, j);
    let v = separation(x, k, j);
    let (lu2, lv2) = (dot(u, u), dot(v, v));
    ensure!(lu2 > 0.0 && lv2 > 0.0, "angle atoms {i},{j},{k} coincide");
    let (lu, lv) = (lu2.sqrt(), lv2.sqrt());
    let cos_theta = (dot(u, v) / (lu * lv)).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();
    let delta = theta - theta0;
    let energy = k_theta * delta * delta;
    let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
    // At exactly linear or coincident geometry the angle derivative is
    // undefined; the energy is still correct and the force is zero there.
    if sin_theta < 1.0e-10 {
        return Ok(energy);
    }
    let de_dcos = -2.0 * k_theta * delta / sin_theta;
    let mut gi = [0.0; 3];
    let mut gk = [0.0; 3];
    for a in 0..3 {
        gi[a] = de_dcos * (v[a] / (lu * lv) - cos_theta * u[a] / lu2);
        gk[a] = de_dcos * (u[a] / (lu * lv) - cos_theta * v[a] / lv2);
    }
    add(grad, i, gi);
    add(grad, k, gk);
    add(grad, j, [-(gi[0] + gk[0]), -(gi[1] + gk[1]), -(gi[2] + gk[2])]);
    Ok(energy)
}

/// The dihedral angle `i-j-k-l` and its derivative with respect to each atom.
///
/// Returns `(phi, [dphi/dr_i, dphi/dr_j, dphi/dr_k, dphi/dr_l])` with `phi` in
/// radians on `(-pi, pi]`, following the IUPAC sign convention. The four
/// derivatives sum to zero, so a torsion exerts no net force.
pub fn dihedral_and_derivative(x: &[f64], i: usize, j: usize, k: usize, l: usize) -> Result<(f64, [[f64; 3]; 4])> {
    let b1 = separation(x, j, i);
    let b2 = separation(x, k, j);
    let b3 = separation(x, l, k);
    let n1 = cross(b1, b2);
    let n2 = cross(b2, b3);
    let (n1_2, n2_2, b2_2) = (dot(n1, n1), dot(n2, n2), dot(b2, b2));
    ensure!(
        n1_2 > 0.0 && n2_2 > 0.0 && b2_2 > 0.0,
        "dihedral {i}-{j}-{k}-{l} is degenerate: three of its atoms are collinear"
    );
    let b2_length = b2_2.sqrt();
    let phi = (dot(cross(n1, n2), b2) / b2_length).atan2(dot(n1, n2));

    let d_i = scale(n1, -b2_length / n1_2);
    let d_l = scale(n2, b2_length / n2_2);
    let c1 = dot(b1, b2) / b2_2;
    let c3 = dot(b3, b2) / b2_2;
    // Signs follow from `b1` pointing i->j here; texts that define it as
    // j->i carry the opposite sign on `c1`. Verified against finite
    // differences in `opls_tests`.
    let mut d_j = [0.0; 3];
    let mut d_k = [0.0; 3];
    for a in 0..3 {
        d_j[a] = -(1.0 + c1) * d_i[a] + c3 * d_l[a];
        d_k[a] = -(1.0 + c3) * d_l[a] + c1 * d_i[a];
    }
    Ok((phi, [d_i, d_j, d_k, d_l]))
}

/// OPLS's three-term torsion,
/// `E = V1/2 [1+cos p] + V2/2 [1-cos 2p] + V3/2 [1+cos 3p]`.
pub fn opls_torsion(
    x: &[f64],
    grad: &mut [f64],
    atoms: [usize; 4],
    v1: f64,
    v2: f64,
    v3: f64,
) -> Result<f64> {
    let (phi, derivatives) = dihedral_and_derivative(x, atoms[0], atoms[1], atoms[2], atoms[3])?;
    let energy = 0.5 * v1 * (1.0 + phi.cos()) + 0.5 * v2 * (1.0 - (2.0 * phi).cos())
        + 0.5 * v3 * (1.0 + (3.0 * phi).cos());
    let de_dphi = -0.5 * v1 * phi.sin() + v2 * (2.0 * phi).sin() - 1.5 * v3 * (3.0 * phi).sin();
    for (atom, d) in atoms.iter().zip(&derivatives) {
        add(grad, *atom, scale(*d, de_dphi));
    }
    Ok(energy)
}

/// Out-of-plane term for an sp2 centre, `E = (V2/2) [1 - cos 2p]`. Zero
/// whenever the four atoms are coplanar, whichever ordering is used.
pub fn improper_torsion(x: &[f64], grad: &mut [f64], atoms: [usize; 4], v2: f64) -> Result<f64> {
    let (phi, derivatives) = dihedral_and_derivative(x, atoms[0], atoms[1], atoms[2], atoms[3])?;
    let energy = 0.5 * v2 * (1.0 - (2.0 * phi).cos());
    let de_dphi = v2 * (2.0 * phi).sin();
    for (atom, d) in atoms.iter().zip(&derivatives) {
        add(grad, *atom, scale(*d, de_dphi));
    }
    Ok(energy)
}

/// TraPPE's torsion,
/// `u = c0 + c1 [1+cos p] + c2 [1-cos 2p] + c3 [1+cos 3p]`.
///
/// The same three harmonics as OPLS's series but with a constant term and
/// without its one-half factors, so `c_i` here equals `V_i / 2` there. Keeping
/// both spellings rather than converting at the call site is deliberate: each
/// force field is then entered exactly as its own paper tabulates it.
pub fn trappe_torsion(
    x: &[f64],
    grad: &mut [f64],
    atoms: [usize; 4],
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
) -> Result<f64> {
    Ok(c0 + opls_torsion(x, grad, atoms, 2.0 * c1, 2.0 * c2, 2.0 * c3)?)
}
