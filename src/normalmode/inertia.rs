use std::f64::consts::PI; // Import PI from the standard library
const AV: f64 = 6.022045e0;
const PH: f64 = 6.626176e0;
const SL: f64 = 2.99792458e0;
const TOCM1: f64 = 1.0e2 * (PH * AV) / (8.0 * PI * PI * SL);
const TOMHZ: f64 = 1.0e6 * (PH * AV) / (8.0 * PI * PI);

use crate::numeric::linalg::{Backend, LinAlg};
use ndarray::Array2;

pub fn get_brot(xyz: &Vec<[f64; 3]>, mass: &Vec<f64>) -> [f64; 3] {
    // Centre of mass: the inertia tensor must be taken about the centre of mass,
    // otherwise the parallel-axis term M*|r_cm|^2 inflates the moments.
    let total_mass: f64 = mass.iter().sum();
    let mut cm = [0.0; 3];
    for (k, &mass) in mass.iter().enumerate() {
        for i in 0..3 {
            cm[i] += mass * xyz[k][i];
        }
    }
    for i in 0..3 {
        cm[i] /= total_mass;
    }

    let mut ixx = 0.0;
    let mut iyy = 0.0;
    let mut izz = 0.0;
    let mut ixy = 0.0;
    let mut ixz = 0.0;
    let mut iyz = 0.0;

    // Inertia tensor I = sum_k m_k (|r_k|^2 * 1 - r_k r_k^T), r_k relative to the centre of mass;
    // the off-diagonal elements carry a minus sign.
    for (k, &mass) in mass.iter().enumerate() {
        let x = xyz[k][0] - cm[0];
        let y = xyz[k][1] - cm[1];
        let z = xyz[k][2] - cm[2];

        let x2 = x * x;
        let y2 = y * y;
        let z2 = z * z;

        ixx += mass * (y2 + z2);
        iyy += mass * (x2 + z2);
        izz += mass * (x2 + y2);
        ixy -= mass * x * y;
        ixz -= mass * x * z;
        iyz -= mass * y * z;
    }

    let la = LinAlg::new(Backend::Auto).expect("inertia: failed to init linalg");
    let mut it = Array2::<f64>::zeros((3, 3));
    it[(0, 0)] = ixx;
    it[(0, 1)] = ixy;
    it[(0, 2)] = ixz;
    it[(1, 0)] = ixy;
    it[(1, 1)] = iyy;
    it[(1, 2)] = iyz;
    it[(2, 0)] = ixz;
    it[(2, 1)] = iyz;
    it[(2, 2)] = izz;
    let (eigval, _eigvec) = la.eigh(&it).expect("inertia: eigh failed");

    let mut inertia_amuang2 = [0.0; 3]; // Initialize with a size of 3
    let mut brot_cm1 = [0.0; 3]; // Initialize with a size of 3
    let mut brot_mhz = [0.0; 3]; // Initialize with a size of 3

    for i in 0..3 {
        brot_cm1[i] = TOCM1 / eigval[i];
        brot_mhz[i] = TOMHZ / eigval[i];
        inertia_amuang2[i] = eigval[i] / AV * 10.0;
    }

    //if you need brot or intertia in other units, then just print them
    return brot_cm1;
}

/// Rotational symmetry number `sigma`: the number of proper rotations,
/// identity included, that map the molecule onto itself (atoms matched by
/// mass, within `0.05` bohr).
///
/// `xyz` in any length unit consistent with the tolerance (bohr here).
/// Linear molecules give 2 with an inversion centre (D-infinity-h: H2, O2,
/// CO2) and 1 otherwise; a single atom gives 1. Otherwise every candidate axis
/// -- principal axes, atom directions, midpoints of equal-mass pairs, and
/// normals of atom pairs -- is tried with rotations by `2 pi / k`,
/// `k = 2..=8`, and the distinct atom permutations they induce are counted:
/// for a non-linear molecule a proper rotation is fixed by its permutation.
pub fn rotational_symmetry_number(xyz: &[[f64; 3]], mass: &[f64]) -> usize {
    const TOLERANCE: f64 = 0.05;
    let n = xyz.len().min(mass.len());
    if n <= 1 {
        return 1;
    }
    let total: f64 = mass[..n].iter().sum();
    let mut centre = [0.0; 3];
    for (r, &m) in xyz[..n].iter().zip(&mass[..n]) {
        for i in 0..3 {
            centre[i] += m * r[i] / total;
        }
    }
    let r: Vec<[f64; 3]> = xyz[..n].iter().map(|p| [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]]).collect();
    let same_mass = |i: usize, j: usize| (mass[i] - mass[j]).abs() < 1.0e-3;
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    // The permutation an operation induces, if it maps every atom onto an
    // equal-mass atom.
    let image = |op: &dyn Fn([f64; 3]) -> [f64; 3]| -> Option<Vec<usize>> {
        let mut permutation = Vec::with_capacity(n);
        for i in 0..n {
            let target = op(r[i]);
            let j = (0..n).find(|&j| {
                same_mass(i, j) && norm([target[0] - r[j][0], target[1] - r[j][1], target[2] - r[j][2]]) < TOLERANCE
            })?;
            permutation.push(j);
        }
        Some(permutation)
    };

    // Linear: every atom on one line through the centre of mass.
    let far = (0..n).max_by(|&a, &b| norm(r[a]).total_cmp(&norm(r[b]))).expect("atoms");
    let direction = r[far];
    let length = norm(direction);
    let linear = length < TOLERANCE || r.iter().all(|p| norm(cross(*p, direction)) / length < TOLERANCE);
    if linear {
        return if image(&|p| [-p[0], -p[1], -p[2]]).is_some() { 2 } else { 1 };
    }

    // Candidate axes, unit vectors.
    let mut axes: Vec<[f64; 3]> = Vec::new();
    let mut add = |v: [f64; 3]| {
        let l = norm(v);
        if l < 1.0e-6 {
            return;
        }
        let u = [v[0] / l, v[1] / l, v[2] / l];
        let parallel = |a: &[f64; 3]| (a[0] * u[0] + a[1] * u[1] + a[2] * u[2]).abs() > 1.0 - 1.0e-8;
        if !axes.iter().any(parallel) {
            axes.push(u);
        }
    };
    let mut tensor = Array2::<f64>::zeros((3, 3));
    for (p, &m) in r.iter().zip(&mass[..n]) {
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        for a in 0..3 {
            tensor[(a, a)] += m * r2;
            for b in 0..3 {
                tensor[(a, b)] -= m * p[a] * p[b];
            }
        }
    }
    if let Ok((_, vectors)) = LinAlg::new(Backend::Auto).and_then(|la| la.eigh(&tensor)) {
        for k in 0..3 {
            add([vectors[(0, k)], vectors[(1, k)], vectors[(2, k)]]);
        }
    }
    for i in 0..n {
        if norm(r[i]) > TOLERANCE {
            add(r[i]);
        }
        for j in 0..i {
            if same_mass(i, j) {
                add([r[i][0] + r[j][0], r[i][1] + r[j][1], r[i][2] + r[j][2]]);
            }
            add(cross(r[i], r[j]));
        }
    }

    let mut rotations: std::collections::BTreeSet<Vec<usize>> = std::collections::BTreeSet::new();
    let identity: Vec<usize> = (0..n).collect();
    for u in &axes {
        for order in 2..=8usize {
            let angle = 2.0 * PI / order as f64;
            let (s, c) = angle.sin_cos();
            // Rodrigues: R p = p cos + (u x p) sin + u (u . p)(1 - cos).
            let rotate = |p: [f64; 3]| {
                let ux = cross(*u, p);
                let dot = u[0] * p[0] + u[1] * p[1] + u[2] * p[2];
                [
                    p[0] * c + ux[0] * s + u[0] * dot * (1.0 - c),
                    p[1] * c + ux[1] * s + u[1] * dot * (1.0 - c),
                    p[2] * c + ux[2] * s + u[2] * dot * (1.0 - c),
                ]
            };
            if let Some(permutation) = image(&rotate) {
                // Its powers are symmetry operations too.
                let mut power = permutation.clone();
                while power != identity {
                    rotations.insert(power.clone());
                    power = power.iter().map(|&k| permutation[k]).collect();
                }
            }
        }
    }
    rotations.len() + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetry_numbers_of_common_molecules() {
        let bohr = 1.0 / 0.529_177_210_9;
        let scale = |atoms: &[[f64; 3]]| atoms.iter().map(|a| [a[0] * bohr, a[1] * bohr, a[2] * bohr]).collect::<Vec<_>>();
        let (h, c, n, o) = (1.008, 12.011, 14.007, 15.999);
        let water = scale(&[[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]);
        assert_eq!(rotational_symmetry_number(&water, &[o, h, h]), 2);
        let ammonia = scale(&[[0.0, 0.0, 0.1162], [0.0, 0.9397, -0.2711], [0.8138, -0.4699, -0.2711], [-0.8138, -0.4699, -0.2711]]);
        assert_eq!(rotational_symmetry_number(&ammonia, &[n, h, h, h]), 3);
        let d = 0.6276;
        let methane = scale(&[[0.0, 0.0, 0.0], [d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]]);
        assert_eq!(rotational_symmetry_number(&methane, &[c, h, h, h, h]), 12);
        let oxygen = scale(&[[0.0, 0.0, 0.0], [0.0, 0.0, 1.2075]]);
        assert_eq!(rotational_symmetry_number(&oxygen, &[o, o]), 2);
        let carbon_monoxide = scale(&[[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]]);
        assert_eq!(rotational_symmetry_number(&carbon_monoxide, &[c, o]), 1);
        let carbon_dioxide = scale(&[[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]]);
        assert_eq!(rotational_symmetry_number(&carbon_dioxide, &[o, c, o]), 2);
        // Methanol (Cs): no proper rotation besides the identity.
        let methanol = scale(&[
            [-0.0469, 0.6612, 0.0], [-0.0469, -0.7570, 0.0], [-1.0881, 0.9765, 0.0],
            [0.4362, 1.0809, 0.8899], [0.4362, 1.0809, -0.8899], [0.8681, -1.0855, 0.0],
        ]);
        assert_eq!(rotational_symmetry_number(&methanol, &[c, o, h, h, h, h]), 1);
        // Staggered ethane (D3d): 6.
        let (cc, ch, z) = (0.7651, 1.0940, 0.3577);
        let mut ethane = vec![[0.0, 0.0, cc], [0.0, 0.0, -cc]];
        for k in 0..3 {
            let phi = 2.0 * PI * k as f64 / 3.0;
            ethane.push([ch * 0.9428 * phi.cos(), ch * 0.9428 * phi.sin(), cc + z]);
            let phi = phi + PI / 3.0;
            ethane.push([ch * 0.9428 * phi.cos(), ch * 0.9428 * phi.sin(), -cc - z]);
        }
        assert_eq!(rotational_symmetry_number(&scale(&ethane), &[c, c, h, h, h, h, h, h]), 6);
    }

    // Rotation matrix R = Rz(gamma) * Ry(beta) * Rz(alpha) for generic Euler angles,
    // so that all three products of inertia become non-zero after rotation.
    fn euler_rotation(alpha: f64, beta: f64, gamma: f64) -> [[f64; 3]; 3] {
        let (sa, ca) = alpha.sin_cos();
        let (sb, cb) = beta.sin_cos();
        let (sg, cg) = gamma.sin_cos();
        let rz_a = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]];
        let ry_b = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
        let rz_g = [[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]];
        let mul = |p: [[f64; 3]; 3], q: [[f64; 3]; 3]| {
            let mut r = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        r[i][j] += p[i][k] * q[k][j];
                    }
                }
            }
            r
        };
        mul(rz_g, mul(ry_b, rz_a))
    }

    #[test]
    fn brot_is_invariant_under_rotation_and_translation() {
        // Pairs of equal masses at +-a x, +-b y, +-c z: the centre of mass is the origin and the
        // inertia tensor is diagonal, so the principal moments are known exactly:
        //   I_x = 2(m2 b^2 + m3 c^2),  I_y = 2(m1 a^2 + m3 c^2),  I_z = 2(m1 a^2 + m2 b^2)
        let (m1, m2, m3) = (1.0, 12.0, 16.0);
        let (a, b, c) = (1.1, 0.7, 1.9);
        let mass = vec![m1, m1, m2, m2, m3, m3];
        let body = [
            [a, 0.0, 0.0],
            [-a, 0.0, 0.0],
            [0.0, b, 0.0],
            [0.0, -b, 0.0],
            [0.0, 0.0, c],
            [0.0, 0.0, -c],
        ];

        let mut moments = [
            2.0 * (m2 * b * b + m3 * c * c),
            2.0 * (m1 * a * a + m3 * c * c),
            2.0 * (m1 * a * a + m2 * b * b),
        ];
        moments.sort_by(|p, q| p.partial_cmp(q).unwrap());
        let expected = [TOCM1 / moments[0], TOCM1 / moments[1], TOCM1 / moments[2]];

        // Rotate to a generic orientation and move the centre of mass away from the origin.
        let rot = euler_rotation(0.3, 0.7, 1.1);
        let shift = [2.5, -1.3, 0.8];
        let xyz: Vec<[f64; 3]> = body
            .iter()
            .map(|r| {
                let mut out = [0.0; 3];
                for i in 0..3 {
                    out[i] = rot[i][0] * r[0] + rot[i][1] * r[1] + rot[i][2] * r[2] + shift[i];
                }
                out
            })
            .collect();

        let brot = get_brot(&xyz, &mass);

        for i in 0..3 {
            let rel = (brot[i] - expected[i]).abs() / expected[i];
            assert!(
                rel < 1.0e-8,
                "B[{i}] = {} cm-1, expected {} cm-1 (rel. err. {rel:e})",
                brot[i],
                expected[i]
            );
        }
    }
}
