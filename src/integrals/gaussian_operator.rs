//! Contracted AO integrals for Gaussian operator exp(-alpha |r-C|^2).
//!
//! General Cartesian angular momentum via Hermite expansion.

use crate::numeric::factorials::nsemifac;

const PI: f64 = std::f64::consts::PI;

pub fn gaussian_operator_ao_pair(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    alpha_op: f64,
) -> f64 {
    if is_sp(l1, l2) {
        gaussian_operator_ao_pair_sp(
            l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, cent_c, alpha_op,
        )
    } else {
        gaussian_operator_ao_pair_recursion(
            l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, cent_c, alpha_op,
        )
    }
}

pub fn gaussian_operator_ao_pair_sp(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    alpha_op: f64,
) -> f64 {
    let mut sum = 0.0;
    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        let alpha = expon1[i];
        let n1 = normalize_prim_gau(alpha, l1);
        for j in 0..ncrt_2 {
            let beta = expon2[j];
            let n2 = normalize_prim_gau(beta, l2);

            let v_prim =
                gaussian_operator_prim_sp(l1, l2, alpha, beta, cent1, cent2, cent_c, alpha_op);
            sum += n1 * n2 * coeff_1[i] * coeff_2[j] * v_prim;
        }
    }

    sum
}

pub fn gaussian_operator_ao_pair_recursion(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    alpha_op: f64,
) -> f64 {
    let mut sum = 0.0;
    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        let alpha = expon1[i];
        let n1 = normalize_prim_gau(alpha, l1);
        for j in 0..ncrt_2 {
            let beta = expon2[j];
            let n2 = normalize_prim_gau(beta, l2);

            let v_prim =
                gaussian_operator_prim(l1, l2, alpha, beta, cent1, cent2, cent_c, alpha_op);
            sum += n1 * n2 * coeff_1[i] * coeff_2[j] * v_prim;
        }
    }

    sum
}

fn gaussian_operator_prim(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    alpha_op: f64,
) -> f64 {
    let p = alpha + beta;
    let mu = alpha * beta / p;
    let px = (alpha * cent1[0] + beta * cent2[0]) / p;
    let py = (alpha * cent1[1] + beta * cent2[1]) / p;
    let pz = (alpha * cent1[2] + beta * cent2[2]) / p;

    let dx = cent1[0] - cent2[0];
    let dy = cent1[1] - cent2[1];
    let dz = cent1[2] - cent2[2];
    let kab = (-mu * (dx * dx + dy * dy + dz * dz)).exp();

    let p_prime = p + alpha_op;
    let lambda = p * alpha_op / p_prime;

    let pxp = (p * px + alpha_op * cent_c[0]) / p_prime;
    let pyp = (p * py + alpha_op * cent_c[1]) / p_prime;
    let pzp = (p * pz + alpha_op * cent_c[2]) / p_prime;

    let deltax = pxp - px;
    let deltay = pyp - py;
    let deltaz = pzp - pz;

    let pcx = px - cent_c[0];
    let pcy = py - cent_c[1];
    let pcz = pz - cent_c[2];
    let pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

    let prefac = (PI / p_prime).powf(1.5) * (-lambda * pc2).exp();

    let lx = (l1[0] + l2[0]).max(0) as usize;
    let ly = (l1[1] + l2[1]).max(0) as usize;
    let lz = (l1[2] + l2[2]).max(0) as usize;

    let ex = power_coeffs_axis(l1[0], l2[0], px, cent1[0], cent2[0]);
    let ey = power_coeffs_axis(l1[1], l2[1], py, cent1[1], cent2[1]);
    let ez = power_coeffs_axis(l1[2], l2[2], pz, cent1[2], cent2[2]);

    let hx = hermite_h_axis(lx, deltax, p_prime);
    let hy = hermite_h_axis(ly, deltay, p_prime);
    let hz = hermite_h_axis(lz, deltaz, p_prime);

    let mut sum = 0.0;
    for tx in 0..=lx {
        for ty in 0..=ly {
            for tz in 0..=lz {
                let h = hx[tx] * hy[ty] * hz[tz];
                sum += ex[tx] * ey[ty] * ez[tz] * h;
            }
        }
    }

    kab * prefac * sum
}

fn gaussian_operator_prim_sp(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    alpha_op: f64,
) -> f64 {
    let p = alpha + beta;
    let mu = alpha * beta / p;

    let px = (alpha * cent1[0] + beta * cent2[0]) / p;
    let py = (alpha * cent1[1] + beta * cent2[1]) / p;
    let pz = (alpha * cent1[2] + beta * cent2[2]) / p;

    let dx = cent1[0] - cent2[0];
    let dy = cent1[1] - cent2[1];
    let dz = cent1[2] - cent2[2];
    let kab = (-mu * (dx * dx + dy * dy + dz * dz)).exp();

    let p_prime = p + alpha_op;
    let lambda = p * alpha_op / p_prime;

    let pxp = (p * px + alpha_op * cent_c[0]) / p_prime;
    let pyp = (p * py + alpha_op * cent_c[1]) / p_prime;
    let pzp = (p * pz + alpha_op * cent_c[2]) / p_prime;

    let ix = one_dim_sp(
        l1[0], l2[0], px, cent1[0], cent2[0], cent_c[0], pxp, p_prime, lambda,
    );
    let iy = one_dim_sp(
        l1[1], l2[1], py, cent1[1], cent2[1], cent_c[1], pyp, p_prime, lambda,
    );
    let iz = one_dim_sp(
        l1[2], l2[2], pz, cent1[2], cent2[2], cent_c[2], pzp, p_prime, lambda,
    );

    kab * ix * iy * iz
}

fn one_dim_sp(
    la: isize,
    lb: isize,
    px: f64,
    ax: f64,
    bx: f64,
    cx: f64,
    pxp: f64,
    p_prime: f64,
    lambda: f64,
) -> f64 {
    let delta = pxp - px;
    let s0 = (PI / p_prime).sqrt() * (-lambda * (px - cx).powi(2)).exp();
    let q0 = s0;
    let q1 = delta * s0;
    let q2 = (delta * delta + 1.0 / (2.0 * p_prime)) * s0;

    let pa = px - ax;
    let pb = px - bx;

    match (la, lb) {
        (0, 0) => q0,
        (1, 0) => q1 + pa * q0,
        (0, 1) => q1 + pb * q0,
        (1, 1) => q2 + (pa + pb) * q1 + (pa * pb) * q0,
        _ => 0.0,
    }
}

fn hermite_h_axis(lmax: usize, delta: f64, p_prime: f64) -> Vec<f64> {
    let mut h = vec![0.0f64; lmax + 1];
    h[0] = 1.0;
    if lmax >= 1 {
        h[1] = delta;
    }
    for t in 1..lmax {
        let t_f = t as f64;
        h[t + 1] = delta * h[t] + (t_f / (2.0 * p_prime)) * h[t - 1];
    }
    h
}

fn power_coeffs_axis(l1: isize, l2: isize, px: f64, ax: f64, bx: f64) -> Vec<f64> {
    let l1u = l1.max(0) as usize;
    let l2u = l2.max(0) as usize;
    let ltot = l1u + l2u;
    let mut out = vec![0.0f64; ltot + 1];
    out[0] = 1.0;

    let mut current = out.clone();
    for _ in 0..l1u {
        let mut next = vec![0.0f64; ltot + 1];
        for t in 0..=ltot {
            let base = current[t];
            if base == 0.0 {
                continue;
            }
            next[t] += (px - ax) * base;
            if t + 1 <= ltot {
                next[t + 1] += base;
            }
        }
        current = next;
    }
    for _ in 0..l2u {
        let mut next = vec![0.0f64; ltot + 1];
        for t in 0..=ltot {
            let base = current[t];
            if base == 0.0 {
                continue;
            }
            next[t] += (px - bx) * base;
            if t + 1 <= ltot {
                next[t + 1] += base;
            }
        }
        current = next;
    }
    current
}

fn normalize_prim_gau(expo: f64, l: &[isize; 3]) -> f64 {
    let dum = (2.0 * expo / PI).sqrt();
    let prefac = dum * dum * dum;

    let nom = (4.0 * expo).powi((l[0] + l[1] + l[2]) as i32);
    let denom = (nsemifac(2 * l[0] - 1) * nsemifac(2 * l[1] - 1) * nsemifac(2 * l[2] - 1)) as f64;

    (prefac * nom / denom).sqrt()
}

fn is_sp(l1: &[isize; 3], l2: &[isize; 3]) -> bool {
    (0..3).all(|d| (0..=1).contains(&l1[d]) && (0..=1).contains(&l2[d]))
}
