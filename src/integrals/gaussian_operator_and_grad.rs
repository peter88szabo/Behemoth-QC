//! Contracted AO integrals for Gaussian operator exp(-alpha |r-C|^2) with gradients.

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

pub fn gaussian_operator_ao_pair_value_and_grad(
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
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    if is_sp(l1, l2) {
        gaussian_operator_ao_pair_sp_value_and_grad(
            l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, cent_c, alpha_op,
        )
    } else {
        gaussian_operator_ao_pair_recursion_value_and_grad(
            l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, cent_c, alpha_op,
        )
    }
}

fn gaussian_operator_ao_pair_sp(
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
    let (val, _, _, _) = gaussian_operator_ao_pair_sp_value_and_grad(
        l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, cent_c, alpha_op,
    );
    val
}

fn gaussian_operator_ao_pair_sp_value_and_grad(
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
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    let mut sum = 0.0;
    let mut dA = [0.0f64; 3];
    let mut dB = [0.0f64; 3];
    let mut dC = [0.0f64; 3];

    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        let alpha = expon1[i];
        let n1 = normalize_prim_gau(alpha, l1);
        for j in 0..ncrt_2 {
            let beta = expon2[j];
            let n2 = normalize_prim_gau(beta, l2);
            let w = n1 * n2 * coeff_1[i] * coeff_2[j];

            let (v_prim, dA_prim, dB_prim, dC_prim) = gaussian_operator_prim_sp_value_and_grad(
                l1, l2, alpha, beta, cent1, cent2, cent_c, alpha_op,
            );
            sum += w * v_prim;
            for k in 0..3 {
                dA[k] += w * dA_prim[k];
                dB[k] += w * dB_prim[k];
                dC[k] += w * dC_prim[k];
            }
        }
    }

    (sum, dA, dB, dC)
}

fn gaussian_operator_ao_pair_recursion(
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
    let (val, _, _, _) = gaussian_operator_ao_pair_recursion_value_and_grad(
        l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, cent_c, alpha_op,
    );
    val
}

fn gaussian_operator_ao_pair_recursion_value_and_grad(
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
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    let mut sum = 0.0;
    let mut dA = [0.0f64; 3];
    let mut dB = [0.0f64; 3];
    let mut dC = [0.0f64; 3];

    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        let alpha = expon1[i];
        let n1 = normalize_prim_gau(alpha, l1);
        for j in 0..ncrt_2 {
            let beta = expon2[j];
            let n2 = normalize_prim_gau(beta, l2);
            let w = n1 * n2 * coeff_1[i] * coeff_2[j];

            let (v_prim, dA_prim, dB_prim, dC_prim) = gaussian_operator_prim_value_and_grad(
                l1, l2, alpha, beta, cent1, cent2, cent_c, alpha_op,
            );
            sum += w * v_prim;
            for k in 0..3 {
                dA[k] += w * dA_prim[k];
                dB[k] += w * dB_prim[k];
                dC[k] += w * dC_prim[k];
            }
        }
    }

    (sum, dA, dB, dC)
}

fn gaussian_operator_prim_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    alpha_op: f64,
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    let p = alpha + beta;
    let mu = alpha * beta / p;

    let ax = cent1[0];
    let ay = cent1[1];
    let az = cent1[2];
    let bx = cent2[0];
    let by = cent2[1];
    let bz = cent2[2];
    let cx = cent_c[0];
    let cy = cent_c[1];
    let cz = cent_c[2];

    let px = (alpha * ax + beta * bx) / p;
    let py = (alpha * ay + beta * by) / p;
    let pz = (alpha * az + beta * bz) / p;

    let dx = ax - bx;
    let dy = ay - by;
    let dz = az - bz;
    let kab = (-mu * (dx * dx + dy * dy + dz * dz)).exp();

    let p_prime = p + alpha_op;
    let lambda = p * alpha_op / p_prime;

    let pcx = px - cx;
    let pcy = py - cy;
    let pcz = pz - cz;
    let pc2 = pcx * pcx + pcy * pcy + pcz * pcz;

    let prefac = (PI / p_prime).powf(1.5) * (-lambda * pc2).exp();

    let lx = (l1[0] + l2[0]).max(0) as usize;
    let ly = (l1[1] + l2[1]).max(0) as usize;
    let lz = (l1[2] + l2[2]).max(0) as usize;

    let dP_dA = alpha / p;
    let dP_dB = beta / p;

    let (ex, dex_dA, dex_dB) =
        power_coeffs_axis_with_derivs(l1[0], l2[0], px, ax, bx, dP_dA, dP_dB);
    let (ey, dey_dA, dey_dB) =
        power_coeffs_axis_with_derivs(l1[1], l2[1], py, ay, by, dP_dA, dP_dB);
    let (ez, dez_dA, dez_dB) =
        power_coeffs_axis_with_derivs(l1[2], l2[2], pz, az, bz, dP_dA, dP_dB);

    let delta_x = -(alpha_op / p_prime) * pcx;
    let delta_y = -(alpha_op / p_prime) * pcy;
    let delta_z = -(alpha_op / p_prime) * pcz;

    let ddelta_dA = -(alpha_op / p_prime) * dP_dA;
    let ddelta_dB = -(alpha_op / p_prime) * dP_dB;
    let ddelta_dC = alpha_op / p_prime;

    let (hx, dhx_dA, dhx_dB, dhx_dC) =
        hermite_h_axis_with_derivs(lx, delta_x, p_prime, ddelta_dA, ddelta_dB, ddelta_dC);
    let (hy, dhy_dA, dhy_dB, dhy_dC) =
        hermite_h_axis_with_derivs(ly, delta_y, p_prime, ddelta_dA, ddelta_dB, ddelta_dC);
    let (hz, dhz_dA, dhz_dB, dhz_dC) =
        hermite_h_axis_with_derivs(lz, delta_z, p_prime, ddelta_dA, ddelta_dB, ddelta_dC);

    let mut sum = 0.0;
    let mut dsum_a = [0.0f64; 3];
    let mut dsum_b = [0.0f64; 3];
    let mut dsum_c = [0.0f64; 3];

    for tx in 0..=lx {
        let ex_t = ex[tx];
        for ty in 0..=ly {
            let ey_u = ey[ty];
            for tz in 0..=lz {
                let ez_v = ez[tz];
                let h = hx[tx] * hy[ty] * hz[tz];
                let eprod = ex_t * ey_u * ez_v;
                sum += eprod * h;

                dsum_a[0] += dex_dA[tx] * ey_u * ez_v * h + eprod * dhx_dA[tx] * hy[ty] * hz[tz];
                dsum_a[1] += ex_t * dey_dA[ty] * ez_v * h + eprod * hx[tx] * dhy_dA[ty] * hz[tz];
                dsum_a[2] += ex_t * ey_u * dez_dA[tz] * h + eprod * hx[tx] * hy[ty] * dhz_dA[tz];

                dsum_b[0] += dex_dB[tx] * ey_u * ez_v * h + eprod * dhx_dB[tx] * hy[ty] * hz[tz];
                dsum_b[1] += ex_t * dey_dB[ty] * ez_v * h + eprod * hx[tx] * dhy_dB[ty] * hz[tz];
                dsum_b[2] += ex_t * ey_u * dez_dB[tz] * h + eprod * hx[tx] * hy[ty] * dhz_dB[tz];

                dsum_c[0] += eprod * dhx_dC[tx] * hy[ty] * hz[tz];
                dsum_c[1] += eprod * hx[tx] * dhy_dC[ty] * hz[tz];
                dsum_c[2] += eprod * hx[tx] * hy[ty] * dhz_dC[tz];
            }
        }
    }

    let dK_dA = [
        -2.0 * mu * (ax - bx) * kab,
        -2.0 * mu * (ay - by) * kab,
        -2.0 * mu * (az - bz) * kab,
    ];
    let dK_dB = [
        2.0 * mu * (ax - bx) * kab,
        2.0 * mu * (ay - by) * kab,
        2.0 * mu * (az - bz) * kab,
    ];

    let dPrefac_dA = [
        prefac * (-2.0 * lambda * pcx) * dP_dA,
        prefac * (-2.0 * lambda * pcy) * dP_dA,
        prefac * (-2.0 * lambda * pcz) * dP_dA,
    ];
    let dPrefac_dB = [
        prefac * (-2.0 * lambda * pcx) * dP_dB,
        prefac * (-2.0 * lambda * pcy) * dP_dB,
        prefac * (-2.0 * lambda * pcz) * dP_dB,
    ];
    let dPrefac_dC = [
        prefac * (2.0 * lambda * pcx),
        prefac * (2.0 * lambda * pcy),
        prefac * (2.0 * lambda * pcz),
    ];

    let val = kab * prefac * sum;
    let dA = [
        dK_dA[0] * prefac * sum + kab * dPrefac_dA[0] * sum + kab * prefac * dsum_a[0],
        dK_dA[1] * prefac * sum + kab * dPrefac_dA[1] * sum + kab * prefac * dsum_a[1],
        dK_dA[2] * prefac * sum + kab * dPrefac_dA[2] * sum + kab * prefac * dsum_a[2],
    ];
    let dB = [
        dK_dB[0] * prefac * sum + kab * dPrefac_dB[0] * sum + kab * prefac * dsum_b[0],
        dK_dB[1] * prefac * sum + kab * dPrefac_dB[1] * sum + kab * prefac * dsum_b[1],
        dK_dB[2] * prefac * sum + kab * dPrefac_dB[2] * sum + kab * prefac * dsum_b[2],
    ];
    let dC = [
        kab * dPrefac_dC[0] * sum + kab * prefac * dsum_c[0],
        kab * dPrefac_dC[1] * sum + kab * prefac * dsum_c[1],
        kab * dPrefac_dC[2] * sum + kab * prefac * dsum_c[2],
    ];

    (val, dA, dB, dC)
}

fn gaussian_operator_prim_sp_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    alpha_op: f64,
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    let p = alpha + beta;
    let mu = alpha * beta / p;

    let ax = cent1[0];
    let ay = cent1[1];
    let az = cent1[2];
    let bx = cent2[0];
    let by = cent2[1];
    let bz = cent2[2];
    let cx = cent_c[0];
    let cy = cent_c[1];
    let cz = cent_c[2];

    let px = (alpha * ax + beta * bx) / p;
    let py = (alpha * ay + beta * by) / p;
    let pz = (alpha * az + beta * bz) / p;

    let dx = ax - bx;
    let dy = ay - by;
    let dz = az - bz;
    let kab = (-mu * (dx * dx + dy * dy + dz * dz)).exp();

    let p_prime = p + alpha_op;
    let lambda = p * alpha_op / p_prime;

    let pxp = (p * px + alpha_op * cx) / p_prime;
    let pyp = (p * py + alpha_op * cy) / p_prime;
    let pzp = (p * pz + alpha_op * cz) / p_prime;

    let (ix, dix_dA, dix_dB, dix_dC) = one_dim_sp_value_and_grad(
        l1[0], l2[0], px, ax, bx, cx, pxp, p_prime, lambda, alpha, beta, p, alpha_op,
    );
    let (iy, diy_dA, diy_dB, diy_dC) = one_dim_sp_value_and_grad(
        l1[1], l2[1], py, ay, by, cy, pyp, p_prime, lambda, alpha, beta, p, alpha_op,
    );
    let (iz, diz_dA, diz_dB, diz_dC) = one_dim_sp_value_and_grad(
        l1[2], l2[2], pz, az, bz, cz, pzp, p_prime, lambda, alpha, beta, p, alpha_op,
    );

    let val = kab * ix * iy * iz;

    let dK_dA = [
        -2.0 * mu * (ax - bx) * kab,
        -2.0 * mu * (ay - by) * kab,
        -2.0 * mu * (az - bz) * kab,
    ];
    let dK_dB = [
        2.0 * mu * (ax - bx) * kab,
        2.0 * mu * (ay - by) * kab,
        2.0 * mu * (az - bz) * kab,
    ];

    let dA = [
        dK_dA[0] * ix * iy * iz + kab * dix_dA * iy * iz,
        dK_dA[1] * ix * iy * iz + kab * ix * diy_dA * iz,
        dK_dA[2] * ix * iy * iz + kab * ix * iy * diz_dA,
    ];
    let dB = [
        dK_dB[0] * ix * iy * iz + kab * dix_dB * iy * iz,
        dK_dB[1] * ix * iy * iz + kab * ix * diy_dB * iz,
        dK_dB[2] * ix * iy * iz + kab * ix * iy * diz_dB,
    ];
    let dC = [
        kab * dix_dC * iy * iz,
        kab * ix * diy_dC * iz,
        kab * ix * iy * diz_dC,
    ];

    (val, dA, dB, dC)
}

fn one_dim_sp_value_and_grad(
    la: isize,
    lb: isize,
    px: f64,
    ax: f64,
    bx: f64,
    cx: f64,
    pxp: f64,
    p_prime: f64,
    lambda: f64,
    alpha: f64,
    beta: f64,
    p: f64,
    alpha_op: f64,
) -> (f64, f64, f64, f64) {
    let delta = pxp - px;
    let s0 = (PI / p_prime).sqrt() * (-lambda * (px - cx).powi(2)).exp();
    let q0 = s0;
    let q1 = delta * s0;
    let q2 = (delta * delta + 1.0 / (2.0 * p_prime)) * s0;

    let dP_dA = alpha / p;
    let dP_dB = beta / p;
    let dS0_dP = -2.0 * lambda * (px - cx) * s0;
    let dS0_dC = 2.0 * lambda * (px - cx) * s0;
    let dDelta_dP = -alpha_op / p_prime;
    let dDelta_dC = alpha_op / p_prime;

    let dS0_dA = dS0_dP * dP_dA;
    let dS0_dB = dS0_dP * dP_dB;
    let dDelta_dA = dDelta_dP * dP_dA;
    let dDelta_dB = dDelta_dP * dP_dB;
    let dq0_dA = dS0_dA;
    let dq0_dB = dS0_dB;
    let dq0_dC = dS0_dC;

    let dq1_dA = dDelta_dA * s0 + delta * dS0_dA;
    let dq1_dB = dDelta_dB * s0 + delta * dS0_dB;
    let dq1_dC = dDelta_dC * s0 + delta * dS0_dC;

    let dq2_dA = (2.0 * delta * dDelta_dA) * s0 + (delta * delta + 1.0 / (2.0 * p_prime)) * dS0_dA;
    let dq2_dB = (2.0 * delta * dDelta_dB) * s0 + (delta * delta + 1.0 / (2.0 * p_prime)) * dS0_dB;
    let dq2_dC = (2.0 * delta * dDelta_dC) * s0 + (delta * delta + 1.0 / (2.0 * p_prime)) * dS0_dC;

    let pa = px - ax;
    let pb = px - bx;
    let dpa_dA = dP_dA - 1.0;
    let dpa_dB = dP_dB;
    let dpb_dA = dP_dA;
    let dpb_dB = dP_dB - 1.0;

    match (la, lb) {
        (0, 0) => (q0, dq0_dA, dq0_dB, dq0_dC),
        (1, 0) => {
            let val = q1 + pa * q0;
            let dA = dq1_dA + dpa_dA * q0 + pa * dq0_dA;
            let dB = dq1_dB + dpa_dB * q0 + pa * dq0_dB;
            let dC = dq1_dC + pa * dq0_dC;
            (val, dA, dB, dC)
        }
        (0, 1) => {
            let val = q1 + pb * q0;
            let dA = dq1_dA + dpb_dA * q0 + pb * dq0_dA;
            let dB = dq1_dB + dpb_dB * q0 + pb * dq0_dB;
            let dC = dq1_dC + pb * dq0_dC;
            (val, dA, dB, dC)
        }
        (1, 1) => {
            let val = q2 + (pa + pb) * q1 + (pa * pb) * q0;
            let dA = dq2_dA
                + (dpa_dA + dpb_dA) * q1
                + (pa + pb) * dq1_dA
                + (dpa_dA * pb + pa * dpb_dA) * q0
                + (pa * pb) * dq0_dA;
            let dB = dq2_dB
                + (dpa_dB + dpb_dB) * q1
                + (pa + pb) * dq1_dB
                + (dpa_dB * pb + pa * dpb_dB) * q0
                + (pa * pb) * dq0_dB;
            let dC = dq2_dC + (pa + pb) * dq1_dC + (pa * pb) * dq0_dC;
            (val, dA, dB, dC)
        }
        _ => (0.0, 0.0, 0.0, 0.0),
    }
}

fn hermite_h_axis_with_derivs(
    lmax: usize,
    delta: f64,
    p_prime: f64,
    ddelta_dA: f64,
    ddelta_dB: f64,
    ddelta_dC: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut h = vec![0.0f64; lmax + 1];
    let mut dA = vec![0.0f64; lmax + 1];
    let mut dB = vec![0.0f64; lmax + 1];
    let mut dC = vec![0.0f64; lmax + 1];

    h[0] = 1.0;
    if lmax >= 1 {
        h[1] = delta;
        dA[1] = ddelta_dA;
        dB[1] = ddelta_dB;
        dC[1] = ddelta_dC;
    }
    for t in 1..lmax {
        let t_f = t as f64;
        h[t + 1] = delta * h[t] + (t_f / (2.0 * p_prime)) * h[t - 1];
        dA[t + 1] = ddelta_dA * h[t] + delta * dA[t] + (t_f / (2.0 * p_prime)) * dA[t - 1];
        dB[t + 1] = ddelta_dB * h[t] + delta * dB[t] + (t_f / (2.0 * p_prime)) * dB[t - 1];
        dC[t + 1] = ddelta_dC * h[t] + delta * dC[t] + (t_f / (2.0 * p_prime)) * dC[t - 1];
    }
    (h, dA, dB, dC)
}

fn power_coeffs_axis_with_derivs(
    l1: isize,
    l2: isize,
    px: f64,
    ax: f64,
    bx: f64,
    dP_dA: f64,
    dP_dB: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let l1u = l1.max(0) as usize;
    let l2u = l2.max(0) as usize;
    let ltot = l1u + l2u;
    let mut out = vec![0.0f64; ltot + 1];
    let mut dA = vec![0.0f64; ltot + 1];
    let mut dB = vec![0.0f64; ltot + 1];
    out[0] = 1.0;

    let mut current = out.clone();
    let mut current_dA = dA.clone();
    let mut current_dB = dB.clone();

    let dpa_dA = dP_dA - 1.0;
    let dpa_dB = dP_dB;
    let dpb_dA = dP_dA;
    let dpb_dB = dP_dB - 1.0;

    for _ in 0..l1u {
        let mut next = vec![0.0f64; ltot + 1];
        let mut next_dA = vec![0.0f64; ltot + 1];
        let mut next_dB = vec![0.0f64; ltot + 1];
        for t in 0..=ltot {
            let base = current[t];
            if base == 0.0 && current_dA[t] == 0.0 && current_dB[t] == 0.0 {
                continue;
            }
            next[t] += (px - ax) * base;
            next_dA[t] += dpa_dA * base + (px - ax) * current_dA[t];
            next_dB[t] += dpa_dB * base + (px - ax) * current_dB[t];
            if t + 1 <= ltot {
                next[t + 1] += base;
                next_dA[t + 1] += current_dA[t];
                next_dB[t + 1] += current_dB[t];
            }
        }
        current = next;
        current_dA = next_dA;
        current_dB = next_dB;
    }
    for _ in 0..l2u {
        let mut next = vec![0.0f64; ltot + 1];
        let mut next_dA = vec![0.0f64; ltot + 1];
        let mut next_dB = vec![0.0f64; ltot + 1];
        for t in 0..=ltot {
            let base = current[t];
            if base == 0.0 && current_dA[t] == 0.0 && current_dB[t] == 0.0 {
                continue;
            }
            next[t] += (px - bx) * base;
            next_dA[t] += dpb_dA * base + (px - bx) * current_dA[t];
            next_dB[t] += dpb_dB * base + (px - bx) * current_dB[t];
            if t + 1 <= ltot {
                next[t + 1] += base;
                next_dA[t + 1] += current_dA[t];
                next_dB[t + 1] += current_dB[t];
            }
        }
        current = next;
        current_dA = next_dA;
        current_dB = next_dB;
    }

    (current, current_dA, current_dB)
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
