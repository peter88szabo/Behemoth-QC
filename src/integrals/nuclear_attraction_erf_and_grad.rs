//! Contracted erf-softened nuclear attraction integrals with analytic gradients.

use crate::integrals::nuclear_attraction_erf_primitive_and_grad::{
    nuclear_attraction_erf_ao_pair as nuclear_attraction_erf_ao_pair_prim,
    nuclear_attraction_erf_ao_pair_value_and_grad as nuclear_attraction_erf_ao_pair_prim_value_and_grad,
};
use crate::numeric::factorials::nsemifac;

const PI: f64 = std::f64::consts::PI;

pub fn nuclear_attraction_erf_ao_pair_contracted(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    zeff: f64,
    beta_c: f64,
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

            let v_prim = nuclear_attraction_erf_ao_pair_prim(
                l1, l2, alpha, beta, cent1, cent2, cent_c, beta_c,
            );
            sum += n1 * n2 * coeff_1[i] * coeff_2[j] * v_prim;
        }
    }

    -zeff * sum
}

pub fn nuclear_attraction_erf_ao_pair_contracted_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    zeff: f64,
    beta_c: f64,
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

            let (v_prim, dA_prim, dB_prim, dC_prim) =
                nuclear_attraction_erf_ao_pair_prim_value_and_grad(
                    l1, l2, alpha, beta, cent1, cent2, cent_c, beta_c,
                );
            sum += w * v_prim;
            for k in 0..3 {
                dA[k] += w * dA_prim[k];
                dB[k] += w * dB_prim[k];
                dC[k] += w * dC_prim[k];
            }
        }
    }

    let scale = -zeff;
    (
        scale * sum,
        [scale * dA[0], scale * dA[1], scale * dA[2]],
        [scale * dB[0], scale * dB[1], scale * dB[2]],
        [scale * dC[0], scale * dC[1], scale * dC[2]],
    )
}

#[inline(always)]
fn normalize_prim_gau(expo: f64, l: &[isize; 3]) -> f64 {
    let dum = (2.0 * expo / PI).sqrt();
    let prefac = dum * dum * dum;

    let nom = (4.0 * expo).powi((l[0] + l[1] + l[2]) as i32);
    let denom = (nsemifac(2 * l[0] - 1) * nsemifac(2 * l[1] - 1) * nsemifac(2 * l[2] - 1)) as f64;

    (prefac * nom / denom).sqrt()
}
