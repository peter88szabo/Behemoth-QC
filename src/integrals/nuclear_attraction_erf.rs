//! Contracted erf-softened nuclear attraction integrals.

use crate::integrals::nuclear_attraction_erf_primitive::{
    nuclear_attraction_erf_ao_pair as nuclear_attraction_erf_ao_pair_prim,
    nuclear_attraction_erf_ao_pair_sp,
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
    if is_sp(l1, l2) {
        return -zeff
            * nuclear_attraction_erf_ao_pair_contracted_sp(
                l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, cent_c, beta_c,
            );
    }
    -zeff
        * nuclear_attraction_erf_ao_pair_contracted_recursion(
            l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, cent_c, beta_c,
        )
}

pub fn nuclear_attraction_erf_ao_pair_contracted_sp(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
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

            let v_prim = nuclear_attraction_erf_ao_pair_sp(
                l1, l2, alpha, beta, cent1, cent2, cent_c, beta_c,
            );
            sum += n1 * n2 * coeff_1[i] * coeff_2[j] * v_prim;
        }
    }

    sum
}

pub fn nuclear_attraction_erf_ao_pair_contracted_recursion(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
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

    sum
}

pub fn nuclear_attraction_erf_ao_pair(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    centers: &[[f64; 3]],
    zeff: &[f64],
    beta: &[f64],
) -> f64 {
    let mut total = 0.0;
    for ((c, &z), &b) in centers.iter().zip(zeff.iter()).zip(beta.iter()) {
        total += nuclear_attraction_erf_ao_pair_contracted(
            l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, c, z, b,
        );
    }
    total
}

#[inline(always)]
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
