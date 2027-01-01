// integrals/kinetic.rs
//! Contracted AO kinetic energy integrals, using primitive Obara–Saika formulas

use crate::integrals::kinetic_primitive_obarasaika::{
    kinetic_prim_gau_obara_saika, kinetic_prim_gau_obara_saika_sym,
};
use crate::numeric::factorials::nsemifac;
const PI: f64 = std::f64::consts::PI;

/// Contracted kinetic integral (acts on ket). Mirrors `overlap_ao_pair` style.
pub fn kinetic_ao_pair(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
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

            let t_prim = kinetic_prim_gau_obara_saika(l1, l2, alpha, beta, cent1, cent2);
            sum += n1 * n2 * coeff_1[i] * coeff_2[j] * t_prim;
        }
    }
    sum
}

/// Symmetrized contracted kinetic integral = 0.5*(act on ket + act on bra).
pub fn kinetic_ao_pair_sym(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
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

            let t_prim = kinetic_prim_gau_obara_saika_sym(l1, l2, alpha, beta, cent1, cent2);
            sum += n1 * n2 * coeff_1[i] * coeff_2[j] * t_prim;
        }
    }
    sum
}

#[inline(always)]
fn normalize_prim_gau(expo: f64, l: &[isize; 3]) -> f64 {
    let dum = (2.0 * expo / PI).sqrt();
    let prefac = dum * dum * dum;

    let nom = (4.0 * expo).powi((l[0] + l[1] + l[2]) as i32);
    let denom = (nsemifac(2 * l[0] - 1) * nsemifac(2 * l[1] - 1) * nsemifac(2 * l[2] - 1)) as f64;

    (prefac * nom / denom).sqrt()
}
