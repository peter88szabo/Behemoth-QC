//! Contracted ordinary electron-nuclear attraction integrals.
//!
//! The contraction layer applies Cartesian primitive normalization around the
//! Obara-Saika primitive evaluator and can sum the attraction over many nuclei.

use crate::integrals::nuclear_primitive_obarasaika::{
    nuclear_prim_gau_obara_saika, PreparedNuclearPrimitive,
};
use crate::numeric::factorials::nsemifac;

const PI: f64 = std::f64::consts::PI;

/// Contracted AO nuclear attraction integral for a **single nucleus**.
pub fn nuclear_ao_pair_single_nucleus(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_nuc: &[f64; 3],
    znuc: f64,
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
                nuclear_prim_gau_obara_saika(l1, l2, alpha, beta, cent1, cent2, cent_nuc, znuc);

            sum += n1 * n2 * coeff_1[i] * coeff_2[j] * v_prim;
        }
    }

    sum
}

/// Contracted AO nuclear attraction integral for many nuclei.
/// nuclei is a slice of (center, charge) tuples.
pub fn nuclear_ao_pair(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    centers: &[[f64; 3]],
    charges: &[f64],
) -> f64 {
    if centers.is_empty() || charges.is_empty() {
        return 0.0;
    }
    // Preserve nucleus-outer and primitive-pair-inner accumulation order, but
    // prepare all nucleus-independent quantities just once for the AO pair.
    let mut primitives = Vec::with_capacity(expon1.len() * expon2.len());
    for (i, &alpha) in expon1.iter().enumerate() {
        let n1 = normalize_prim_gau(alpha, l1);
        for (j, &beta) in expon2.iter().enumerate() {
            let n2 = normalize_prim_gau(beta, l2);
            let coefficient = n1 * n2 * coeff_1[i] * coeff_2[j];
            let primitive = PreparedNuclearPrimitive::new(l1, l2, alpha, beta, cent1, cent2);
            primitives.push((coefficient, primitive));
        }
    }
    let mut total = 0.0;
    for (c, &z) in centers.iter().zip(charges.iter()) {
        let mut sum = 0.0;
        for (coefficient, primitive) in &primitives {
            sum += coefficient * primitive.evaluate(c, z);
        }
        total += sum;
    }
    total
}

#[inline(always)]
pub(super) fn normalize_prim_gau(expo: f64, l: &[isize; 3]) -> f64 {
    let dum = (2.0 * expo / PI).sqrt();
    let prefac = dum * dum * dum;

    let nom = (4.0 * expo).powi((l[0] + l[1] + l[2]) as i32);
    let denom = (nsemifac(2 * l[0] - 1) * nsemifac(2 * l[1] - 1) * nsemifac(2 * l[2] - 1)) as f64;

    (prefac * nom / denom).sqrt()
}
