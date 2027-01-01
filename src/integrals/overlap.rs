use crate::numeric::factorials::nsemifac;

// overlap-only primitive
use crate::integrals::overlap_primitive_hybride_obarasaika::overlap_prim_gau_obara_saika_hybride;

// overlap + grad primitive
use crate::integrals::overlap_and_grad_primitive_hybride_obarasaika::overlap_prim_gau_obara_saika_hybrid_value_and_grad;

const PI: f64 = std::f64::consts::PI;

pub fn overlap_ao_pair(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
) -> f64 {
    let mut dum = 0.0;
    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        for j in 0..ncrt_2 {
            let norm_1 = normalize_prim_gau(expon1[i], l1);
            let norm_2 = normalize_prim_gau(expon2[j], l2);

            let s_prim =
                overlap_prim_gau_obara_saika_hybride(l1, l2, expon1[i], expon2[j], cent1, cent2);

            dum += norm_1 * norm_2 * coeff_1[i] * coeff_2[j] * s_prim;
        }
    }

    dum
}

/// Overlap between two contracted Cartesian Gaussians **without** applying primitive normalization.
///
/// Useful when contraction coefficients already include normalization factors.
pub fn overlap_ao_pair_no_norm(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
) -> f64 {
    let mut dum = 0.0;
    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        for j in 0..ncrt_2 {
            let s_prim =
                overlap_prim_gau_obara_saika_hybride(l1, l2, expon1[i], expon2[j], cent1, cent2);
            dum += coeff_1[i] * coeff_2[j] * s_prim;
        }
    }

    dum
}

/// Overlap + analytical gradients for two contracted Cartesian Gaussians
/// (primitive normalization included, like `overlap_ao_pair`).
///
/// Returns: (S, dS/dA (3), dS/dB (3))
pub fn overlap_ao_pair_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3], // A
    cent2: &[f64; 3], // B
) -> (f64, [f64; 3], [f64; 3]) {
    let mut s_tot = 0.0;
    let mut dA_tot = [0.0_f64; 3];
    let mut dB_tot = [0.0_f64; 3];

    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        let norm_1 = normalize_prim_gau(expon1[i], l1);
        let c1 = coeff_1[i];

        for j in 0..ncrt_2 {
            let norm_2 = normalize_prim_gau(expon2[j], l2);
            let c2 = coeff_2[j];

            let w = norm_1 * norm_2 * c1 * c2;

            let (s_prim, dA_prim, dB_prim) = overlap_prim_gau_obara_saika_hybrid_value_and_grad(
                l1, l2, expon1[i], expon2[j], cent1, cent2,
            );

            s_tot += w * s_prim;

            dA_tot[0] += w * dA_prim[0];
            dA_tot[1] += w * dA_prim[1];
            dA_tot[2] += w * dA_prim[2];

            dB_tot[0] += w * dB_prim[0];
            dB_tot[1] += w * dB_prim[1];
            dB_tot[2] += w * dB_prim[2];
        }
    }

    (s_tot, dA_tot, dB_tot)
}

/// Overlap + analytical gradients for two contracted Cartesian Gaussians
/// **without** primitive normalization (like `overlap_ao_pair_no_norm`).
///
/// Returns: (S, dS/dA (3), dS/dB (3))
pub fn overlap_ao_pair_value_and_grad_no_norm(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3], // A
    cent2: &[f64; 3], // B
) -> (f64, [f64; 3], [f64; 3]) {
    let mut s_tot = 0.0;
    let mut dA_tot = [0.0_f64; 3];
    let mut dB_tot = [0.0_f64; 3];

    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        let c1 = coeff_1[i];
        for j in 0..ncrt_2 {
            let c2 = coeff_2[j];
            let w = c1 * c2;

            let (s_prim, dA_prim, dB_prim) = overlap_prim_gau_obara_saika_hybrid_value_and_grad(
                l1, l2, expon1[i], expon2[j], cent1, cent2,
            );

            s_tot += w * s_prim;

            dA_tot[0] += w * dA_prim[0];
            dA_tot[1] += w * dA_prim[1];
            dA_tot[2] += w * dA_prim[2];

            dB_tot[0] += w * dB_prim[0];
            dB_tot[1] += w * dB_prim[1];
            dB_tot[2] += w * dB_prim[2];
        }
    }

    (s_tot, dA_tot, dB_tot)
}

/// Normalizes a primitive Gaussian function.
fn normalize_prim_gau(expo: f64, l: &[isize; 3]) -> f64 {
    let dum = (2.0 * expo / PI).sqrt();
    let prefac = dum * dum * dum;

    let nom = (4.0 * expo).powi((l[0] + l[1] + l[2]) as i32);
    let denom = (nsemifac(2 * l[0] - 1) * nsemifac(2 * l[1] - 1) * nsemifac(2 * l[2] - 1)) as f64;

    (prefac * nom / denom).sqrt()
}
