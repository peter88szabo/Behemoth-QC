// integrals/multipole.rs
//! Contracted AO Cartesian multipole integrals using primitive
//! McMurchie--Davidson multipole integrals.

use crate::integrals::multipole_primitive_mcmurchie::multipole_prim_gau_mcmurchie;
use crate::numeric::factorials::nsemifac;

const PI: f64 = std::f64::consts::PI;

/// Contracted Cartesian AO multipole integral with primitive normalisation.
pub fn multipole_ao_pair_mcmurchie(
    l1: &[isize; 3],
    l2: &[isize; 3],
    multipole_order: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_multipole: &[f64; 3],
) -> f64 {
    let mut sum = 0.0;
    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        let alpha: f64 = expon1[i];
        let n1 = normalize_prim_gau(alpha, l1);

        for j in 0..ncrt_2 {
            let beta: f64 = expon2[j];
            let n2 = normalize_prim_gau(beta, l2);

            let s_prim = multipole_prim_gau_mcmurchie(
                l1,
                l2,
                multipole_order,
                alpha,
                beta,
                cent1,
                cent2,
                cent_multipole,
            );

            sum += n1 * n2 * coeff_1[i] * coeff_2[j] * s_prim;
        }
    }

    sum
}

/// Contracted Cartesian AO multipole integral without primitive normalisation.
///
/// Use this when contraction coefficients already contain primitive normalisation factors.
pub fn multipole_ao_pair_mcmurchie_no_norm(
    l1: &[isize; 3],
    l2: &[isize; 3],
    multipole_order: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_multipole: &[f64; 3],
) -> f64 {
    let mut sum = 0.0;
    let ncrt_1 = expon1.len();
    let ncrt_2 = expon2.len();

    for i in 0..ncrt_1 {
        let alpha = expon1[i];
        for j in 0..ncrt_2 {
            let beta = expon2[j];
            let s_prim = multipole_prim_gau_mcmurchie(
                l1,
                l2,
                multipole_order,
                alpha,
                beta,
                cent1,
                cent2,
                cent_multipole,
            );
            sum += coeff_1[i] * coeff_2[j] * s_prim;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::overlap::overlap_ao_pair;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "actual={actual:.16e} expected={expected:.16e} diff={diff:.3e} tol={tol:.3e}"
        );
    }

    #[test]
    fn contracted_zero_order_multipole_matches_overlap() {
        let l1 = [1, 0, 0];
        let l2 = [0, 1, 0];
        let e = [0, 0, 0];
        let expon1 = [0.7, 1.3];
        let expon2 = [0.8, 1.1];
        let coeff_1 = [0.6, 0.4];
        let coeff_2 = [0.5, 0.3];
        let a: [f64; 3] = [0.1, -0.2, 0.3];
        let b: [f64; 3] = [0.4, 0.5, -0.1];
        let c: [f64; 3] = [-0.2, 0.1, 0.2];

        let multipole = multipole_ao_pair_mcmurchie(
            &l1, &l2, &e, &expon1, &expon2, &coeff_1, &coeff_2, &a, &b, &c,
        );
        let overlap = overlap_ao_pair(&l1, &l2, &expon1, &expon2, &coeff_1, &coeff_2, &a, &b);

        assert_close(multipole, overlap, 1.0e-12);
    }
}
