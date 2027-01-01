//! Contracted AO kinetic energy integrals with analytic gradients.

use crate::integrals::kinetic_primitive_obarasaika_and_grad::{
    kinetic_prim_gau_obara_saika_sym_value_and_grad, kinetic_prim_gau_obara_saika_value_and_grad,
};
use crate::numeric::factorials::nsemifac;

const PI: f64 = std::f64::consts::PI;

/// Contracted kinetic integral, acting on the ket, with derivatives with respect
/// to the bra center A and ket center B.
pub fn kinetic_ao_pair_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    contract_kinetic(
        l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, false,
    )
}

/// Symmetrized contracted kinetic integral with derivatives.
pub fn kinetic_ao_pair_sym_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    contract_kinetic(l1, l2, expon1, expon2, coeff_1, coeff_2, cent1, cent2, true)
}

fn contract_kinetic(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expon1: &[f64],
    expon2: &[f64],
    coeff_1: &[f64],
    coeff_2: &[f64],
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    symmetrized: bool,
) -> (f64, [f64; 3], [f64; 3]) {
    let mut value = 0.0;
    let mut da = [0.0f64; 3];
    let mut db = [0.0f64; 3];

    for i in 0..expon1.len() {
        let alpha = expon1[i];
        let n1 = normalize_prim_gau(alpha, l1);
        for j in 0..expon2.len() {
            let beta = expon2[j];
            let n2 = normalize_prim_gau(beta, l2);
            let w = n1 * n2 * coeff_1[i] * coeff_2[j];

            let (t_prim, da_prim, db_prim) = if symmetrized {
                kinetic_prim_gau_obara_saika_sym_value_and_grad(l1, l2, alpha, beta, cent1, cent2)
            } else {
                kinetic_prim_gau_obara_saika_value_and_grad(l1, l2, alpha, beta, cent1, cent2)
            };

            value += w * t_prim;
            for k in 0..3 {
                da[k] += w * da_prim[k];
                db[k] += w * db_prim[k];
            }
        }
    }

    (value, da, db)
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
    use super::{kinetic_ao_pair_sym_value_and_grad, kinetic_ao_pair_value_and_grad};
    use crate::integrals::kinetic::{kinetic_ao_pair, kinetic_ao_pair_sym};

    #[test]
    fn contracted_value_matches_existing_kinetic() {
        let l1 = [1, 0, 0];
        let l2 = [0, 1, 0];
        let e1 = [0.7, 1.3];
        let e2 = [0.6, 1.1];
        let c1 = [0.8, 0.2];
        let c2 = [0.5, 0.4];
        let a = [0.2, -0.1, 0.4];
        let b = [0.9, 0.3, -0.2];

        let (t, _, _) = kinetic_ao_pair_value_and_grad(&l1, &l2, &e1, &e2, &c1, &c2, &a, &b);
        let t_ref = kinetic_ao_pair(&l1, &l2, &e1, &e2, &c1, &c2, &a, &b);
        assert!((t - t_ref).abs() < 1e-12);

        let (ts, _, _) = kinetic_ao_pair_sym_value_and_grad(&l1, &l2, &e1, &e2, &c1, &c2, &a, &b);
        let ts_ref = kinetic_ao_pair_sym(&l1, &l2, &e1, &e2, &c1, &c2, &a, &b);
        assert!((ts - ts_ref).abs() < 1e-12);
    }

    #[test]
    fn contracted_sym_gradient_matches_finite_difference() {
        let l1 = [1, 0, 0];
        let l2 = [0, 1, 0];
        let e1 = [0.7, 1.3];
        let e2 = [0.6, 1.1];
        let c1 = [0.8, 0.2];
        let c2 = [0.5, 0.4];
        let a = [0.2, -0.1, 0.4];
        let b = [0.9, 0.3, -0.2];
        let h = 1.0e-5;

        let (_, da, db) = kinetic_ao_pair_sym_value_and_grad(&l1, &l2, &e1, &e2, &c1, &c2, &a, &b);

        for k in 0..3 {
            let mut ap = a;
            let mut am = a;
            ap[k] += h;
            am[k] -= h;
            let ep = kinetic_ao_pair_sym(&l1, &l2, &e1, &e2, &c1, &c2, &ap, &b);
            let em = kinetic_ao_pair_sym(&l1, &l2, &e1, &e2, &c1, &c2, &am, &b);
            let fd = (ep - em) / (2.0 * h);
            assert!(
                (da[k] - fd).abs() < 1e-7,
                "A component {k}: {} vs {fd}",
                da[k]
            );

            let mut bp = b;
            let mut bm = b;
            bp[k] += h;
            bm[k] -= h;
            let ep = kinetic_ao_pair_sym(&l1, &l2, &e1, &e2, &c1, &c2, &a, &bp);
            let em = kinetic_ao_pair_sym(&l1, &l2, &e1, &e2, &c1, &c2, &a, &bm);
            let fd = (ep - em) / (2.0 * h);
            assert!(
                (db[k] - fd).abs() < 1e-7,
                "B component {k}: {} vs {fd}",
                db[k]
            );
        }
    }
}
