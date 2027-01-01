//! Primitive kinetic energy integrals with analytic gradients.
//!
//! The kinetic operator is evaluated through the same shifted-overlap identity
//! used by `kinetic_primitive_obarasaika`, but each shifted overlap is evaluated
//! together with its center derivatives.

use crate::integrals::overlap_and_grad_primitive_hybride_obarasaika::overlap_prim_gau_obara_saika_hybrid_value_and_grad;

/// Primitive kinetic integral, acting on the ket, plus derivatives with respect
/// to the bra center A and ket center B.
pub fn kinetic_prim_gau_obara_saika_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    a: &[f64; 3],
    b: &[f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    kinetic_on_ket_value_and_grad(l1, l2, alpha, beta, a, b)
}

/// Symmetrized primitive kinetic integral plus center derivatives.
pub fn kinetic_prim_gau_obara_saika_sym_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    a: &[f64; 3],
    b: &[f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    let (t_ket, da_ket, db_ket) = kinetic_on_ket_value_and_grad(l1, l2, alpha, beta, a, b);
    let (t_bra, da_bra, db_bra) = kinetic_on_bra_value_and_grad(l1, l2, alpha, beta, a, b);

    (
        0.5 * (t_ket + t_bra),
        [
            0.5 * (da_ket[0] + da_bra[0]),
            0.5 * (da_ket[1] + da_bra[1]),
            0.5 * (da_ket[2] + da_bra[2]),
        ],
        [
            0.5 * (db_ket[0] + db_bra[0]),
            0.5 * (db_ket[1] + db_bra[1]),
            0.5 * (db_ket[2] + db_bra[2]),
        ],
    )
}

fn kinetic_on_ket_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    a: &[f64; 3],
    b: &[f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    let mut acc = KineticAccum::default();
    let l2sum = (l2[0] + l2[1] + l2[2]) as f64;

    acc.add_overlap(beta * (2.0 * l2sum + 3.0), l1, l2, alpha, beta, a, b);

    for axis in 0..3 {
        let mut lp = *l2;
        lp[axis] += 2;
        acc.add_overlap(-2.0 * beta * beta, l1, &lp, alpha, beta, a, b);
    }

    for axis in 0..3 {
        if l2[axis] >= 2 {
            let ld = l2[axis] as f64;
            let mut lm = *l2;
            lm[axis] -= 2;
            acc.add_overlap(-0.5 * ld * (ld - 1.0), l1, &lm, alpha, beta, a, b);
        }
    }

    acc.finish()
}

fn kinetic_on_bra_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    a: &[f64; 3],
    b: &[f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    let mut acc = KineticAccum::default();
    let l1sum = (l1[0] + l1[1] + l1[2]) as f64;

    acc.add_overlap(alpha * (2.0 * l1sum + 3.0), l1, l2, alpha, beta, a, b);

    for axis in 0..3 {
        let mut lp = *l1;
        lp[axis] += 2;
        acc.add_overlap(-2.0 * alpha * alpha, &lp, l2, alpha, beta, a, b);
    }

    for axis in 0..3 {
        if l1[axis] >= 2 {
            let ld = l1[axis] as f64;
            let mut lm = *l1;
            lm[axis] -= 2;
            acc.add_overlap(-0.5 * ld * (ld - 1.0), &lm, l2, alpha, beta, a, b);
        }
    }

    acc.finish()
}

#[derive(Default)]
struct KineticAccum {
    value: f64,
    da: [f64; 3],
    db: [f64; 3],
}

impl KineticAccum {
    fn add_overlap(
        &mut self,
        scale: f64,
        l1: &[isize; 3],
        l2: &[isize; 3],
        alpha: f64,
        beta: f64,
        a: &[f64; 3],
        b: &[f64; 3],
    ) {
        let (s, da, db) =
            overlap_prim_gau_obara_saika_hybrid_value_and_grad(l1, l2, alpha, beta, a, b);
        self.value += scale * s;
        for k in 0..3 {
            self.da[k] += scale * da[k];
            self.db[k] += scale * db[k];
        }
    }

    fn finish(self) -> (f64, [f64; 3], [f64; 3]) {
        (self.value, self.da, self.db)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        kinetic_prim_gau_obara_saika_sym_value_and_grad,
        kinetic_prim_gau_obara_saika_value_and_grad,
    };
    use crate::integrals::kinetic_primitive_obarasaika::{
        kinetic_prim_gau_obara_saika, kinetic_prim_gau_obara_saika_sym,
    };

    #[test]
    fn primitive_value_matches_existing_kinetic() {
        let a = [0.1, -0.2, 0.3];
        let b = [0.8, 0.4, -0.1];
        let cases = [
            ([0, 0, 0], [0, 0, 0]),
            ([1, 0, 0], [0, 1, 0]),
            ([2, 0, 1], [1, 1, 0]),
        ];

        for (l1, l2) in cases {
            let (t, _, _) = kinetic_prim_gau_obara_saika_value_and_grad(&l1, &l2, 0.7, 0.9, &a, &b);
            let t_ref = kinetic_prim_gau_obara_saika(&l1, &l2, 0.7, 0.9, &a, &b);
            assert!((t - t_ref).abs() < 1e-12);

            let (ts, _, _) =
                kinetic_prim_gau_obara_saika_sym_value_and_grad(&l1, &l2, 0.7, 0.9, &a, &b);
            let ts_ref = kinetic_prim_gau_obara_saika_sym(&l1, &l2, 0.7, 0.9, &a, &b);
            assert!((ts - ts_ref).abs() < 1e-12);
        }
    }

    #[test]
    fn primitive_sym_gradient_matches_finite_difference() {
        let l1 = [1, 0, 0];
        let l2 = [0, 1, 0];
        let alpha = 0.8;
        let beta = 0.6;
        let a = [0.2, -0.1, 0.4];
        let b = [0.9, 0.3, -0.2];
        let h = 1.0e-5;

        let (_, da, db) =
            kinetic_prim_gau_obara_saika_sym_value_and_grad(&l1, &l2, alpha, beta, &a, &b);

        for k in 0..3 {
            let mut ap = a;
            let mut am = a;
            ap[k] += h;
            am[k] -= h;
            let ep = kinetic_prim_gau_obara_saika_sym(&l1, &l2, alpha, beta, &ap, &b);
            let em = kinetic_prim_gau_obara_saika_sym(&l1, &l2, alpha, beta, &am, &b);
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
            let ep = kinetic_prim_gau_obara_saika_sym(&l1, &l2, alpha, beta, &a, &bp);
            let em = kinetic_prim_gau_obara_saika_sym(&l1, &l2, alpha, beta, &a, &bm);
            let fd = (ep - em) / (2.0 * h);
            assert!(
                (db[k] - fd).abs() < 1e-7,
                "B component {k}: {} vs {fd}",
                db[k]
            );
        }
    }
}
