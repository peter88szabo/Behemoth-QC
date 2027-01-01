//! Primitive ordinary electron-nuclear attraction integrals and derivatives.
//!
//! The ordinary Coulomb operator is the infinite-range limit of the existing
//! erf-softened attraction operator. The shared recurrence evaluates the
//! integral and all three centre derivatives in one pass. Using the exact
//! limit keeps this implementation consistent with the existing Boys-function
//! and Hermite-recursion machinery.

use crate::integrals::nuclear_attraction_erf_primitive_and_grad::nuclear_attraction_erf_ao_pair_value_and_grad;

/// Evaluates an unnormalized primitive attraction integral and its derivatives.
///
/// The returned derivatives are ordered as the bra Gaussian centre A, the ket
/// Gaussian centre B, and the attracting nuclear centre C. The nuclear charge
/// and the electronic minus sign are included in both the value and gradients.
#[inline]
pub fn nuclear_prim_gau_obara_saika_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_nuc: &[f64; 3],
    znuc: f64,
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    debug_assert!(alpha > 0.0 && beta > 0.0);

    // In the limit beta_c tends to infinity, erf(beta_c r) divided by r
    // becomes the ordinary Coulomb operator 1/r at every nonzero distance.
    // The generalized primitive recurrence handles this limit analytically.
    let (value, da, db, dc) = nuclear_attraction_erf_ao_pair_value_and_grad(
        l1,
        l2,
        alpha,
        beta,
        cent1,
        cent2,
        cent_nuc,
        f64::INFINITY,
    );

    let scale = -znuc;
    (
        scale * value,
        [scale * da[0], scale * da[1], scale * da[2]],
        [scale * db[0], scale * db[1], scale * db[2]],
        [scale * dc[0], scale * dc[1], scale * dc[2]],
    )
}

#[cfg(test)]
mod tests {
    use super::nuclear_prim_gau_obara_saika_value_and_grad;
    use crate::integrals::nuclear_primitive_obarasaika::nuclear_prim_gau_obara_saika;

    fn assert_close(got: f64, expected: f64, label: &str) {
        let tolerance = 2.0e-7 * expected.abs().max(1.0);
        assert!(
            (got - expected).abs() <= tolerance,
            "{label}: analytical {got:.12e}, finite difference {expected:.12e}"
        );
    }

    #[test]
    fn value_matches_existing_ordinary_attraction_kernel() {
        let a = [0.13, -0.27, 0.34];
        let b = [0.82, 0.41, -0.16];
        let c = [-0.31, 0.22, 0.57];
        let cases = [
            ([0, 0, 0], [0, 0, 0]),
            ([1, 0, 0], [0, 1, 0]),
            ([2, 0, 1], [1, 1, 0]),
        ];

        for (l1, l2) in cases {
            let (value, _, _, _) =
                nuclear_prim_gau_obara_saika_value_and_grad(&l1, &l2, 0.73, 1.09, &a, &b, &c, 6.0);
            let reference = nuclear_prim_gau_obara_saika(&l1, &l2, 0.73, 1.09, &a, &b, &c, 6.0);
            assert_close(value, reference, "primitive value");
        }
    }

    #[test]
    fn all_primitive_centre_derivatives_match_finite_differences() {
        let l1 = [2, 0, 1];
        let l2 = [1, 1, 0];
        let alpha = 0.73;
        let beta = 1.09;
        let a = [0.13, -0.27, 0.34];
        let b = [0.82, 0.41, -0.16];
        let c = [-0.31, 0.22, 0.57];
        let charge = 6.0;
        let step = 1.0e-5;

        let (_, da, db, dc) =
            nuclear_prim_gau_obara_saika_value_and_grad(&l1, &l2, alpha, beta, &a, &b, &c, charge);

        for axis in 0..3 {
            let mut plus = a;
            let mut minus = a;
            plus[axis] += step;
            minus[axis] -= step;
            let ep = nuclear_prim_gau_obara_saika(&l1, &l2, alpha, beta, &plus, &b, &c, charge);
            let em = nuclear_prim_gau_obara_saika(&l1, &l2, alpha, beta, &minus, &b, &c, charge);
            assert_close(da[axis], (ep - em) / (2.0 * step), "bra derivative");

            let mut plus = b;
            let mut minus = b;
            plus[axis] += step;
            minus[axis] -= step;
            let ep = nuclear_prim_gau_obara_saika(&l1, &l2, alpha, beta, &a, &plus, &c, charge);
            let em = nuclear_prim_gau_obara_saika(&l1, &l2, alpha, beta, &a, &minus, &c, charge);
            assert_close(db[axis], (ep - em) / (2.0 * step), "ket derivative");

            let mut plus = c;
            let mut minus = c;
            plus[axis] += step;
            minus[axis] -= step;
            let ep = nuclear_prim_gau_obara_saika(&l1, &l2, alpha, beta, &a, &b, &plus, charge);
            let em = nuclear_prim_gau_obara_saika(&l1, &l2, alpha, beta, &a, &b, &minus, charge);
            assert_close(dc[axis], (ep - em) / (2.0 * step), "nuclear derivative");

            assert!(
                (da[axis] + db[axis] + dc[axis]).abs() < 2.0e-12,
                "translation sum failed on axis {axis}"
            );
        }
    }
}
