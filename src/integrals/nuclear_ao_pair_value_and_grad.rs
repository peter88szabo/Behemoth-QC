//! Contracted ordinary electron-nuclear attraction integrals and derivatives.
//!
//! Primitive normalization and contraction weights are independent of nuclear
//! coordinates. They can therefore be applied after each primitive derivative
//! evaluation with exactly the same weights used by the value-only integral.

use crate::integrals::nuclear::normalize_prim_gau;
use crate::integrals::nuclear_attraction_erf_primitive_and_grad::{
    nuclear_attraction_erf_primitive_pair_for_centers, NuclearAttractionGradientWorkspace,
};
use crate::integrals::nuclear_primitive_obarasaika_and_grad::nuclear_prim_gau_obara_saika_value_and_grad;

/// Evaluates a contracted AO-pair attraction integral for one nucleus.
///
/// The result contains the value followed by derivatives with respect to the
/// bra Gaussian centre, ket Gaussian centre, and attracting nuclear centre.
pub fn nuclear_ao_pair_single_nucleus_value_and_grad(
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
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    assert_eq!(
        expon1.len(),
        coeff_1.len(),
        "bra exponents and contraction coefficients must have equal lengths"
    );
    assert_eq!(
        expon2.len(),
        coeff_2.len(),
        "ket exponents and contraction coefficients must have equal lengths"
    );

    let mut value = 0.0;
    let mut da = [0.0; 3];
    let mut db = [0.0; 3];
    let mut dc = [0.0; 3];

    for (i, &alpha) in expon1.iter().enumerate() {
        let norm1 = normalize_prim_gau(alpha, l1);
        for (j, &beta) in expon2.iter().enumerate() {
            let norm2 = normalize_prim_gau(beta, l2);
            let weight = norm1 * norm2 * coeff_1[i] * coeff_2[j];
            let (primitive, primitive_da, primitive_db, primitive_dc) =
                nuclear_prim_gau_obara_saika_value_and_grad(
                    l1, l2, alpha, beta, cent1, cent2, cent_nuc, znuc,
                );

            value += weight * primitive;
            for axis in 0..3 {
                da[axis] += weight * primitive_da[axis];
                db[axis] += weight * primitive_db[axis];
                dc[axis] += weight * primitive_dc[axis];
            }
        }
    }

    (value, da, db, dc)
}

/// Evaluates a contracted AO-pair attraction integral for several nuclei.
///
/// The final vector contains one derivative for every nuclear operator centre,
/// in the same order as the input centres and charges. The two Gaussian-centre
/// derivatives already contain the summed contribution from every nucleus.
pub fn nuclear_ao_pair_value_and_grad(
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
) -> (f64, [f64; 3], [f64; 3], Vec<[f64; 3]>) {
    assert_eq!(
        centers.len(),
        charges.len(),
        "nuclear centres and charges must have equal lengths"
    );
    assert_eq!(
        expon1.len(),
        coeff_1.len(),
        "bra exponents and contraction coefficients must have equal lengths"
    );
    assert_eq!(
        expon2.len(),
        coeff_2.len(),
        "ket exponents and contraction coefficients must have equal lengths"
    );

    let mut value = 0.0;
    let mut derivative_a = [0.0; 3];
    let mut derivative_b = [0.0; 3];
    let mut nuclear_derivatives = vec![[0.0; 3]; centers.len()];
    let mut workspace = NuclearAttractionGradientWorkspace::default();

    // Gaussian-pair quantities are prepared once per primitive pair. All
    // nuclei then reuse the same Hermite coefficients and allocated storage.
    for (i, &alpha) in expon1.iter().enumerate() {
        let normalization_a = normalize_prim_gau(alpha, l1);
        for (j, &beta) in expon2.iter().enumerate() {
            let normalization_b = normalize_prim_gau(beta, l2);
            let contraction_weight = normalization_a * normalization_b * coeff_1[i] * coeff_2[j];

            nuclear_attraction_erf_primitive_pair_for_centers(
                l1,
                l2,
                alpha,
                beta,
                cent1,
                cent2,
                centers,
                f64::INFINITY,
                &mut workspace,
                |nucleus, (primitive, primitive_a, primitive_b, primitive_c)| {
                    let weight = -charges[nucleus] * contraction_weight;
                    value += weight * primitive;
                    for axis in 0..3 {
                        derivative_a[axis] += weight * primitive_a[axis];
                        derivative_b[axis] += weight * primitive_b[axis];
                        nuclear_derivatives[nucleus][axis] += weight * primitive_c[axis];
                    }
                },
            );
        }
    }

    (value, derivative_a, derivative_b, nuclear_derivatives)
}

#[cfg(test)]
mod tests {
    use super::{nuclear_ao_pair_single_nucleus_value_and_grad, nuclear_ao_pair_value_and_grad};
    use crate::integrals::nuclear::{nuclear_ao_pair, nuclear_ao_pair_single_nucleus};

    const L1: [isize; 3] = [1, 0, 1];
    const L2: [isize; 3] = [0, 2, 0];
    const EXPON1: [f64; 2] = [0.71, 1.34];
    const EXPON2: [f64; 2] = [0.58, 1.16];
    const COEFF1: [f64; 2] = [0.73, 0.29];
    const COEFF2: [f64; 2] = [0.61, 0.37];
    const A: [f64; 3] = [0.17, -0.24, 0.31];
    const B: [f64; 3] = [0.86, 0.38, -0.19];
    const CENTERS: [[f64; 3]; 2] = [[-0.29, 0.21, 0.54], [1.31, -0.47, 0.28]];
    const CHARGES: [f64; 2] = [6.0, 1.0];

    fn assert_close(got: f64, expected: f64, label: &str) {
        let tolerance = 3.0e-7 * expected.abs().max(1.0);
        assert!(
            (got - expected).abs() <= tolerance,
            "{label}: analytical {got:.12e}, finite difference {expected:.12e}"
        );
    }

    #[test]
    fn contracted_single_nucleus_value_matches_existing_integral() {
        let (value, _, _, _) = nuclear_ao_pair_single_nucleus_value_and_grad(
            &L1,
            &L2,
            &EXPON1,
            &EXPON2,
            &COEFF1,
            &COEFF2,
            &A,
            &B,
            &CENTERS[0],
            CHARGES[0],
        );
        let reference = nuclear_ao_pair_single_nucleus(
            &L1,
            &L2,
            &EXPON1,
            &EXPON2,
            &COEFF1,
            &COEFF2,
            &A,
            &B,
            &CENTERS[0],
            CHARGES[0],
        );
        assert_close(value, reference, "contracted single-nucleus value");
    }

    #[test]
    fn contracted_many_nucleus_derivatives_match_finite_differences() {
        let step = 1.0e-5;
        let (value, da, db, dc) = nuclear_ao_pair_value_and_grad(
            &L1, &L2, &EXPON1, &EXPON2, &COEFF1, &COEFF2, &A, &B, &CENTERS, &CHARGES,
        );
        let reference = nuclear_ao_pair(
            &L1, &L2, &EXPON1, &EXPON2, &COEFF1, &COEFF2, &A, &B, &CENTERS, &CHARGES,
        );
        assert_close(value, reference, "contracted many-nucleus value");

        for axis in 0..3 {
            let mut plus = A;
            let mut minus = A;
            plus[axis] += step;
            minus[axis] -= step;
            let ep = nuclear_ao_pair(
                &L1, &L2, &EXPON1, &EXPON2, &COEFF1, &COEFF2, &plus, &B, &CENTERS, &CHARGES,
            );
            let em = nuclear_ao_pair(
                &L1, &L2, &EXPON1, &EXPON2, &COEFF1, &COEFF2, &minus, &B, &CENTERS, &CHARGES,
            );
            assert_close(
                da[axis],
                (ep - em) / (2.0 * step),
                "contracted bra derivative",
            );

            let mut plus = B;
            let mut minus = B;
            plus[axis] += step;
            minus[axis] -= step;
            let ep = nuclear_ao_pair(
                &L1, &L2, &EXPON1, &EXPON2, &COEFF1, &COEFF2, &A, &plus, &CENTERS, &CHARGES,
            );
            let em = nuclear_ao_pair(
                &L1, &L2, &EXPON1, &EXPON2, &COEFF1, &COEFF2, &A, &minus, &CENTERS, &CHARGES,
            );
            assert_close(
                db[axis],
                (ep - em) / (2.0 * step),
                "contracted ket derivative",
            );

            for nucleus in 0..CENTERS.len() {
                let mut plus = CENTERS;
                let mut minus = CENTERS;
                plus[nucleus][axis] += step;
                minus[nucleus][axis] -= step;
                let ep = nuclear_ao_pair(
                    &L1, &L2, &EXPON1, &EXPON2, &COEFF1, &COEFF2, &A, &B, &plus, &CHARGES,
                );
                let em = nuclear_ao_pair(
                    &L1, &L2, &EXPON1, &EXPON2, &COEFF1, &COEFF2, &A, &B, &minus, &CHARGES,
                );
                assert_close(
                    dc[nucleus][axis],
                    (ep - em) / (2.0 * step),
                    "contracted nuclear derivative",
                );
            }

            let translation_sum =
                da[axis] + db[axis] + dc.iter().map(|gradient| gradient[axis]).sum::<f64>();
            assert!(
                translation_sum.abs() < 3.0e-12,
                "translation sum failed on axis {axis}: {translation_sum:.12e}"
            );
        }
    }
}
