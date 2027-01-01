//! Explicit low-angular-momentum Hermite coefficients for attraction gradients.
//!
//! These formulas cover one-dimensional s and p exponent pairs. The complete
//! three-dimensional attraction integral still uses the common auxiliary-R
//! table, which keeps values and analytical gradients on the same numerical
//! path. Higher angular momentum is handled by the general Hermite recurrence.

/// Fills the Hermite coefficients and their derivative with respect to A minus B.
///
/// Returns false when either angular exponent is above one. In that case the
/// caller must use the general recurrence.
#[inline(always)]
pub(crate) fn fill_sp_hermite_axis(
    l1: usize,
    l2: usize,
    displacement: f64,
    alpha: f64,
    beta: f64,
    values: &mut Vec<f64>,
    derivatives: &mut Vec<f64>,
) -> bool {
    if l1 > 1 || l2 > 1 {
        return false;
    }

    let p = alpha + beta;
    let reduced_exponent = alpha * beta / p;
    let gaussian = (-reduced_exponent * displacement * displacement).exp();
    let gaussian_derivative = -2.0 * reduced_exponent * displacement * gaussian;
    let inv_two_p = 0.5 / p;
    let pa = -(beta / p) * displacement;
    let pb = (alpha / p) * displacement;
    let dpa = -beta / p;
    let dpb = alpha / p;

    let length = l1 + l2 + 1;
    values.resize(length, 0.0);
    derivatives.resize(length, 0.0);
    values.fill(0.0);
    derivatives.fill(0.0);

    match (l1, l2) {
        (0, 0) => {
            values[0] = gaussian;
            derivatives[0] = gaussian_derivative;
        }
        (1, 0) => {
            values[0] = pa * gaussian;
            values[1] = inv_two_p * gaussian;
            derivatives[0] = dpa * gaussian + pa * gaussian_derivative;
            derivatives[1] = inv_two_p * gaussian_derivative;
        }
        (0, 1) => {
            values[0] = pb * gaussian;
            values[1] = inv_two_p * gaussian;
            derivatives[0] = dpb * gaussian + pb * gaussian_derivative;
            derivatives[1] = inv_two_p * gaussian_derivative;
        }
        (1, 1) => {
            let product = pa * pb + inv_two_p;
            let product_derivative = dpa * pb + pa * dpb;
            let sum = pa + pb;
            let sum_derivative = dpa + dpb;
            values[0] = product * gaussian;
            values[1] = sum * inv_two_p * gaussian;
            values[2] = inv_two_p * inv_two_p * gaussian;
            derivatives[0] = product_derivative * gaussian + product * gaussian_derivative;
            derivatives[1] = inv_two_p * (sum_derivative * gaussian + sum * gaussian_derivative);
            derivatives[2] = inv_two_p * inv_two_p * gaussian_derivative;
        }
        _ => unreachable!(),
    }
    true
}

#[cfg(test)]
mod tests {
    use super::fill_sp_hermite_axis;

    #[test]
    fn explicit_coefficients_obey_translation_invariant_displacement_derivatives() {
        let step = 1.0e-6;
        for l1 in 0..=1 {
            for l2 in 0..=1 {
                let mut values = Vec::new();
                let mut derivatives = Vec::new();
                assert!(fill_sp_hermite_axis(
                    l1,
                    l2,
                    0.37,
                    0.73,
                    1.11,
                    &mut values,
                    &mut derivatives,
                ));
                for term in 0..values.len() {
                    let mut plus = Vec::new();
                    let mut plus_derivatives = Vec::new();
                    let mut minus = Vec::new();
                    let mut minus_derivatives = Vec::new();
                    fill_sp_hermite_axis(
                        l1,
                        l2,
                        0.37 + step,
                        0.73,
                        1.11,
                        &mut plus,
                        &mut plus_derivatives,
                    );
                    fill_sp_hermite_axis(
                        l1,
                        l2,
                        0.37 - step,
                        0.73,
                        1.11,
                        &mut minus,
                        &mut minus_derivatives,
                    );
                    let finite_difference = (plus[term] - minus[term]) / (2.0 * step);
                    assert!((derivatives[term] - finite_difference).abs() < 2.0e-10);
                }
            }
        }
    }
}
