//! Spherical Bessel functions `j_l(x)`, evaluated stably for all `x`.
//!
//! The upward recurrence `j_(l+1) = (2l+1)/x * j_l - j_(l-1)` is unstable for
//! `x < l`: the recurrence's growing solution is `y_l`, so round-off in `j_0`
//! and `j_1` is amplified until nothing of `j_l` survives. For small `x` the
//! true `j_l(x) ~ x^l / (2l+1)!!` underflows the accumulated error entirely.
//!
//! The fix, used by every production implementation, is Miller's backward
//! recurrence: start well above the requested order with arbitrary seed values,
//! recur *downward* (where `j_l` is the growing solution and errors decay),
//! then fix the overall scale from a closed form that is known exactly. The
//! rescaling guard prevents overflow while descending.
//!
//! # References
//!
//! * J. D. Talman, *Numerical Fourier and Bessel transforms in logarithmic
//!   variables*, J. Comput. Phys. **29**, 35 (1978), whose transforms these
//!   feed.
//! * The backward-recurrence-with-rescale strategy follows the standard
//!   treatment in Abramowitz & Stegun §10.1 and is the approach taken in
//!   OpenMX's spherical Bessel routine.

/// Largest order this module will produce.
///
/// Auxiliary products reach `2 * l_orbital_max`, and the two-center coupling
/// adds another `l`, so the ceiling is generous relative to any basis the
/// engine supports.
// Auxiliary l=12 pairs need L=24, and distance derivatives need j_(L+1).
pub const MAX_ORDER: usize = 25;

/// Fills `out[l] = j_l(x)` for `l = 0 ..= order`.
///
/// `out` must have length at least `order + 1`.
pub fn spherical_bessel_into(x: f64, order: usize, out: &mut [f64]) {
    debug_assert!(out.len() > order);
    debug_assert!(order <= MAX_ORDER);

    // j_l(0) = delta_(l,0); the series below would divide by zero.
    if x == 0.0 {
        out[0] = 1.0;
        for value in out[1..=order].iter_mut() {
            *value = 0.0;
        }
        return;
    }

    let absolute = x.abs();

    // Very small argument: the leading series term is already exact to double
    // precision and the recurrence has nothing to add.
    if absolute < 1.0e-8 {
        let mut double_factorial = 1.0; // (2l+1)!!
        let mut power = 1.0; // x^l
        for l in 0..=order {
            if l > 0 {
                double_factorial *= (2 * l + 1) as f64;
                power *= absolute;
            }
            out[l] = power / double_factorial;
        }
        if x < 0.0 {
            for l in (1..=order).step_by(2) {
                out[l] = -out[l];
            }
        }
        return;
    }

    // Large argument relative to the order: the upward recurrence is stable,
    // and it is cheaper and slightly more accurate than descending.
    if absolute > (order as f64) + 10.0 {
        let mut previous = absolute.sin() / absolute;
        out[0] = previous;
        if order == 0 {
            fix_sign(x, order, out);
            return;
        }
        let mut current = previous / absolute - absolute.cos() / absolute;
        out[1] = current;
        for l in 1..order {
            let next = (2 * l + 1) as f64 / absolute * current - previous;
            out[l + 1] = next;
            previous = current;
            current = next;
        }
        fix_sign(x, order, out);
        return;
    }

    // Miller's backward recurrence. The start order must be far enough above
    // both `order` and `x` that the seed's identity is forgotten by the time
    // the descent arrives; the standard margin grows like sqrt of the larger
    // of the two.
    let reach = (order as f64).max(absolute);
    let start = order + 20 + (10.0 * reach).sqrt() as usize;
    let mut higher = 0.0_f64;
    let mut current = 1.0e-30_f64;
    let mut scratch = vec![0.0_f64; start + 2];
    for l in (0..=start).rev() {
        let lower = (2 * l + 3) as f64 / absolute * current - higher;
        higher = current;
        current = lower;
        if l <= order + 1 {
            scratch[l] = current;
        }
        // Rescale before the descent overflows, keeping the ratios intact.
        if current.abs() > 1.0e250 {
            let scale = 1.0e-250;
            current *= scale;
            higher *= scale;
            for value in scratch[l..].iter_mut() {
                *value *= scale;
            }
        }
    }

    // The descent produced values proportional to j_l; fix the overall scale
    // from a closed form. Normalizing on j_0 alone is not enough: j_0 has
    // zeros, and near them it is far smaller than j_1, so dividing by it
    // amplifies error. Measured at x = 10, where j_0 = -0.054 against
    // j_1 = 0.078, that cost three digits. Pick whichever anchor is larger.
    // Both closed forms are safe here because small x took the series branch.
    let exact_zeroth = absolute.sin() / absolute;
    let exact_first = exact_zeroth / absolute - absolute.cos() / absolute;
    let scale = if exact_first.abs() > exact_zeroth.abs() {
        if scratch[1] != 0.0 {
            exact_first / scratch[1]
        } else {
            0.0
        }
    } else if scratch[0] != 0.0 {
        exact_zeroth / scratch[0]
    } else {
        0.0
    };
    for l in 0..=order {
        out[l] = scratch[l] * scale;
    }
    fix_sign(x, order, out);
}

/// `j_l(-x) = (-1)^l j_l(x)`.
#[inline]
fn fix_sign(x: f64, order: usize, out: &mut [f64]) {
    if x >= 0.0 {
        return;
    }
    for l in (1..=order).step_by(2) {
        out[l] = -out[l];
    }
}

/// Convenience wrapper allocating its own buffer.
pub fn spherical_bessel(x: f64, order: usize) -> Vec<f64> {
    let mut out = vec![0.0; order + 1];
    spherical_bessel_into(x, order, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference values generated with `scipy.special.spherical_jn`.
    ///
    /// Hand-written closed forms are unusable as a reference at small `x`:
    /// `j_3` differences terms of size `15/x^4` to produce an answer of size
    /// `x^3/105`, so at `x = 0.1` the closed form is already wrong in its
    /// eighth digit while this implementation is right to fifteen. Tabulating
    /// an independently computed reference removes that trap.
    #[test]
    fn matches_an_independent_reference_across_orders_and_decades() {
        let reference: &[(f64, usize, f64)] = &[
            (0.1, 0, 9.98334166468281548e-01),
            (0.1, 1, 3.33000119025576163e-02),
            (0.1, 2, 6.66190608445569417e-04),
            (0.1, 3, 9.51851972086558124e-06),
            (0.1, 5, 9.61631023291645009e-10),
            (0.1, 8, 2.90120010253019411e-16),
            (0.1, 12, 1.26465133787509440e-25),
            (0.5, 0, 9.58851077208406011e-01),
            (0.5, 1, 1.62537030636066698e-01),
            (0.5, 2, 1.63711066079934228e-02),
            (0.5, 3, 1.17403544386755787e-03),
            (0.5, 5, 2.97746687545744998e-06),
            (0.5, 8, 1.12614396021212883e-10),
            (0.5, 12, 3.07383351499140716e-17),
            (1.0, 0, 8.41470984807896505e-01),
            (1.0, 1, 3.01168678939757073e-01),
            (1.0, 2, 6.20350520113739159e-02),
            (1.0, 3, 9.00658111711252415e-03),
            (1.0, 5, 9.25611586112582525e-05),
            (1.0, 8, 2.82649880221472363e-08),
            (1.0, 12, 1.24166259698710349e-13),
            (2.0, 0, 4.54648713412840855e-01),
            (2.0, 1, 4.35397774979991659e-01),
            (2.0, 2, 1.98447949057146744e-01),
            (2.0, 3, 6.07220976628748757e-02),
            (2.0, 5, 2.63516977024411863e-03),
            (2.0, 8, 6.68320432384701805e-06),
            (2.0, 12, 4.81014890094074986e-10),
            (5.0, 0, -1.91784854932627702e-01),
            (5.0, 1, -9.50894080791707952e-02),
            (5.0, 2, 1.34731210085125230e-01),
            (5.0, 3, 2.29820618164296026e-01),
            (5.0, 5, 1.06811161456504600e-01),
            (5.0, 8, 5.74143467454779535e-03),
            (5.0, 12, 1.92878634744946341e-05),
            (10.0, 0, -5.44021110889369788e-02),
            (10.0, 1, 7.84669417987515494e-02),
            (10.0, 2, 7.79421936285624450e-02),
            (10.0, 3, -3.94958449844703269e-02),
            (10.0, 5, -5.55345116214521622e-02),
            (10.0, 8, 1.25578023649567799e-01),
            (10.0, 12, 1.72159997449927230e-02),
            (30.0, 0, -3.29343874697620581e-02),
            (30.0, 1, -6.23952791191153752e-03),
            (30.0, 2, 3.23104346785709068e-02),
            (30.0, 3, 1.16246003583400231e-02),
            (30.0, 5, -2.05040087368274920e-02),
            (30.0, 8, -7.04391055489252994e-03),
            (30.0, 12, 3.28474279242714703e-02),
            (100.0, 0, -5.06365641109758798e-03),
            (100.0, 1, -8.67382528698781505e-03),
            (100.0, 2, 4.80344165248795373e-03),
            (100.0, 3, 8.91399736961221226e-03),
            (100.0, 5, -9.29014893490757131e-03),
            (100.0, 8, -1.70245097719051242e-03),
            (100.0, 12, 2.48391828239404120e-03),
            (400.0, 0, -2.12729839909794145e-03),
            (400.0, 1, 1.30792260060859497e-03),
            (400.0, 2, 2.13710781860250573e-03),
            (400.0, 3, -1.28120875287606362e-03),
            (400.0, 5, 1.23261935101106235e-03),
            (400.0, 8, -2.23697599165126543e-03),
            (400.0, 12, -2.34202768872481155e-03),
        ];
        let mut worst: f64 = 0.0;
        for &(x, l, expected) in reference {
            let computed = spherical_bessel(x, l)[l];
            let scale = expected.abs().max(1.0e-300);
            let relative = (computed - expected).abs() / scale;
            worst = worst.max(relative);
            assert!(
                relative < 1.0e-12,
                "j_{l}({x}) = {computed} but reference is {expected} \
                 (relative {relative:.3e})"
            );
        }
        assert!(worst < 1.0e-12, "worst relative error {worst:.3e}");
    }

    #[test]
    fn satisfies_the_three_term_recurrence() {
        // The recurrence is an identity, so it holds for the true values
        // regardless of how they were obtained. Checking it at high order in
        // the small-x region is exactly where a naive upward recurrence fails.
        for &x in &[0.05, 0.3, 1.0, 3.0, 12.0, 40.0] {
            let values = spherical_bessel(x, 16);
            for l in 1..16 {
                let expected = (2 * l + 1) as f64 / x * values[l];
                let actual = values[l - 1] + values[l + 1];
                let scale = expected.abs().max(values[l].abs()).max(1.0e-300);
                assert!(
                    (actual - expected).abs() / scale < 1.0e-8,
                    "recurrence broken at l={l}, x={x}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn small_argument_follows_the_leading_power() {
        // j_l(x) -> x^l / (2l+1)!!. A naive upward recurrence returns garbage
        // (often many orders of magnitude off) precisely here.
        let x = 1.0e-3;
        let values = spherical_bessel(x, 8);
        let mut double_factorial = 1.0;
        for l in 1..=8usize {
            double_factorial *= (2 * l + 1) as f64;
            let expected = x.powi(l as i32) / double_factorial;
            let relative = (values[l] - expected).abs() / expected.abs();
            assert!(
                relative < 1.0e-6,
                "j_{l}({x}) = {} but leading term is {expected}",
                values[l]
            );
        }
    }

    #[test]
    fn is_finite_and_bounded_everywhere_tested() {
        // |j_l(x)| <= 1 for all real x and l >= 0.
        for step in 0..2000 {
            let x = step as f64 * 0.25;
            for &value in spherical_bessel(x, MAX_ORDER).iter() {
                assert!(value.is_finite(), "non-finite j_l({x})");
                assert!(
                    value.abs() <= 1.0 + 1.0e-12,
                    "|j_l({x})| = {value} exceeds one"
                );
            }
        }
    }

    #[test]
    fn odd_orders_are_odd_and_even_orders_even() {
        for &x in &[0.4, 2.5, 11.0] {
            let positive = spherical_bessel(x, 9);
            let negative = spherical_bessel(-x, 9);
            for l in 0..=9usize {
                let expected = if l % 2 == 0 {
                    positive[l]
                } else {
                    -positive[l]
                };
                assert!(
                    (negative[l] - expected).abs() < 1.0e-12,
                    "parity broken at l={l}, x={x}"
                );
            }
        }
    }
}
