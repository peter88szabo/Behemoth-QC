//! Coefficient-space inverse of the Gaussian generating function.
//!
//! This recurs on polynomial coefficients in x=t^2, not integrated V^m ERIs.
//! No Boys values, quadrature nodes, or conventional OS engine are used here.

use super::polynomial::{Poly, CAPACITY};

/// Write each active coefficient once. The two const flags remove absent
/// recurrence terms outside the coefficient loop (four small loop shapes).
/// Sources are the mean, variance and cross-covariance predecessors.
fn write_moment<const VARIANCE: bool, const CROSS: bool>(
    output: &mut Poly,
    sources: [&Poly; 3],
    factors: [[f64; 2]; 3],
) {
    let degree = sources[0].degree + 1;
    // Reusing a row after a shell-shape change can reduce its degree. Maintain
    // Poly's zero-tail invariant without clearing all 33 entries every time.
    if degree < output.degree {
        output.coefficients[degree + 1..=output.degree].fill(0.0);
    }
    output.degree = degree;
    let result = &mut output.coefficients[..=degree];
    let mean = &sources[0].coefficients[..degree];
    let variance = &sources[1].coefficients[..degree - 1];
    let cross = &sources[2].coefficients[..degree - 1];
    let [mu, covariance, mixed] = factors;

    let mut constant = mu[0] * mean[0];
    if VARIANCE {
        constant += covariance[0] * variance[0];
    }
    result[0] = constant;
    // Preserve the previous shift-then-constant contribution order for each
    // coefficient, without reassociation or fast-math operations.
    for k in 1..degree - 1 {
        let mut value = mu[1] * mean[k - 1];
        value += mu[0] * mean[k];
        if VARIANCE {
            value += covariance[1] * variance[k - 1];
            value += covariance[0] * variance[k];
        }
        if CROSS {
            value += mixed[1] * cross[k - 1];
        }
        result[k] = value;
    }
    if degree > 1 {
        let mut value = mu[1] * mean[degree - 2];
        value += mu[0] * mean[degree - 1];
        if VARIANCE {
            value += covariance[1] * variance[degree - 2];
        }
        if CROSS {
            value += mixed[1] * cross[degree - 2];
        }
        result[degree - 1] = value;
    }
    result[degree] = mu[1] * mean[degree - 1];
}

/// Build the same factorial-scaled moments as the explicit pairing sum.
/// dG/du=(muC+C*s+E*u)G implies
/// M_(m,n)=muC M_(m,n-1)+(n-1) E M_(m,n-2)+m C M_(m-1,n-1).
/// The n=0 boundary uses the analogous univariate A relation. Factors 2,3
/// contain B/2,E/2 (as in the source exponent), hence the factors of two below.
pub(super) fn prepare_moments(
    moments: &mut Vec<Poly>,
    mmax: usize,
    nmax: usize,
    factors: &[[f64; 2]; 5],
) {
    assert!(mmax + nmax < CAPACITY);
    assert_eq!(factors[4][0], 0.0, "OS cross covariance is a monomial");
    let stride = nmax + 1;
    moments.resize((mmax + 1) * stride, Poly::default());
    for m in 0..=mmax {
        for n in 0..=nmax {
            let index = m * stride + n;
            if m == 0 && n == 0 {
                moments[index] = Poly::constant(1.0);
                continue;
            }
            let (previous, remaining) = moments.split_at_mut(index);
            let output = &mut remaining[0];
            let (mean_index, variance_index, mixed_index, mu, covariance, mixed) = if n == 0 {
                let first = index - stride;
                let scale = 2.0 * m.saturating_sub(1) as f64;
                (
                    first,
                    if m > 1 { index - 2 * stride } else { first },
                    first,
                    factors[0],
                    [scale * factors[2][0], scale * factors[2][1]],
                    [0.0; 2],
                )
            } else {
                let first = index - 1;
                let scale = 2.0 * (n - 1) as f64;
                (
                    first,
                    if n > 1 { index - 2 } else { first },
                    if m > 0 { index - stride - 1 } else { first },
                    factors[1],
                    [scale * factors[3][0], scale * factors[3][1]],
                    [0.0, m as f64 * factors[4][1]],
                )
            };
            let sources = [
                &previous[mean_index],
                &previous[variance_index],
                &previous[mixed_index],
            ];
            let coefficients = [mu, covariance, mixed];
            let has_variance = if n == 0 { m > 1 } else { n > 1 };
            match (has_variance, m > 0 && n > 0) {
                (false, false) => write_moment::<false, false>(output, sources, coefficients),
                (true, false) => write_moment::<true, false>(output, sources, coefficients),
                (false, true) => write_moment::<false, true>(output, sources, coefficients),
                (true, true) => write_moment::<true, true>(output, sources, coefficients),
            }
        }
    }
}
