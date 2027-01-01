//! Four-point Lagrange interpolation on a mesh uniform in `ln r`.
//!
//! Both the auxiliary radial factor and the radial Coulomb potential are
//! tabulated on the same kind of mesh and interpolated the same way. Sharing
//! one stencil keeps their derivatives consistent with their values, which is
//! what a force needs: differentiating a slightly different interpolant than
//! the one the energy used shows up as a gradient that never quite matches
//! finite differences.

/// Value and `d/dx` of the four-point Lagrange cubic at local coordinate `x`.
///
/// `x` runs from 0 at `y0` to 3 at `y3`, matching the stencil the value-only
/// paths already use.
#[inline]
pub fn lagrange_cubic(x: f64, y0: f64, y1: f64, y2: f64, y3: f64) -> (f64, f64) {
    let l0 = -(x - 1.0) * (x - 2.0) * (x - 3.0) / 6.0;
    let l1 = x * (x - 2.0) * (x - 3.0) / 2.0;
    let l2 = -x * (x - 1.0) * (x - 3.0) / 2.0;
    let l3 = x * (x - 1.0) * (x - 2.0) / 6.0;

    let d0 = -((x - 2.0) * (x - 3.0) + (x - 1.0) * (x - 3.0) + (x - 1.0) * (x - 2.0)) / 6.0;
    let d1 = ((x - 2.0) * (x - 3.0) + x * (x - 3.0) + x * (x - 2.0)) / 2.0;
    let d2 = -((x - 1.0) * (x - 3.0) + x * (x - 3.0) + x * (x - 1.0)) / 2.0;
    let d3 = ((x - 1.0) * (x - 2.0) + x * (x - 2.0) + x * (x - 1.0)) / 6.0;

    (
        l0 * y0 + l1 * y1 + l2 * y2 + l3 * y3,
        d0 * y0 + d1 * y1 + d2 * y2 + d3 * y3,
    )
}

/// Locates the stencil base index and local coordinate for radius `r`.
///
/// `first` is the innermost tabulated radius and `log_step` the spacing in
/// `ln r`. The base is clamped so the four-point window always exists.
#[inline]
pub fn stencil(r: f64, first: f64, log_step: f64, samples: usize) -> (usize, f64) {
    let position = (r / first).ln() / log_step;
    let last = samples - 1;
    let base = (position.floor() as isize - 1).clamp(0, last as isize - 3) as usize;
    (base, position - base as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cubic_reproduces_a_cubic_exactly() {
        // Four points determine a cubic, so interpolation must be exact.
        let f = |x: f64| 2.0 - 0.7 * x + 0.4 * x * x - 0.15 * x * x * x;
        let df = |x: f64| -0.7 + 0.8 * x - 0.45 * x * x;
        let (y0, y1, y2, y3) = (f(0.0), f(1.0), f(2.0), f(3.0));
        for step in 0..=30 {
            let x = step as f64 * 0.1;
            let (value, derivative) = lagrange_cubic(x, y0, y1, y2, y3);
            assert!((value - f(x)).abs() < 1.0e-12, "value at {x}");
            assert!((derivative - df(x)).abs() < 1.0e-12, "derivative at {x}");
        }
    }

    #[test]
    fn the_derivative_matches_finite_differences_of_the_value() {
        let (y0, y1, y2, y3) = (0.3, -1.1, 2.7, 0.9);
        let step = 1.0e-6;
        for probe in 1..30 {
            let x = probe as f64 * 0.1;
            let numeric = (lagrange_cubic(x + step, y0, y1, y2, y3).0
                - lagrange_cubic(x - step, y0, y1, y2, y3).0)
                / (2.0 * step);
            let analytic = lagrange_cubic(x, y0, y1, y2, y3).1;
            assert!((numeric - analytic).abs() < 1.0e-7, "mismatch at {x}");
        }
    }

    #[test]
    fn the_stencil_stays_inside_the_table() {
        let samples = 8;
        for probe in 0..50 {
            let r = 0.01 * 1.15_f64.powi(probe);
            let (base, _) = stencil(r, 0.01, 1.15_f64.ln(), samples);
            assert!(base + 3 <= samples - 1, "stencil ran past the table");
        }
    }
}
