//! Conformal resummation fixed by the static diagnostic alone.
//!
//! All singularities of `E(l)` lie on `(-inf, -R]`. The map
//! `w = (sqrt(1 + rho l) - 1) / (sqrt(1 + rho l) + 1)` sends the cut plane to
//! the unit disk, and re-expansion in `w` converges at `l = 1` for every
//! `rho`:
//!
//! ```text
//! E(1) = sum_(n>=2) b_n w1^n,   b_n = sum_(m=2..n) (E^(m)/rho^m) 4^m C(n+m-1, n-m)
//! ```
//!
//! The sum for `b_n` cancels heavily: its terms reach `4^m C(n+m-1, n-m)`,
//! about 1e70 at `n = 60`, while `b_n` itself is of order one. In double
//! precision the mapped sums stop improving near `n = 30`. Here every input
//! coefficient is converted exactly to a rational number and `b_n` is formed
//! in exact big-integer arithmetic, so the transform adds no rounding at all;
//! what remains is the propagation of the coefficients' own errors, bounded
//! from the grid check when one is available.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::result::ConformalSums;

/// `C(n, k)` exactly.
fn binomial(n: usize, k: usize) -> BigInt {
    let k = k.min(n - k);
    let mut value = BigInt::one();
    for i in 0..k {
        value = value * BigInt::from(n - i) / BigInt::from(i + 1);
    }
    value
}

/// `w1 = (sqrt(1 + rho) - 1) / (sqrt(1 + rho) + 1)`.
pub(super) fn mapped_coupling(rho: f64) -> f64 {
    let root = (1.0 + rho).sqrt();
    (root - 1.0) / (root + 1.0)
}

/// Mapped partial sums through `map_order` from `scaled[m] = E^(m) / rho^m`;
/// `changes[m]`, when given, bounds the error of `scaled[m]`.
pub(super) fn mapped_sums(scaled: &[f64], rho: f64, map_order: usize, changes: Option<&[f64]>) -> ConformalSums {
    let top = map_order.min(scaled.len() - 1);
    let w1 = mapped_coupling(rho);
    let exact: Vec<BigRational> = scaled
        .iter()
        .map(|x| BigRational::from_float(*x).unwrap_or_else(BigRational::zero))
        .collect();
    let four_power = |m: usize| BigInt::one() << (2 * m);
    let mut sums = Vec::with_capacity(top);
    let mut input_error_bound = Vec::new();
    let (mut total, mut bound) = (0.0, 0.0);
    for n in 2..=top {
        let mut b = BigRational::zero();
        let mut spread = 0.0;
        for m in 2..=n {
            let weight = four_power(m) * binomial(n + m - 1, n - m);
            if let Some(changes) = changes {
                spread += changes[m].abs() * weight.to_f64().unwrap_or(f64::INFINITY);
            }
            b += &exact[m] * BigRational::from_integer(weight);
        }
        let factor = w1.powi(n as i32);
        total += b.to_f64().unwrap_or(f64::NAN) * factor;
        sums.push((n, total));
        if changes.is_some() {
            bound += spread * factor;
            input_error_bound.push((n, bound));
        }
    }
    ConformalSums { w1, sums, input_error_bound }
}
