//! Truncated multivariate Taylor algebra for an XC energy density.
//!
//! The restricted variables are n, sigma=|grad n|² and tau, in atomic units. Store
//! normalized coefficients through total degree four. These are formal
//! infinitesimals: no displacements, step lengths or fitting parameters.
//! The polarized correlation terms use four or six independent variables.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// Number of monomials in three variables through total degree four.
const SIZE: usize = 35;
const FACT: [f64; 5] = [1., 1., 2., 6., 24.];

/// Put degree d in one contiguous block, ordering mixed derivatives as
/// in LibXC after discarding all Laplacian entries (rr, rs, rt, ss, ...).
const fn index(d: usize, s: usize, t: usize) -> usize {
    d * (d + 1) * (d + 2) / 6 + (s + t) * (s + t + 1) / 2 + t
}

/// Precompute each ordered product contributing to the truncated series.
/// Six nonnegative exponents summing to at most four give 210 products.
const fn products() -> [[u8; 3]; 210] {
    let mut out = [[0; 3]; 210];
    let mut count = 0;
    let mut d = 0;
    while d <= 4 {
        let mut s = 0;
        while s <= d {
            let mut t = 0;
            while s + t <= d {
                let mut e = 0;
                while d + e <= 4 {
                    let mut u = 0;
                    while u <= e {
                        let mut v = 0;
                        while u + v <= e {
                            out[count] = [
                                index(d, s, t) as u8,
                                index(e, u, v) as u8,
                                index(d + e, s + u, t + v) as u8,
                            ];
                            count += 1;
                            v += 1;
                        }
                        u += 1;
                    }
                    e += 1;
                }
                t += 1;
            }
            s += 1;
        }
        d += 1;
    }
    assert!(count == 210);
    out
}
static PRODUCTS: [[u8; 3]; 210] = products();

/// Normalized Taylor series, including the center value. The generic
/// scalar operations below have identical branch and rounding conventions
/// for polarized and unpolarized correlation.
#[derive(Clone, Copy)]
pub(super) struct Series<const N: usize>(pub(super) [f64; N]);
pub(super) type Jet = Series<SIZE>;

impl Jet {
    /// Seed the three independent unpolarized variables in LibXC order.
    pub(super) fn variables(n: f64, s: f64, t: f64) -> [Self; 3] {
        let mut x = [Self::scalar(n), Self::scalar(s), Self::scalar(t)];
        for (i, p) in x.iter_mut().enumerate() {
            p.0[i + 1] = 1.;
        }
        x
    }

    /// Recover ordinary mixed partials by restoring the factorial of
    /// each exponent separately. The array length is (d+1)(d+2)/2.
    pub(super) fn derivatives<const N: usize>(self, d: usize) -> [f64; N] {
        debug_assert!(d <= 4 && N == (d + 1) * (d + 2) / 2);
        let mut out = [0.; N];
        for s in 0..=d {
            for t in 0..=d - s {
                out[index(d, s, t) - index(d, 0, 0)] =
                    self.0[index(d, s, t)] * FACT[d - s - t] * FACT[s] * FACT[t];
            }
        }
        out
    }
}
impl<const SIZE: usize> Series<SIZE> {
    /// Embed a constant without derivatives.
    pub(super) fn scalar(c: f64) -> Self {
        let mut out = [0.; SIZE];
        out[0] = c;
        Self(out)
    }
    /// Physical value at the center, used for piecewise branch selection.
    pub(super) fn value(self) -> f64 {
        self.0[0]
    }

    /// Horner composition with a scalar Taylor series. The inner
    /// polynomial has zero constant coefficient after centering.
    fn compose(mut self, c: [f64; 5]) -> Self {
        self.0[0] = 0.;
        (((self * c[4] + c[3]) * self + c[2]) * self + c[1]) * self + c[0]
    }

    /// Positive real powers and reciprocals, using the binomial series
    /// in relative increments. All bases here are positive at evaluation.
    pub(super) fn pow(self, p: f64) -> Self {
        let a = self.value();
        let mut c = [a.powf(p); 5];
        for i in 1..5 {
            c[i] = c[i - 1] * (p + 1. - i as f64) / (i as f64 * a);
        }
        self.compose(c)
    }

    /// Preserve the constant term of exp(x)-1 in low-density limits.
    pub(super) fn exp_m1(self) -> Self {
        let a = self.value().exp();
        self.compose([self.value().exp_m1(), a, 0.5 * a, a / 6., a / 24.])
    }

    /// Direct exponential, avoiding loss when a switching function is tiny.
    pub(super) fn exp(self) -> Self {
        let a = self.value().exp();
        if a == 0. {
            return Self::scalar(0.);
        }
        self.compose([a, a, 0.5 * a, a / 6., a / 24.])
    }

    /// Stable natural log of one plus the correction, with derivatives
    /// from log(1+dx/(1+x)).
    pub(super) fn ln_1p(self) -> Self {
        let b = (1. + self.value()).recip();
        self.compose([
            self.value().ln_1p(),
            b,
            -0.5 * b * b,
            b * b * b / 3.,
            -0.25 * b * b * b * b,
        ])
    }
}

/// Addition and scalar operations act coefficient by coefficient.
impl<const SIZE: usize> Add for Series<SIZE> {
    type Output = Self;
    fn add(mut self, b: Self) -> Self {
        for i in 0..SIZE {
            self.0[i] += b.0[i];
        }
        self
    }
}
impl<const SIZE: usize> Add<f64> for Series<SIZE> {
    type Output = Self;
    fn add(mut self, b: f64) -> Self {
        self.0[0] += b;
        self
    }
}
impl<const SIZE: usize> Add<Series<SIZE>> for f64 {
    type Output = Series<SIZE>;
    fn add(self, b: Series<SIZE>) -> Series<SIZE> {
        b + self
    }
}
impl<const SIZE: usize> Neg for Series<SIZE> {
    type Output = Self;
    fn neg(self) -> Self {
        self * (-1.)
    }
}
impl<const SIZE: usize> Sub for Series<SIZE> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + (-b)
    }
}
impl<const SIZE: usize> Sub<f64> for Series<SIZE> {
    type Output = Self;
    fn sub(self, b: f64) -> Self {
        self + (-b)
    }
}
impl<const SIZE: usize> Sub<Series<SIZE>> for f64 {
    type Output = Series<SIZE>;
    fn sub(self, b: Series<SIZE>) -> Series<SIZE> {
        -b + self
    }
}
impl<const SIZE: usize> Mul<f64> for Series<SIZE> {
    type Output = Self;
    fn mul(mut self, b: f64) -> Self {
        for v in &mut self.0 {
            *v *= b;
        }
        self
    }
}
impl<const SIZE: usize> Mul<Series<SIZE>> for f64 {
    type Output = Series<SIZE>;
    fn mul(self, b: Series<SIZE>) -> Series<SIZE> {
        b * self
    }
}

/// Taylor coefficients multiply by convolution. The product list
/// drops all monomials above the requested order exactly.
impl<const SIZE: usize> Mul for Series<SIZE> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let mut c = [0.; SIZE];
        if SIZE == 35 {
            for &[i, j, k] in &PRODUCTS {
                c[k as usize] += self.0[i as usize] * b.0[j as usize];
            }
        } else {
            // The spin correlation layouts also store the split of
            // each full spin derivative among the reduced variables.
            for &[i, j, k] in &super::spin::layout(SIZE).products {
                c[k as usize] += self.0[i as usize] * b.0[j as usize];
            }
        }
        Self(c)
    }
}

/// Division in the truncated ring uses the analytic reciprocal.
impl<const SIZE: usize> Div for Series<SIZE> {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        self * b.pow(-1.)
    }
}
impl<const SIZE: usize> Div<Series<SIZE>> for f64 {
    type Output = Series<SIZE>;
    fn div(self, b: Series<SIZE>) -> Series<SIZE> {
        b.pow(-1.) * self
    }
}
