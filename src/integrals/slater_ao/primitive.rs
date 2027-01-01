//! The Slater primitive, its normalisation, and its angular polynomial.
//!
//! A normalised Slater-type orbital is
//!
//! ```text
//! chi_{n l m}(zeta; r) = N_n(zeta) * r^(n-1) * exp(-zeta r) * Z_l^m(theta, phi)
//! N_n(zeta) = (2 zeta)^(n + 1/2) / sqrt((2n)!)
//! ```
//!
//! with `Z_l^m` the *real* spherical harmonics, normalised to unity on the
//! sphere:
//!
//! ```text
//! Z_l^0  =            sqrt((2l+1)/(4 pi))                       P_l^0(cos theta)
//! Z_l^m  = sqrt(2) * sqrt((2l+1)/(4 pi) * (l-m)!/(l+m)!) P_l^m(cos theta) cos(m phi)   m > 0
//! Z_l^-m = sqrt(2) * sqrt((2l+1)/(4 pi) * (l-m)!/(l+m)!) P_l^m(cos theta) sin(m phi)   m > 0
//! ```
//!
//! # Condon-Shortley
//!
//! `P_l^m` here carries **no** Condon-Shortley phase:
//!
//! ```text
//! P_l^m(x) = (1 - x^2)^(m/2) * d^m/dx^m P_l(x)
//! ```
//!
//! This is the convention of Fernandez Rico et al. (1988) Eq. (2) and of the
//! extended-Hueckel literature. It matters: adopting the `(-1)^m` phase instead
//! would change the sign of every odd-`m` block and silently break agreement
//! with the published reference tables used in the tests.

/// Largest argument for which [`factorial`] is tabulated.
///
/// The overlap prefactor needs `(2n)!`, so this caps the principal quantum
/// number at `n = 10` — well beyond any Slater basis in practical use, and
/// beyond the `n <= 7` limit of the classical Fortran implementations.
pub const MAX_FACTORIAL_ARGUMENT: usize = 20;

/// Factorials as `f64`, tabulated once.
///
/// These are used inside normalisation square roots and binomial coefficients
/// where exact integer arithmetic buys nothing, so `f64` is the right storage:
/// `20!` is 2.4e18, which is exactly representable.
static FACTORIAL_TABLE: [f64; MAX_FACTORIAL_ARGUMENT + 1] = {
    let mut table = [1.0_f64; MAX_FACTORIAL_ARGUMENT + 1];
    let mut index = 1;
    while index <= MAX_FACTORIAL_ARGUMENT {
        table[index] = table[index - 1] * index as f64;
        index += 1;
    }
    table
};

/// `n!` for `0 <= n <= MAX_FACTORIAL_ARGUMENT`.
///
/// Returns `None` outside that range rather than panicking, so callers that
/// legitimately probe out-of-range quantum numbers (the reduction formulas in
/// [`super::kinetic`] do) can treat it as a vanishing term.
#[inline]
pub fn factorial(n: i32) -> Option<f64> {
    if n < 0 || n as usize > MAX_FACTORIAL_ARGUMENT {
        return None;
    }
    Some(FACTORIAL_TABLE[n as usize])
}

/// Binomial coefficient `n choose k`, zero outside the triangle.
#[inline]
pub fn binomial(n: i32, k: i32) -> f64 {
    if k < 0 || n < 0 || k > n {
        return 0.0;
    }
    // Every argument is bounded by `n`, which callers keep well inside the
    // table; the `expect` documents that rather than hiding a silent zero.
    let numerator = factorial(n).expect("binomial argument within table");
    let left = factorial(k).expect("binomial argument within table");
    let right = factorial(n - k).expect("binomial argument within table");
    numerator / (left * right)
}

/// One Slater-type primitive on one centre.
///
/// `m` is signed: `m >= 0` selects the `cos(|m| phi)` real harmonic and `m < 0`
/// the `sin(|m| phi)` one. Two-centre integrals about a shared `z` axis vanish
/// unless the two primitives carry the *same* signed `m`, so the sign is
/// retained rather than folded into `|m|`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlaterPrimitive {
    /// Principal quantum number `n`. The radial factor is `r^(n-1)`.
    pub n: i32,
    /// Angular momentum `l`, with `0 <= l < n` for a physical orbital.
    pub l: i32,
    /// Signed magnetic quantum number; see the struct documentation.
    pub m: i32,
    /// Orbital exponent `zeta`, strictly positive, in inverse bohr.
    pub zeta: f64,
}

impl SlaterPrimitive {
    /// Builds a primitive, checking the quantum numbers are mutually consistent.
    pub fn new(n: i32, l: i32, m: i32, zeta: f64) -> Result<Self, String> {
        if zeta <= 0.0 {
            return Err(format!("Slater exponent must be positive, got {zeta}"));
        }
        if l < 0 {
            return Err(format!("angular momentum must be non-negative, got {l}"));
        }
        if n <= l {
            return Err(format!(
                "Slater primitive requires n > l, got n = {n}, l = {l}"
            ));
        }
        if m.abs() > l {
            return Err(format!(
                "magnetic quantum number out of range: |{m}| > l = {l}"
            ));
        }
        Ok(Self { n, l, m, zeta })
    }

    /// Radial normalisation `N_n(zeta) = (2 zeta)^(n + 1/2) / sqrt((2n)!)`.
    ///
    /// Defined only for `n >= 1`. The shifted-`n` integrals produced by the
    /// kinetic and nuclear-attraction reductions are evaluated *unnormalised*
    /// and multiplied by the normalisation of the original primitives, so this
    /// is never called with the shifted value.
    pub fn radial_normalisation(&self) -> f64 {
        radial_normalisation(self.n, self.zeta)
    }

    /// Same primitive with the principal quantum number shifted by `delta`.
    ///
    /// Used by the operator reductions, which need `n-1` and `n-2`. The result
    /// may violate `n > l`; that is legitimate for an unnormalised integrand
    /// and is why this bypasses [`SlaterPrimitive::new`].
    pub fn with_shifted_n(&self, delta: i32) -> Self {
        Self {
            n: self.n + delta,
            ..*self
        }
    }
}

/// Radial normalisation constant, exposed separately from [`SlaterPrimitive`]
/// so the reduction formulas can normalise with the *original* `n`.
#[inline]
pub fn radial_normalisation(n: i32, zeta: f64) -> f64 {
    let two_zeta = 2.0 * zeta;
    let factorial_2n = factorial(2 * n).expect("principal quantum number within factorial table");
    two_zeta.powf(n as f64 + 0.5) / factorial_2n.sqrt()
}

/// Coefficients of the associated Legendre polynomial in the form
///
/// ```text
/// P_l^m(x) = (1 - x^2)^(m/2) * sum_k c_k * x^(l - m - 2k)
/// ```
///
/// Returns the `c_k` in order `k = 0, 1, ..., floor((l-m)/2)`, so entry `k`
/// multiplies `x^(l - m - 2k)`.
///
/// The closed form used is the `m`-fold derivative of Rodrigues' formula:
///
/// ```text
/// c_k = (1/2^l) * (-1)^k * C(l, k) * C(2l - 2k, l) * (l - 2k)! / (l - 2k - m)!
/// ```
///
/// `m` is taken as `|m|`; the real harmonics use the same `P_l^|m|` for the
/// cosine and sine members.
pub fn legendre_polynomial_coefficients(l: i32, m: i32) -> Vec<f64> {
    let m = m.abs();
    if m > l {
        return Vec::new();
    }
    let highest_index = (l - m) / 2;
    let mut coefficients = Vec::with_capacity(highest_index as usize + 1);
    let two_to_the_l = (2.0_f64).powi(l);
    for k in 0..=highest_index {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        // (l - 2k)! / (l - 2k - m)! is a falling factorial; both arguments are
        // non-negative here because k <= (l - m)/2.
        let upper = factorial(l - 2 * k).expect("Legendre index within factorial table");
        let lower = factorial(l - 2 * k - m).expect("Legendre index within factorial table");
        let coefficient =
            sign * binomial(l, k) * binomial(2 * l - 2 * k, l) * (upper / lower) / two_to_the_l;
        coefficients.push(coefficient);
    }
    coefficients
}

/// Angular prefactor common to both centres of a two-centre integral.
///
/// Carrying out the `phi` integration of `Z_lA^m Z_lB^m` over `[0, 2 pi]` and
/// stripping the two `P_l^m(cos theta)` factors (which go into the elliptic
/// polynomial) leaves
///
/// ```text
/// (1/2) * sqrt( (2 lA + 1)(2 lB + 1) (lA - m)! (lB - m)! /
///               ( (lA + m)! (lB + m)! ) )
/// ```
///
/// The same expression covers `m = 0` and `m != 0`: for `m = 0` the harmonics
/// carry no `sqrt(2)` but the `phi` integral gives `2 pi` instead of `pi`, and
/// the two differences cancel exactly.
pub fn angular_prefactor(l_a: i32, l_b: i32, m: i32) -> f64 {
    let m = m.abs();
    let numerator = ((2 * l_a + 1) as f64)
        * ((2 * l_b + 1) as f64)
        * factorial(l_a - m).expect("angular index within factorial table")
        * factorial(l_b - m).expect("angular index within factorial table");
    let denominator = factorial(l_a + m).expect("angular index within factorial table")
        * factorial(l_b + m).expect("angular index within factorial table");
    0.5 * (numerator / denominator).sqrt()
}
