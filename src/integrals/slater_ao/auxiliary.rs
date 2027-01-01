//! The classical `A` and `B` auxiliary functions of two-centre STO theory.
//!
//! After the elliptic-coordinate substitution every two-centre one-electron
//! integral over Slater functions is a finite sum of products
//!
//! ```text
//! A_k(alpha) = integral_1^inf   xi^k  exp(-alpha xi) dxi
//! B_k(beta)  = integral_-1^1    eta^k exp(-beta eta) deta
//! ```
//!
//! with
//!
//! ```text
//! alpha = (R/2) (zeta_A + zeta_B)      always > 0
//! beta  = (R/2) (zeta_A - zeta_B)      any sign, and |beta| < alpha
//! ```
//!
//! # Numerical strategy
//!
//! `A_k` is benign and `B_k` is not. This asymmetry is the single most
//! important numerical fact about STO integrals, and it is what defeats the
//! Loewdin-alpha-function codes: Jones (*Phys. Rev. A* **35**, 1923 (1987),
//! Sec. III) reports his own closed overlap formula returning
//! `+0.49587e53 - 0.49587e53` — two numbers identical in every machine digit —
//! where the true answer is `0.9992`. The cure is not extended precision, it is
//! never forming the cancelling difference in the first place.
//!
//! * **`A_k`** — the upward recurrence
//!   `A_k = (k A_(k-1) + exp(-alpha)) / alpha` adds only positive quantities
//!   for `alpha > 0`, so it is unconditionally stable. Used always.
//!
//! * **`B_k`** — the analogous recurrence
//!   `B_k = [ (-1)^k exp(beta) - exp(-beta) + k B_(k-1) ] / beta`
//!   subtracts two nearly equal exponentials and then divides by a small
//!   number. It loses all significance as `beta -> 0`, which is exactly the
//!   common case of two similar exponents. So instead the power series
//!
//!   ```text
//!   B_k(beta) = 2 * sum over j >= 0 with (k + j) even of  (-beta)^j / ( j! (k + j + 1) )
//!   ```
//!
//!   is used. Its terms are **all of one sign** — for even `k` only even `j`
//!   contributes and `(-beta)^j = beta^j > 0`; for odd `k` only odd `j`
//!   contributes and every term carries the same sign as `-beta`. There is
//!   therefore no cancellation anywhere, at any `beta`. It is used for every
//!   `|beta|` small enough that it converges cheaply, which covers essentially
//!   all of chemistry; the recurrence is reserved for `|beta|` large enough
//!   that dividing by `beta` *damps* rather than amplifies the error.
//!
//! The older Fortran implementations (yaehmop's `abfns.f`, whose origin its own
//! comments record as "lost in antiquity") reach the same place by seeding the
//! recurrence from the series every few steps and switching to a `sinh` series
//! when `|exp(beta) - exp(-beta)| < 0.1`, with a `1e-7` tolerance appropriate
//! to single precision. Choosing the régime on `|beta|` up front is both
//! simpler and tighter.

/// `|beta|` at or below which the all-positive-terms series is used.
///
/// The series needs roughly `e * |beta|` terms, so 40 costs about 110
/// iterations — negligible. Above this the recurrence is used, but only when it
/// is also true that `|beta| > k_max` (see [`auxiliary_b`]), which is what makes
/// the recurrence contraction rather than amplification.
const BETA_SERIES_LIMIT: f64 = 40.0;

/// Relative size at which the `B_k` series is truncated.
const SERIES_RELATIVE_TOLERANCE: f64 = 1.0e-17;

/// Hard cap on series terms. `|beta| = 40` converges in about 110.
const SERIES_MAXIMUM_TERMS: usize = 600;

/// Above this `alpha`, `exp(-alpha)` underflows and every `A_k` is exactly zero
/// in double precision, so the whole integral is zero.
const ALPHA_UNDERFLOW_LIMIT: f64 = 700.0;

/// `A_k(alpha)` for `k = 0 ..= k_max`.
///
/// Uses the unconditionally stable upward recurrence
/// `A_0 = exp(-alpha)/alpha`, `A_k = (k A_(k-1) + exp(-alpha)) / alpha`.
///
/// Returns all zeros when `alpha` exceeds [`ALPHA_UNDERFLOW_LIMIT`]; that is
/// not an error but the correct double-precision answer.
pub fn auxiliary_a(alpha: f64, k_max: usize) -> Vec<f64> {
    let mut values = vec![0.0; k_max + 1];
    if alpha <= 0.0 || alpha > ALPHA_UNDERFLOW_LIMIT {
        return values;
    }
    let exponential = (-alpha).exp();
    values[0] = exponential / alpha;
    for k in 1..=k_max {
        values[k] = (k as f64 * values[k - 1] + exponential) / alpha;
    }
    values
}

/// `B_k(beta)` for `k = 0 ..= k_max`.
///
/// Picks between the cancellation-free series and the exponential recurrence as
/// described in the module documentation. The recurrence is used only when
/// `|beta|` exceeds both [`BETA_SERIES_LIMIT`] and `k_max`, so the recurrence
/// factor `k / beta` is always below one and errors contract.
pub fn auxiliary_b(beta: f64, k_max: usize) -> Vec<f64> {
    // beta == 0 exactly: the integrand is a bare power, odd powers vanish by
    // symmetry. Handled separately because the recurrence divides by beta and
    // the series would also work but this is exact and free.
    if beta == 0.0 {
        return (0..=k_max)
            .map(|k| {
                if k % 2 == 0 {
                    2.0 / (k as f64 + 1.0)
                } else {
                    0.0
                }
            })
            .collect();
    }

    if beta.abs() > BETA_SERIES_LIMIT && beta.abs() > k_max as f64 {
        return auxiliary_b_by_recurrence(beta, k_max);
    }
    (0..=k_max).map(|k| auxiliary_b_by_series(beta, k)).collect()
}

/// One `B_k(beta)` from the all-positive-terms power series.
///
/// ```text
/// B_k(beta) = 2 * sum_{j >= 0, (k+j) even} (-beta)^j / ( j! (k + j + 1) )
/// ```
///
/// Only `j` of the same parity as `k` contributes, because
/// `integral_-1^1 eta^(k+j) deta` vanishes for odd `k + j`. Every surviving
/// term carries the same sign, so the sum is free of cancellation and the
/// truncation test on the last term is a true error bound.
fn auxiliary_b_by_series(beta: f64, k: usize) -> f64 {
    // Start at the lowest j with the parity of k: j = 0 for even k, j = 1 for
    // odd k. `term` tracks (-beta)^j / j! incrementally.
    let first_j = k % 2;
    let mut j = first_j;
    let mut term = if first_j == 0 { 1.0 } else { -beta };
    let mut total = term / (k + j + 1) as f64;

    for _ in 0..SERIES_MAXIMUM_TERMS {
        // Advance j by two, keeping the parity: multiply by (-beta)^2 and
        // divide by the two new factorial factors.
        let next = j + 2;
        term *= beta * beta / ((next as f64) * (next as f64 - 1.0));
        j = next;
        let contribution = term / (k + j + 1) as f64;
        total += contribution;
        if contribution.abs() <= SERIES_RELATIVE_TOLERANCE * total.abs() {
            break;
        }
    }
    2.0 * total
}

/// `B_k(beta)` by the exponential upward recurrence.
///
/// ```text
/// B_0 = ( exp(beta) - exp(-beta) ) / beta
/// B_k = ( (-1)^k exp(beta) - exp(-beta) + k B_(k-1) ) / beta
/// ```
///
/// Only called when `|beta| > k_max`, so `|k / beta| < 1` and any error in
/// `B_(k-1)` is attenuated rather than magnified.
fn auxiliary_b_by_recurrence(beta: f64, k_max: usize) -> Vec<f64> {
    let mut values = vec![0.0; k_max + 1];
    let positive = beta.exp();
    let negative = (-beta).exp();
    values[0] = (positive - negative) / beta;
    for k in 1..=k_max {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        values[k] = (sign * positive - negative + k as f64 * values[k - 1]) / beta;
    }
    values
}

/// Both auxiliary tables for one centre pair, evaluated together.
///
/// A two-centre integral over a shell pair reuses the same `alpha` and `beta`
/// for every component, so the tables are built once and shared.
#[derive(Debug, Clone)]
pub struct AuxiliaryTables {
    /// `A_k(alpha)` indexed by `k`.
    pub a: Vec<f64>,
    /// `B_k(beta)` indexed by `k`.
    pub b: Vec<f64>,
}

impl AuxiliaryTables {
    /// Builds both tables up to `k_max` for the given centre separation and
    /// exponents.
    ///
    /// `separation` is the internuclear distance in bohr.
    pub fn new(separation: f64, zeta_a: f64, zeta_b: f64, k_max: usize) -> Self {
        let half = 0.5 * separation;
        let alpha = half * (zeta_a + zeta_b);
        let beta = half * (zeta_a - zeta_b);
        Self {
            a: auxiliary_a(alpha, k_max),
            b: auxiliary_b(beta, k_max),
        }
    }
}
