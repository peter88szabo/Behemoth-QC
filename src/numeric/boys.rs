// numerics/boys.rs
//! Boys function F_m(T) = ∫₀¹ exp(-T t²) t^{2m} dt, tuned for quantum-chemistry kernels.
//!
//! Public API
//! ----------
//! - `boys_scalar(m, t) -> f64`
//! - `boys_sequence(mmax, t, out)` fills `out[0..=mmax]` with F_0..F_mmax
//!
//! Strategy
//! --------
//! Two regimes, chosen so that **no step ever subtracts two comparable numbers**:
//!
//! * `T <= 40`: interpolate every requested order from a compact table using
//!   the Taylor relation in the Boys-function order. This route requires no
//!   exponential evaluation in the primitive-quartet loop. Orders beyond the
//!   table are seeded by the everywhere-convergent all-positive-terms series
//!   and then obtained by a stable downward recurrence.
//!
//! * `T > 40`: erf(sqrt(T)) = 1 to better than 1e-18 (erfc(6.32) ~ 4e-19), so
//!       F_0(T) = (1/2) sqrt(pi/T)
//!   is exact in double precision, and we sweep **upward** with
//!       F_m = [(2m-1) F_{m-1} - e^{-T}] / (2T).
//!   In this regime F_m ~ (2m-1)!!/2^{m+1} sqrt(pi) T^{-m-1/2}, hence
//!   (2m-1)F_{m-1}/(2T F_m) -> 1: the e^{-T} term is a tiny correction and the
//!   recursion is perfectly conditioned.
//!
//! Accuracy: ~1e-15 relative for m <= 32 over the whole range T >= 0
//! (verified against the incomplete gamma function in extended precision).
//!
//! Note: this module deliberately has **no dependency on `erf`**. The
//! Abramowitz–Stegun 7.1.26 rational approximation (abs. error ~1.5e-7) is far
//! too inaccurate to seed any Boys recursion.

const SQRT_PI: f64 = 1.772_453_850_905_516_027_298_167_483_34_f64;

/// At or below this boundary the tabulated Taylor route is used for supported
/// orders; above it the closed-form zeroth order and upward recurrence are used.
const T_SWITCH: f64 = 40.0;
/// Relative cutoff for the power series.
const EPS_SER: f64 = 1.0e-17;
/// Hard cap on series terms (T = 40 needs ~130).
const MAX_SER: usize = 600;

/// Reciprocals of odd integers. Keeping these values in a table removes the
/// division from the power-series loop, which is called for every grid point
/// during the one-time table construction and remains the fallback for orders
/// above the tabulated range.
const N_INV_ODD: usize = MAX_SER + 96;
static INV_ODD: [f64; N_INV_ODD] = {
    let mut reciprocals = [0.0_f64; N_INV_ODD];
    let mut order = 0;
    while order < N_INV_ODD {
        reciprocals[order] = 1.0 / (2 * order + 1) as f64;
        order += 1;
    }
    reciprocals
};

// ---------------------------------------------------------------------------
// Pretabulated grid and Taylor expansion
// ---------------------------------------------------------------------------

/// Distance between adjacent tabulation points.
const GRID_SPACING: f64 = 0.1;
const INVERSE_GRID_SPACING: f64 = 10.0;

/// The extra grid point protects nearest-point rounding at the upper boundary.
const NUMBER_OF_GRID_POINTS: usize = (T_SWITCH * INVERSE_GRID_SPACING) as usize + 2;

/// Number of Taylor terms, including the zeroth-order value. At the largest
/// displacement of 0.05 the first omitted coefficient is at the level of
/// double-precision roundoff.
const NUMBER_OF_TAYLOR_TERMS: usize = 8;

/// Reciprocals of the Horner denominators used by the tabulated expansion.
///
/// Dividing by the small integer term index is not converted to a reciprocal
/// multiplication by the compiler, because that transformation is inexact in
/// binary floating point and no fast-math relaxation is enabled. The tabulated
/// route is evaluated once per Boys order for every primitive quartet, so
/// those divisions are among the most frequently executed instructions in the
/// whole program. Multiplying by a stored reciprocal perturbs each Taylor
/// correction by at most one unit in the last place, far below the truncation
/// error of the expansion itself; the worst deviation from an independent
/// positive-term reference series is unchanged at 3.4e-15.
static TAYLOR_TERM_INVERSE: [f64; NUMBER_OF_TAYLOR_TERMS] = {
    let mut reciprocals = [0.0_f64; NUMBER_OF_TAYLOR_TERMS];
    let mut term = 1;
    while term < NUMBER_OF_TAYLOR_TERMS {
        reciprocals[term] = 1.0 / term as f64;
        term += 1;
    }
    reciprocals
};

/// Highest order accelerated by the table. This covers the angular momenta
/// supported by the current molecular integral engines with room to spare.
pub const MAX_ORDER: usize = 32;

/// Additional orders are stored because the Taylor expansion of order m uses
/// Boys functions at orders m through m plus seven.
const NUMBER_OF_STORED_ORDERS: usize = MAX_ORDER + NUMBER_OF_TAYLOR_TERMS;

/// Grid-major Boys values. The table is initialized on its first use so it does
/// not increase executable size or affect calculations that need no Coulomb
/// integrals.
static TABLE: std::sync::OnceLock<Box<[f64]>> = std::sync::OnceLock::new();

fn table() -> &'static [f64] {
    TABLE.get_or_init(|| {
        let mut values = vec![0.0_f64; NUMBER_OF_GRID_POINTS * NUMBER_OF_STORED_ORDERS];

        for grid_index in 0..NUMBER_OF_GRID_POINTS {
            let argument = grid_index as f64 * GRID_SPACING;
            let row_start = grid_index * NUMBER_OF_STORED_ORDERS;

            if argument == 0.0 {
                values[row_start..row_start + NUMBER_OF_STORED_ORDERS]
                    .copy_from_slice(&INV_ODD[..NUMBER_OF_STORED_ORDERS]);
                continue;
            }

            // Only the highest order needs the positive-term series. All lower
            // orders follow from a stable downward recurrence. This changes the
            // initialization from one series per table entry to one per grid
            // point.
            let highest_order = NUMBER_OF_STORED_ORDERS - 1;
            values[row_start + highest_order] = boys_series(highest_order, argument);
            let exponential = (-argument).exp();
            let twice_argument = 2.0 * argument;
            for order in (1..=highest_order).rev() {
                values[row_start + order - 1] =
                    (twice_argument * values[row_start + order] + exponential) * INV_ODD[order - 1];
            }
        }

        values.into_boxed_slice()
    })
}

/// Cached access to the immutable Boys interpolation table.
///
/// ERI builders evaluate a very large number of primitive quartets. Holding
/// this small handle for a shell block avoids repeating the lazy-table
/// synchronization check for every primitive while retaining the same public
/// scalar and sequence functions for ordinary callers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoysEvaluator {
    values: &'static [f64],
}

impl BoysEvaluator {
    #[inline]
    pub(crate) fn new() -> Self {
        Self { values: table() }
    }

    /// Evaluates F0 using the already resolved interpolation table.
    #[inline(always)]
    pub(crate) fn f0(self, argument: f64) -> f64 {
        if argument <= 0.0 {
            1.0
        } else if argument <= T_SWITCH {
            let grid_index = (argument * INVERSE_GRID_SPACING + 0.5) as usize;
            let displacement = argument - grid_index as f64 * GRID_SPACING;
            boys_tabulated_from_grid(self.values, grid_index, 0, displacement)
        } else {
            0.5 * SQRT_PI / argument.sqrt()
        }
    }

    /// Evaluates the ERI-focused sequence using the resolved table.
    #[inline(always)]
    pub(crate) fn sequence_eri(self, mmax: usize, t: f64, out: &mut [f64]) {
        boys_sequence_eri_with_table(mmax, t, out, Some(self.values));
    }
}

impl Default for BoysEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluates one Boys order between zero and the table boundary by expanding
/// around the nearest grid point.
#[inline]
fn boys_tabulated(order: usize, argument: f64) -> f64 {
    let grid_index = (argument * INVERSE_GRID_SPACING + 0.5) as usize;
    let displacement = argument - grid_index as f64 * GRID_SPACING;
    boys_tabulated_from_grid(table(), grid_index, order, displacement)
}

/// Evaluates one tabulated order when the nearest grid point and table address
/// have already been resolved by the sequence driver.
#[inline(always)]
fn boys_tabulated_from_grid(
    values: &[f64],
    grid_index: usize,
    order: usize,
    displacement: f64,
) -> f64 {
    let row_start = grid_index * NUMBER_OF_STORED_ORDERS + order;
    let row = &values[row_start..row_start + NUMBER_OF_TAYLOR_TERMS];

    // Horner evaluation of
    // F_m - d F_m+1 + d² F_m+2 / 2! - ...
    // uses seven multiply-add stages and no exponential or division.
    let mut value = row[NUMBER_OF_TAYLOR_TERMS - 1];
    for power in (1..NUMBER_OF_TAYLOR_TERMS).rev() {
        value = row[power - 1] - displacement * value * TAYLOR_TERM_INVERSE[power];
    }
    value
}

/// Evaluates the zeroth-order Boys function without constructing a sequence.
#[inline]
pub fn boys_f0(argument: f64) -> f64 {
    if argument <= 0.0 {
        1.0
    } else if argument <= T_SWITCH {
        boys_tabulated(0, argument)
    } else {
        0.5 * SQRT_PI / argument.sqrt()
    }
}

/// Compute a single Boys value F_m(T).
#[inline]
pub fn boys_scalar(m: usize, t: f64) -> f64 {
    let mut buf = [0.0f64; 64]; // plenty for typical m <= 63; grow if needed
    assert!(m < buf.len(), "boys_scalar: m={m} exceeds the stack buffer");
    boys_sequence(m, t, &mut buf[..=m]);
    buf[m]
}

/// Fill `out[0..=mmax]` with F_0(T)..F_mmax(T).
#[inline]
pub fn boys_sequence(mmax: usize, t: f64, out: &mut [f64]) {
    boys_sequence_with_table(mmax, t, out, None);
}

#[inline(always)]
fn boys_sequence_with_table(mmax: usize, t: f64, out: &mut [f64], cached_table: Option<&[f64]>) {
    assert!(
        out.len() >= mmax + 1,
        "out buffer too small for mmax={mmax}"
    );
    assert!(
        mmax + MAX_SER + 2 < N_INV_ODD,
        "mmax={mmax} exceeds the supported Boys series order"
    );

    // ---- edge cases -------------------------------------------------------
    if t.is_nan() {
        out[..=mmax].fill(f64::NAN);
        return;
    }
    if t.is_infinite() && t.is_sign_positive() {
        out[..=mmax].fill(0.0);
        return;
    }
    if t <= 0.0 {
        // T -> 0 (and defensively any negative input): F_m(0) = 1/(2m+1)
        for m in 0..=mmax {
            out[m] = INV_ODD[m];
        }
        return;
    }

    if t <= T_SWITCH {
        if mmax <= MAX_ORDER {
            // Resolve the grid position and the OnceLock only once for the
            // complete sequence. Direct table evaluation avoids the exponential
            // required by a downward recurrence in every primitive quartet.
            let grid_index = (t * INVERSE_GRID_SPACING + 0.5) as usize;
            let displacement = t - grid_index as f64 * GRID_SPACING;
            let values = match cached_table {
                Some(values) => values,
                None => table(),
            };
            for order in 0..=mmax {
                out[order] = boys_tabulated_from_grid(values, grid_index, order, displacement);
            }
            return;
        }

        // Orders outside the accelerated range retain the stable reference
        // route: seed the highest order from the positive-term series and sweep
        // downward without subtractive cancellation.
        out[mmax] = boys_series(mmax, t);
        let et = (-t).exp();
        let two_t = 2.0 * t;
        for m in (1..=mmax).rev() {
            out[m - 1] = (two_t * out[m] + et) * INV_ODD[m - 1];
        }
    } else {
        // ---- exact F_0, then sweep upward ---------------------------------
        out[0] = 0.5 * SQRT_PI / t.sqrt();
        if mmax == 0 {
            return;
        }
        let et = (-t).exp();
        let inv_two_t = 0.5 / t;
        for m in 1..=mmax {
            out[m] = ((2 * m - 1) as f64 * out[m - 1] - et) * inv_two_t;
        }
    }
}

/// ERI-focused Boys sequence with a high-argument asymptotic fast path.
///
/// For orders through nine, omitting the exponentially small correction at
/// arguments of sixty and above changes the highest-order value by less than
/// double-precision roundoff. This range covers the present optimized ERI
/// kernels and common s through d shell quartets. Higher orders retain the
/// fully general sequence evaluator.
#[inline]
pub fn boys_sequence_eri(mmax: usize, t: f64, out: &mut [f64]) {
    boys_sequence_eri_with_table(mmax, t, out, None);
}

#[inline(always)]
fn boys_sequence_eri_with_table(
    mmax: usize,
    t: f64,
    out: &mut [f64],
    cached_table: Option<&[f64]>,
) {
    const ASYMPTOTIC_ARGUMENT: f64 = 60.0;
    const MAX_ASYMPTOTIC_ORDER: usize = 9;

    if t >= ASYMPTOTIC_ARGUMENT && t.is_finite() && mmax <= MAX_ASYMPTOTIC_ORDER {
        assert!(
            out.len() >= mmax + 1,
            "out buffer too small for mmax={mmax}"
        );
        out[0] = 0.5 * SQRT_PI / t.sqrt();
        let inverse_twice_t = 0.5 / t;
        for order in 1..=mmax {
            out[order] = (2 * order - 1) as f64 * out[order - 1] * inverse_twice_t;
        }
        return;
    }

    boys_sequence_with_table(mmax, t, out, cached_table);
}

/// F_m(T) from the all-positive-terms series
/// F_m(T) = e^{-T} Σ_k (2T)^k (2m-1)!!/(2m+2k+1)!!,
/// summed with a ratio update: term_{k+1} = term_k * 2T/(2m+2k+3).
#[inline]
fn boys_series(m: usize, t: f64) -> f64 {
    let two_t = 2.0 * t;
    let mut term = INV_ODD[m]; // k = 0
    let mut sum = term;
    let mut k = 0usize;
    loop {
        term *= two_t * INV_ODD[m + k + 1];
        sum += term;
        k += 1;
        if term < sum * EPS_SER || k > MAX_SER {
            break;
        }
    }
    sum * (-t).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_to_zero_limit() {
        let mut f = [0.0; 8];
        boys_sequence(7, 0.0, &mut f);
        for m in 0..=7 {
            let refv = 1.0 / (2.0 * m as f64 + 1.0);
            assert!((f[m] - refv).abs() < 1e-15, "m={m} got {} ref {refv}", f[m]);
        }
    }

    #[test]
    fn monotone_and_positive() {
        for &t in &[1e-10, 1e-4, 0.3, 1.0, 5.0, 20.0, 39.0, 41.0, 100.0, 1.0e4] {
            let mut f = [0.0; 24];
            boys_sequence(23, t, &mut f);
            for m in 0..=23 {
                assert!(f[m] > 0.0, "t={t} m={m} -> {}", f[m]);
            }
            for m in 1..=23 {
                assert!(f[m] < f[m - 1], "t={t}: F_m must decrease with m");
            }
            // F_m(T) <= 1/(2m+1)                                     (9.8.7)
            for m in 0..=23 {
                assert!(f[m] <= 1.0 / (2.0 * m as f64 + 1.0) * (1.0 + 1e-14));
            }
        }
    }

    /// Reference values from the incomplete gamma function, 40-digit arithmetic.
    #[test]
    fn reference_values() {
        // (t, m, F_m(t))
        let refs: &[(f64, usize, f64)] = &[
            (1.0e-6, 0, 0.99999966666676667),
            (1.0e-6, 2, 0.1999998571429127),
            (1.0e-6, 12, 0.039999962962980204),
            (1.0e-2, 2, 0.19857696900746478),
            (1.0e-1, 4, 0.10239394707106532),
            (1.0, 0, 0.74682413281242703),
            (1.0, 8, 0.024155294145404171),
            (3.0, 12, 0.0025471988367864887),
            (10.0, 4, 0.00018061943636439907),
            (21.0, 0, 0.19339056992497953),
            (21.0, 12, 1.9933156671695287e-9),
            (50.0, 8, 2.5404990891917259e-11),
            (100.0, 12, 6.8421682732782929e-18),
        ];
        for &(t, m, want) in refs {
            let got = boys_scalar(m, t);
            let rel = (got - want).abs() / want;
            assert!(rel < 5e-14, "F_{m}({t}) = {got}, want {want}, rel {rel:e}");
        }
    }

    #[test]
    fn recurrence_consistency() {
        // (2m+1) F_m = 2T F_{m+1} + e^{-T}                          (9.8.13)
        for &t in &[1e-8, 0.05, 0.7, 4.0, 19.0, 39.9, 40.1, 80.0] {
            let mut f = [0.0; 20];
            boys_sequence(19, t, &mut f);
            let et = (-t).exp();
            for m in 0..19 {
                let lhs = (2 * m + 1) as f64 * f[m];
                let rhs = 2.0 * t * f[m + 1] + et;
                assert!(
                    (lhs - rhs).abs() < 1e-13 * lhs.abs().max(1e-300),
                    "t={t} m={m}: {lhs} vs {rhs}"
                );
            }
        }
    }

    #[test]
    fn scalar_vs_seq_match() {
        for &t in &[1e-12, 1e-6, 1e-3, 0.1, 1.0, 10.0, 39.0, 100.0] {
            for m in 0..=12 {
                let s = boys_scalar(m, t);
                let mut arr = vec![0.0; m + 1];
                boys_sequence(m, t, &mut arr);
                assert!((s - arr[m]).abs() <= 1e-15 * s.abs());
            }
        }
    }

    #[test]
    fn tabulated_sequence_matches_positive_term_reference() {
        // The original positive-term series remains an independent in-module
        // reference for the accelerated table. Include grid midpoints and both
        // sides of the tabulated-domain boundary, where interpolation and route
        // selection are most sensitive.
        let arguments = [
            1.0e-14,
            0.049_999_999_999,
            0.05,
            0.050_000_000_001,
            0.73,
            7.95,
            19.95,
            39.949_999_999_999,
            39.95,
            39.999_999_999_999,
            40.0,
        ];

        for &argument in &arguments {
            let mut values = [0.0; MAX_ORDER + 1];
            boys_sequence(MAX_ORDER, argument, &mut values);
            for order in 0..=MAX_ORDER {
                let reference = boys_series(order, argument);
                let relative_error = (values[order] - reference).abs() / reference.abs();
                assert!(
                    relative_error < 5.0e-14,
                    "F_{order}({argument}) relative error {relative_error:e}"
                );
            }
        }
    }

    #[test]
    fn direct_f0_matches_sequence() {
        for &argument in &[0.0, 1.0e-12, 0.05, 1.0, 20.0, 39.95, 40.0, 41.0, 100.0] {
            let mut sequence = [0.0];
            boys_sequence(0, argument, &mut sequence);
            assert_eq!(boys_f0(argument), sequence[0]);
        }
    }
    #[test]
    fn eri_high_argument_fast_path_matches_general_sequence() {
        for &argument in &[60.0, 70.0, 100.0, 1.0e4] {
            for maximum_order in 0..=9 {
                let mut reference = [0.0; 10];
                let mut fast = [0.0; 10];
                boys_sequence(maximum_order, argument, &mut reference);
                boys_sequence_eri(maximum_order, argument, &mut fast);
                for order in 0..=maximum_order {
                    let tolerance = 3.0e-15 * reference[order].abs().max(1.0e-300);
                    assert!(
                        (fast[order] - reference[order]).abs() <= tolerance,
                        "F_{order}({argument}) differs: fast {} reference {}",
                        fast[order],
                        reference[order]
                    );
                }
            }
        }
    }
}
