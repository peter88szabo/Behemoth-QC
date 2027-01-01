//! Stability thresholds and static particle-hole exchange ring coefficients.
//!
//! For an RHF reference and the antisymmetrised kernel scaled by `l`, the
//! phRPAx matrices are `A = D + l A'`, `B = l B'`, with (closed shell)
//!
//! ```text
//! J_ia,jb = (ia|jb),  K1_ia,jb = (ij|ab),  K2_ia,jb = (ib|ja)
//! singlet: A' = 2J - K1, B' = 2J - K2;   triplet: A' = -K1, B' = -K2
//! (A + B) = D + l M+,  (A - B) = D + l M-
//! M+_S = 4J - K1 - K2,  M+_T = -K1 - K2,  M- = K2 - K1 (both spins)
//! ```
//!
//! For the phRPAx roots of `(A - B)(A + B)`, the candidate zero-frequency
//! thresholds in `l` occur when one factor is singular at `l = -1/mu` for an
//! eigenvalue `mu` of `D^(-1/2) M D^(-1/2)`. `M+_T` and `M-` are negative
//! semidefinite, so they only give singularities at positive coupling (front
//! doors, the triplet, singlet and complex stability numbers of the RHF
//! reference); `M+_S <= 4J`, so its back-door eigenvalue never exceeds the
//! direct `rho`. The static radius estimate is
//! `R_x = 1 / max(rho_bd, tau_S, tau_T, tau_-)`. The coefficients come from
//! the ring-CCD recursion in each channel with the prefactors 1/4 (singlet)
//! and 3/4 (triplet), whose second order is the MP2 energy (McLachlan-Ball;
//! Angyan et al. 2011).

use anyhow::Result;
use ndarray::Array2;
use ndarray_linalg::{EigValsh, Eigh, UPLO};

use super::plasmon::plasmon_energy;
use super::ring_ccd::ring_ccd_series;
use crate::numeric::tensor_contractions::row_major_gemm;

/// `J`, `K1` and `K2` over transitions `(i a)`, `i` slowest.
pub(super) struct ExchangeIntegrals {
    pub j: Array2<f64>,
    pub k1: Array2<f64>,
    pub k2: Array2<f64>,
}

/// From whitened factors `B_ov` `(o v, P)`, `B_oo` `(o o, P)`, `B_vv` `(v v, P)`.
pub(super) fn exchange_integrals(
    b_ov: &Array2<f64>,
    b_oo: &Array2<f64>,
    b_vv: &Array2<f64>,
    o: usize,
    v: usize,
) -> ExchangeIntegrals {
    let gram = |left: &Array2<f64>, right: &Array2<f64>| {
        let (m, k) = left.dim();
        let n = right.nrows();
        let (left, right) = (left.as_standard_layout(), right.as_standard_layout());
        let mut out = Array2::<f64>::zeros((m, n));
        row_major_gemm(
            false,
            true,
            m,
            n,
            k,
            1.0,
            left.as_slice().expect("standard layout"),
            k,
            right.as_slice().expect("standard layout"),
            k,
            0.0,
            out.as_slice_mut().expect("standard layout"),
            n,
        );
        out
    };
    let j = gram(b_ov, b_ov);
    let ooxvv = gram(b_oo, b_vv); // (ij|ab) as [(i,j), (a,b)]
    let n = o * v;
    let k1 = Array2::from_shape_fn((n, n), |(p, q)| {
        let (i, a, jj, b) = (p / v, p % v, q / v, q % v);
        ooxvv[(i * o + jj, a * v + b)]
    });
    let k2 = Array2::from_shape_fn((n, n), |(p, q)| {
        let (i, a, jj, b) = (p / v, p % v, q / v, q % v);
        j[(i * v + b, jj * v + a)]
    });
    ExchangeIntegrals { j, k1, k2 }
}

#[derive(Clone, Debug)]
pub struct ExchangeAnalysis {
    /// Largest eigenvalue of `D^(-1/2) M+_S D^(-1/2)`: the back door.
    pub mu_max_singlet: f64,
    pub rho_back_door: f64,
    /// Front doors: minus the lowest eigenvalues of `M+_S`, `M+_T`, `M-`.
    pub tau_singlet: f64,
    pub tau_triplet: f64,
    pub tau_minus: f64,
    pub rho_x: f64,
    /// `back` or `front`.
    pub door: &'static str,
    pub regime: &'static str,
    /// Checks: `M+_T`, `M-` negative semidefinite, `mu_max <= rho`.
    pub max_eigenvalue_triplet: f64,
    pub max_eigenvalue_minus: f64,
    pub mu_max_below_rho: bool,
    /// `(xi, mu_max singlet, tau_S, tau_T)` with the exchange integrals scaled by `xi`.
    pub exchange_flow: Vec<(f64, f64, f64, f64)>,
    /// RI-MP2 from the same factors, `-sum J (2J - K2) / (D_p + D_q)`.
    pub e_mp2: f64,
    /// `1/4 S + 3/4 T` plasmon energy (`None` if a channel is unstable).
    pub e_rpax: Option<f64>,
    /// Singlet and triplet `(sum Omega - tr A) / 2`, for comparison with
    /// Behemoth's phRPAx plasmon channels.
    pub channel_plasmon: [Option<f64>; 2],
    /// `E_x^(m)` of the ring-CCD recursion with exchange, `m = 2..`.
    pub series: Vec<f64>,
    pub rho_x_domb_sykes: Option<f64>,
    /// `(|E^(M) / E^(M-2)|)^(1/2) (M / (M-2))^(3/4)` at the top order `M`:
    /// insensitive to the interference of a back door and a front door of
    /// nearly equal radius, which makes successive ratios oscillate.
    pub rho_x_two_step: Option<f64>,
    pub signs: String,
    /// `(l, lowest singlet Omega^2, lowest triplet Omega^2)`.
    pub coupling_scan: Vec<(f64, f64, f64)>,
}

/// `D^(-1/2) M D^(-1/2)` eigenvalues, ascending.
fn scaled_spectrum(gaps: &[f64], m: &Array2<f64>) -> Result<Vec<f64>> {
    let root: Vec<f64> = gaps.iter().map(|d| 1.0 / d.sqrt()).collect();
    let scaled = Array2::from_shape_fn(m.dim(), |(p, q)| root[p] * m[(p, q)] * root[q]);
    Ok(scaled.eigvalsh(UPLO::Upper)?.to_vec())
}

/// Lowest `Omega^2` of `(A - B)^(1/2) (A + B) (A - B)^(1/2)` with
/// `A +- B = D + l M+-`; NaN when `A - B` is not positive definite.
fn lowest_squared_frequency(
    gaps: &[f64],
    plus: &Array2<f64>,
    minus: &Array2<f64>,
    lambda: f64,
) -> Result<f64> {
    let shifted = |m: &Array2<f64>| {
        let mut out = m * lambda;
        for (p, d) in gaps.iter().enumerate() {
            out[(p, p)] += d;
        }
        out
    };
    let (values, vectors) = shifted(minus).eigh(UPLO::Upper)?;
    if values[0] <= 0.0 {
        return Ok(f64::NAN);
    }
    let root = Array2::from_shape_fn(vectors.dim(), |(p, k)| vectors[(p, k)] * values[k].sqrt())
        .dot(&vectors.t());
    Ok(root.dot(&shifted(plus)).dot(&root).eigvalsh(UPLO::Upper)?[0])
}

pub(super) fn exchange_analysis(
    gaps: &[f64],
    integrals: &ExchangeIntegrals,
    rho: f64,
    series_order: Option<usize>,
) -> Result<ExchangeAnalysis> {
    let ExchangeIntegrals { j, k1, k2 } = integrals;
    let exchange_sum = k1 + k2;
    let singlet_plus = &(j * 4.0) - &exchange_sum;
    let triplet_plus = -&exchange_sum;
    let minus = k2 - k1;
    let s = scaled_spectrum(gaps, &singlet_plus)?;
    let t = scaled_spectrum(gaps, &triplet_plus)?;
    let m = scaled_spectrum(gaps, &minus)?;
    let mu_max_singlet = *s.last().expect("spectrum");
    let rho_back_door = mu_max_singlet.max(0.0);
    let (tau_singlet, tau_triplet, tau_minus) = (-s[0], -t[0], -m[0]);
    let rho_x = rho_back_door
        .max(tau_singlet)
        .max(tau_triplet)
        .max(tau_minus);
    let door = if rho_x == rho_back_door {
        "back"
    } else {
        "front"
    };
    let regime = if tau_singlet.max(tau_triplet).max(tau_minus) >= 1.0 {
        "III (positive coupling instability at or before physical coupling)"
    } else if rho_back_door > 1.0 {
        "I (back door survives exchange)"
    } else if rho_x < 1.0 && rho > 1.0 {
        "II (converges with exchange, direct series diverges)"
    } else if rho_x < 1.0 {
        "both series converge"
    } else {
        "boundary at negative coupling"
    };

    let mut exchange_flow = Vec::new();
    for step in 0..=10 {
        let xi = step as f64 / 10.0;
        let scaled_exchange = &exchange_sum * xi;
        let fs = scaled_spectrum(gaps, &(&(j * 4.0) - &scaled_exchange))?;
        let ft = scaled_spectrum(gaps, &(-&scaled_exchange))?;
        exchange_flow.push((xi, *fs.last().expect("spectrum"), -fs[0], -ft[0]));
    }

    let n = gaps.len();
    let mut e_mp2 = 0.0;
    for p in 0..n {
        for q in 0..n {
            e_mp2 -= j[(p, q)] * (2.0 * j[(p, q)] - k2[(p, q)]) / (gaps[p] + gaps[q]);
        }
    }
    let singlet_a = &(j * 2.0) - k1;
    let singlet_b = &(j * 2.0) - k2;
    let triplet_a = -k1;
    let triplet_b = -k2;
    let singlet = plasmon_energy(gaps, &singlet_a, &singlet_b, 0.5)?;
    let triplet = plasmon_energy(gaps, &triplet_a, &triplet_b, 0.5)?;
    let e_rpax = match (singlet, triplet) {
        (Some(s), Some(t)) => Some(0.5 * s + 1.5 * t),
        _ => None,
    };

    let (series, rho_x_domb_sykes, rho_x_two_step, signs) = match series_order {
        Some(order) if order >= 2 => {
            let es = ring_ccd_series(gaps, &singlet_a, &singlet_b, 0.25, order);
            let et = ring_ccd_series(gaps, &triplet_a, &triplet_b, 0.75, order);
            let series: Vec<f64> = es.iter().zip(&et).map(|(a, b)| a + b).collect();
            let signs = series[order.saturating_sub(9).max(2)..]
                .iter()
                .map(|&e| {
                    if e > 0.0 {
                        '+'
                    } else if e < 0.0 {
                        '-'
                    } else {
                        '0'
                    }
                })
                .collect();
            let (ds, two_step) = ratio_estimates(&series);
            (series, ds, two_step, signs)
        }
        _ => (Vec::new(), None, None, String::new()),
    };

    let mut lambdas = vec![-0.5, 0.0, 0.5, 1.0];
    if mu_max_singlet > 0.0 {
        lambdas.extend([-0.99 / mu_max_singlet, -1.01 / mu_max_singlet]);
    }
    if tau_triplet > 0.0 {
        lambdas.extend([0.99 / tau_triplet, 1.01 / tau_triplet]);
    }
    lambdas.sort_by(f64::total_cmp);
    let mut coupling_scan = Vec::new();
    for lambda in lambdas {
        coupling_scan.push((
            lambda,
            lowest_squared_frequency(gaps, &singlet_plus, &minus, lambda)?,
            lowest_squared_frequency(gaps, &triplet_plus, &minus, lambda)?,
        ));
    }

    Ok(ExchangeAnalysis {
        mu_max_singlet,
        rho_back_door,
        tau_singlet,
        tau_triplet,
        tau_minus,
        rho_x,
        door,
        regime,
        max_eigenvalue_triplet: *t.last().expect("spectrum"),
        max_eigenvalue_minus: *m.last().expect("spectrum"),
        mu_max_below_rho: mu_max_singlet <= rho + 1.0e-10,
        exchange_flow,
        e_mp2,
        e_rpax,
        channel_plasmon: [singlet, triplet],
        series,
        rho_x_domb_sykes,
        rho_x_two_step,
        signs,
        coupling_scan,
    })
}

/// Fit the last eight signed ratios against 1/(m+1). Alternating or
/// vanishing coefficients can make one estimator undefined independently.
fn ratio_estimates(series: &[f64]) -> (Option<f64>, Option<f64>) {
    if series.len() < 13 {
        return (None, None);
    }
    let top = series.len() - 1;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0., 0., 0., 0.);
    for m in top - 8..top {
        let x = 1.0 / (m + 1) as f64;
        let y = series[m + 1] / series[m];
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    let intercept = ((sy * sxx - sx * sxy) / (8. * sxx - sx * sx)).abs();
    let two_step =
        (series[top] / series[top - 2]).abs().sqrt() * (top as f64 / (top - 2) as f64).powf(0.75);
    (
        intercept.is_finite().then_some(intercept),
        two_step.is_finite().then_some(two_step),
    )
}
