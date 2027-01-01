//! Fourier profiles and positive-photon moments for thermal harmonic
//! bands. All times and wavenumbers in the transform refer to *vibration*
//! only. The electronic 0-0 origin is restored after the FFT. This avoids
//! sampling the optical carrier and makes alias tests independent of its
//! nonintegral location on the Fourier grid.

use super::LIGHT_SPEED_AU;
use super::{
    correlation::{Buffer, Correlation},
    BandKind, HarmonicMap, OpticalMoment, CM1_TO_AU,
};
use crate::numeric::complex_linalg::Complex as C;
use anyhow::{bail, ensure, Context, Result};
use rustfft::FftPlanner;
use std::f64::consts::PI;

const TIME_S: f64 = 2.418_884_326_586_4e-17;
const MAX_GRID: usize = 524288;

/// Physical and numerical choices of the time-domain solver. Sigma is
/// the Gaussian standard deviation, not the FWHM. It broadens dipole
/// *weights* before frequency weighting. Electronic sublevels and
/// electronic-state populations are not thermally reweighted by this job.
#[derive(Clone, Copy, Debug)]
pub struct CorrelationOptions {
    pub temperature_k: f64,
    pub sigma_cm1: f64,
    /// Optional fixed half-width of the transform about the origin.
    /// Automatic expansion is preferred. A specified window must pass
    /// the very same exponential-moment test as an automatic window.
    pub half_span_cm1: Option<f64>,
}

/// Spectrum on a grid of positive photon frequencies. Densities are per
/// cm^-1. Multiplying the third column by the grid spacing and summing
/// yields the reported profile integral. No area fit or clipping of
/// individual FFT bins. Tiny negative quadrature weight is diagnosed.
#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct CorrelationProfile {
    pub samples: Vec<[f64; 3]>,
    pub points: usize,
    pub step_cm1: f64,
    pub half_span_cm1: f64,
    pub closure: f64,
    pub zero_time_error: f64,
    pub negative_weight: f64,
    pub excluded_weight: f64,
    pub wrap_weight_bound: f64,
    pub profile_integral: f64,
    pub narrow_line_estimate: f64,
    /// Absolute upper bound on the positive-threshold effect of Gaussian
    /// broadening in the estimated narrow-line moment, in f or s^-1.
    /// It does not bound numerical errors or the electronic model.
    pub threshold_bound: f64,
}

/// Chernoff bound on integrated Gaussian-broadened dipole weight
/// outside [-span,span]. For either sign, E exp(u xi) = C(iu).
/// Search a geometric sequence of real tilts. Skip divergent moments
/// and use only values on the positive-definite integration contour.
fn tails(c: &Correlation, b: &mut Buffer, span: f64, sigma: f64) -> f64 {
    if c.closure == 0. {
        return 0.;
    }
    let mut total = 0.;
    for sign in [-1., 1.] {
        let mut best = c.closure;
        for m in 0..28 {
            let u = (3. / span) * 1.25_f64.powi(m);
            if u * sigma > 12. {
                break;
            }
            let Some(z) = c.at(b, C::new(0., sign * u)) else {
                break;
            };
            if z.re <= 0. || z.im.abs() > 1e-8 * z.re {
                break;
            }
            let bound = (z.re.ln() - u * span + 0.5 * (sigma * u).powi(2)).exp();
            best = best.min(bound);
            if best < 1e-14 * c.closure {
                break;
            }
        }
        total += best;
    }
    total
}

/// Use at least 3.5 points per Gaussian standard deviation. At the
/// Nyquist time the magnitude of the damped correlation is at most
/// exp[-(3.5 pi)^2/2] times the zero-time norm. The sum of both spectral
/// tails is checked independently. The grid guards also bound storage.
fn grid(c: &Correlation, b: &mut Buffer, o: CorrelationOptions) -> Result<(usize, f64, f64)> {
    let sigma = o.sigma_cm1;
    ensure!(
        sigma.is_finite() && sigma > 0.,
        "gaussian_cm1 must be positive"
    );
    let mut span = o.half_span_cm1.unwrap_or((16. * sigma).max(8192.));
    ensure!(
        span.is_finite() && span > 0.,
        "invalid correlation half span"
    );
    loop {
        let target = (7. * span / sigma).ceil();
        ensure!(target<=MAX_GRID as f64,"thermal transform exceeds {MAX_GRID} points. Use a larger gaussian_cm1 or inspect soft modes");
        let n = (target as usize).max(256).next_power_of_two();
        let bound = tails(c, b, span, sigma);
        if bound <= c.closure * 1e-11 {
            return Ok((n, span, bound));
        }
        if o.half_span_cm1.is_some() {
            bail!(
                "half_span_cm1 too small for the harmonic band. Remove the override or increase it"
            );
        }
        span *= 2.;
    }
}

/// Temperature-dependent absorption oscillator strength or emission
/// Einstein A (s^-1) from both harmonic surfaces. The optical moment is
/// expressed in the *initial* dimensionless modes. The Gaussian Fourier
/// transform includes hot bands and all overtones, including combinations.
/// Positive frequency is enforced before evaluating either observable.
pub fn correlation_profile(
    map: &HarmonicMap,
    kind: BandKind,
    origin_eh: f64,
    moment: OpticalMoment<'_>,
    options: CorrelationOptions,
) -> Result<CorrelationProfile> {
    ensure!(
        origin_eh.is_finite() && origin_eh > 0.,
        "invalid harmonic origin"
    );
    let c = Correlation::new(map, kind, moment, options.temperature_k)?;
    let mut b = c.buffer();
    let zero = c
        .at(&mut b, C::default())
        .context("singular thermal oscillator trace")?;
    let error = (zero - C::new(c.closure, 0.)).norm();
    ensure!(
        error < 1e-8 * c.closure.max(1e-25),
        "inconsistent zero-time dipole closure {error:.4e}"
    );
    let (n, span, bound) = grid(&c, &mut b, options)?;
    let sigma = options.sigma_cm1;
    let step = 2. * span / n as f64;
    let dt = PI / span;
    let mut data = vec![C::default(); n];
    data[0] = zero;
    // The sample at t=0 occurs exactly once. Duplicating it would add
    // a constant background before the omega or omega^3 factor.
    if c.closure > 0. {
        for k in 1..n / 2 {
            let t = dt * k as f64;
            let damp = (-0.5 * (sigma * t).powi(2)).exp();
            if damp < 1e-23 {
                break;
            }
            let z = c
                .at(&mut b, C::new(t, 0.))
                .context("ill-conditioned propagator on real time axis")?;
            ensure!(
                z.norm() <= (1. + 1e-7) * c.closure,
                "dipole correlation exceeds zero-time value"
            );
            data[k] = damp * z;
            data[n - k] = data[k].conj();
        }
        FftPlanner::<f64>::new()
            .plan_fft_inverse(n)
            .process(&mut data);
    }
    let (power, scale, sign) = match kind {
        BandKind::Absorption => (1, 2. / 3., 1),
        BandKind::Emission => (3, 4. / (3. * TIME_S * LIGHT_SPEED_AU.powi(3)), -1),
    };
    let mut profile = CorrelationProfile {
        samples: Vec::new(),
        points: n,
        step_cm1: step,
        half_span_cm1: span,
        closure: c.closure,
        zero_time_error: error,
        negative_weight: 0.,
        excluded_weight: 0.,
        wrap_weight_bound: bound,
        profile_integral: 0.,
        narrow_line_estimate: 0.,
        threshold_bound: c.closure * scale * (sigma * CM1_TO_AU).powi(power) / (2. * PI).sqrt(),
    };
    // Report the positive-photon integral, and also the estimate
    // obtained by removing the known Gaussian third-moment increment.
    // E[(X+Z)^3-3 sigma^2 (X+Z)] = X^3. At threshold the truncation
    // contributes at most sigma^3/sqrt(2 pi) per unit dipole weight,
    // from a^3 Phi(a)+(a^2-1) phi(a)-max(a,0)^3, a=X/sigma.
    // For the first moment the analogous bound is sigma/sqrt(2 pi).
    for k in -(n as isize / 2)..n as isize / 2 {
        let w = origin_eh + (k as f64) * step * CM1_TO_AU;
        let x = data[(sign * k).rem_euclid(n as isize) as usize].re / (n as f64);
        profile.negative_weight += (-x).max(0.);
        if w <= 0. {
            profile.excluded_weight += x;
            continue;
        }
        let increment = x * scale * w.powi(power);
        profile.profile_integral += increment;
        profile.narrow_line_estimate += if power == 3 {
            increment - x * scale * 3. * (sigma * CM1_TO_AU).powi(2) * w
        } else {
            increment
        };
        profile
            .samples
            .push([w / CM1_TO_AU, x / step, increment / step]);
    }
    ensure!(
        profile.negative_weight <= c.closure * 1e-8
            && profile.profile_integral.is_finite()
            && profile.narrow_line_estimate.is_finite()
            && profile.samples.iter().flatten().all(|v| v.is_finite()),
        "nonphysical thermal transform. Check the frequency grid and modes"
    );
    Ok(profile)
}
