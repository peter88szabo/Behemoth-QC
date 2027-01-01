//! Harmonic internal-conversion rates from supplied mode coefficients.
//! The caller provides all electronic matrix elements.
//! The operator is -g·∂_q on the decaying state, with a constant electronic
//! derivative coupling. See Peng et al., Chem. Phys. 370, 215 (2010), for
//! the thermal vibration correlation approach. No gap clipping, ISC spin
//! factors, phenomenological multipliers or electronic second derivatives.
use super::{
    correlation::{Buffer, Correlation},
    BandKind, HarmonicMap, Progression, CM1_TO_AU,
};
use crate::numeric::complex_linalg::Complex as C;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;
use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

const EV: f64 = 27.211_386_245_988;
const EV_CM: f64 = EV * CM1_TO_AU;
const FGR: f64 = TAU / 6.582_119_569e-16;

/// One signed initial-state projection. The direction of each mass-normalized
/// column must be identical to its direction in the Duschinsky transformation.
#[derive(Clone, Copy, Debug)]
pub struct PromotingMode {
    /// L_j^T d in atomic units (inverse bohr times inverse sqrt electron mass).
    pub derivative_au: f64,
    /// Coefficient of -∂/∂q_j in electron volts, before the 1/sqrt(2) ladder factor.
    pub g_ev: f64,
}

/// Project d=<f|∂_R i> in inverse bohr onto Cartesian displacements with
/// L^T M L = I in electron masses. Rigid motions must already be excluded.
/// The mass in the kinetic energy cancels that in ∂Q/∂R, so applying
/// another inverse mass or dividing by sqrt(omega) here is incorrect.
pub fn promoting_modes(
    d: &[f64],
    modes: &Array2<f64>,
    initial_cm1: &[f64],
) -> Result<Vec<PromotingMode>> {
    ensure!(
        !d.is_empty()
            && d.len() % 3 == 0
            && !initial_cm1.is_empty()
            && modes.dim() == (d.len(), initial_cm1.len())
            && d.iter().chain(modes).all(|x| x.is_finite())
            && initial_cm1.iter().all(|&x| x.is_finite() && x > 0.),
        "invalid input vector, Cartesian modes or initial frequencies"
    );
    initial_cm1
        .iter()
        .enumerate()
        .map(|(j, &w)| {
            let derivative_au = d
                .iter()
                .zip(modes.column(j))
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let g_ev = EV * (CM1_TO_AU * w).sqrt() * derivative_au;
            ensure!(g_ev.is_finite(), "nonfinite promoting coefficient");
            Ok(PromotingMode {
                derivative_au,
                g_ev,
            })
        })
        .collect()
}

/// Project the initial Cartesian coupling in the *final* vibrational
/// subspace for a frame sensitivity check. Rigidly align the initial
/// vector to the accepting well first (ordered atoms, coordinates in bohr).
/// Convert the result with HarmonicMap::from_final_momentum before use.
/// This choice can matter when a large geometry change rotates the rigid
/// subspaces, even though the same initial electronic matrix element is used.
pub fn accepting_modes(
    d: &[f64],
    initial: &[f64],
    accepting: &[f64],
    masses: &[f64],
    modes: &Array2<f64>,
    frequencies: &[f64],
) -> Result<Vec<PromotingMode>> {
    ensure!(
        d.len() == 3 * masses.len()
            && initial.len() == d.len()
            && accepting.len() == d.len()
            && masses.iter().all(|x| x.is_finite() && *x > 0.)
            && initial.iter().chain(accepting).all(|x| x.is_finite()),
        "invalid geometry or masses for IC mode alignment"
    );
    let (r, _, _) = super::duschinsky::mass_weighted_superposition(initial, accepting, masses)?;
    let mut rotated = Vec::with_capacity(d.len());
    for x in d.chunks_exact(3) {
        for row in r {
            rotated.push(row.iter().zip(x).map(|(a, b)| a * b).sum());
        }
    }
    promoting_modes(&rotated, modes, frequencies)
}

/// Integrated and resonant weights for a truncated zero-temperature sum.
/// The partial rate is a lower bound in exact arithmetic. The closure-based
/// remainder bound is subject to roundoff once strength is exhausted.
#[derive(Clone, Copy, Debug)]
pub struct ConversionSticks {
    pub states: usize,
    pub included_ev2: f64,
    pub closure_ev2: f64,
    pub rate_per_s: f64,
    pub missing_rate_bound_per_s: f64,
}

/// Independent stick check. The initial oscillator vacuum satisfies
/// -∂_q|0>=|1>/sqrt(2). Sum amplitudes over all modes BEFORE squaring.
/// Delta is the difference of the two zero-point-corrected minima, in eV.
/// Sigma is a Gaussian standard deviation in eV, never a FWHM.
pub fn internal_conversion_sticks(
    p: &Progression<'_>,
    g_ev: &[f64],
    release_ev: f64,
    sigma_ev: f64,
) -> Result<ConversionSticks> {
    check(g_ev, p.frequencies_cm1().len(), release_ev, sigma_ev)?;
    let kernel = |e: f64| {
        (-0.5 * ((e - release_ev) / sigma_ev).powi(2)).exp() / ((2. * PI).sqrt() * sigma_ev)
    };
    let mut included = 0.;
    let mut rho = 0.;
    let coverage = p.visit(true, |_, e, _, first| {
        let v = FRAC_1_SQRT_2 * first.iter().zip(g_ev).map(|(x, g)| x * g).sum::<f64>();
        included += v * v;
        rho += v * v * kernel(e * EV);
        Ok(())
    })?;
    let closure = 0.5 * g_ev.iter().map(|v| v * v).sum::<f64>();
    let emin = p
        .frequencies_cm1()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        * EV_CM
        * (p.max_quanta() + 1) as f64;
    let bound = FGR * (closure - included).max(0.) * kernel(emin.max(release_ev));
    ensure!(
        included <= closure * (1. + 1e-7) && bound.is_finite() && (rho * FGR).is_finite(),
        "invalid IC stick sum or closure"
    );
    Ok(ConversionSticks {
        states: coverage.states,
        included_ev2: included,
        closure_ev2: closure,
        rate_per_s: rho * FGR,
        missing_rate_bound_per_s: bound,
    })
}

/// Cutoff-free thermal golden-rule result. The sample count is for the
/// nonnegative half of the integration contour, including zero.
#[derive(Clone, Copy, Debug)]
pub struct ConversionRate {
    pub rate_per_s: f64,
    pub closure_ev2: f64,
    pub zero_time_relative_error: f64,
    pub tilt_per_ev: f64,
    pub dt_per_ev: f64,
    pub samples: usize,
    pub mesh_relative_change: f64,
    /// Relative upper bound for periodic replicas and finite integration
    /// time in exact arithmetic, excluding electronic and lineshape errors.
    pub quadrature_relative_bound: f64,
}

/// Validate energy inputs before the Fourier and stick routes diverge.
fn check(g: &[f64], n: usize, delta: f64, sigma: f64) -> Result<()> {
    ensure!(
        delta.is_finite() && sigma.is_finite() && sigma > 0.,
        "IC needs a finite zero-point release and positive Gaussian sigma in eV"
    );
    ensure!(
        n > 0 && g.len() == n && g.iter().all(|x| x.is_finite()),
        "IC needs one finite signed coefficient per initial vibrational mode"
    );
    Ok(())
}

/// Workspace for the normalized exponentially tilted trace. All times are
/// in inverse eV, converted to reciprocal wavenumber only at the interface
/// with the oscillator generating function.
struct Trace {
    model: Correlation,
    buf: Buffer,
    delta: f64,
    sigma: f64,
}

impl Trace {
    /// Log moment of the discrete transition measure. Outside its convergence
    /// domain both Gaussian forms must be discarded, even if a determinant
    /// happens to be positive.
    fn moment(&mut self, tau: f64) -> Option<f64> {
        self.model.log_moment(&mut self.buf, tau * EV_CM)
    }

    /// The broadened log moment minus tau*Delta is convex. Bracket from zero
    /// in either direction and use golden sections, retaining zero as a valid
    /// contour. Only variance reduction depends on optimizing the tilt.
    fn tilt(&mut self) -> f64 {
        let mut f = |x: f64| {
            self.moment(x).map_or(f64::INFINITY, |l| {
                l + 0.5 * (self.sigma * x).powi(2) - x * self.delta
            })
        };
        let mut best = (0., f(0.));
        let mut h = 1.;
        for _ in 0..24 {
            let (left, right) = (f(-h), f(h));
            if left.min(right) < best.1 {
                if left < right {
                    h = -h
                }
                break;
            }
            if left.is_finite() && right.is_finite() && h < 1e-5 {
                return 0.;
            }
            h *= 0.5;
        }
        let mut b = h;
        for _ in 0..40 {
            let v = f(b);
            if v >= best.1 {
                break;
            }
            best = (b, v);
            b *= 2.;
        }
        let (mut lo, mut hi) = (b.min(0.), b.max(0.));
        let ratio = 0.618_033_988_749_894_9;
        let (mut x, mut y) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
        let (mut fx, mut fy) = (f(x), f(y));
        for _ in 0..36 {
            if fx < best.1 {
                best = (x, fx);
            }
            if fy < best.1 {
                best = (y, fy);
            }
            if fx < fy {
                hi = y;
                y = x;
                fy = fx;
                x = hi - ratio * (hi - lo);
                fx = f(x);
            } else {
                lo = x;
                x = y;
                fx = fy;
                y = lo + ratio * (hi - lo);
                fy = f(y);
            }
        }
        best.0
    }

    /// For an energy period P=2π/dt, the sum of all replicas on one side,
    /// times sqrt(2π)*sigma, is bounded by exp(b-uP)/(1-exp(-uP)).
    /// Here b is the log moment centered at the evaluation energy. Choose
    /// any feasible u>0 with uP>=1 and b-uP<=-35. Minimize P over trials.
    fn period(&mut self, tau: f64, log_c: f64, side: f64) -> Result<f64> {
        let mut u = 1. / self.sigma;
        let mut best = f64::INFINITY;
        let mut count = 0;
        for _ in 0..55 {
            if let Some(v) = self.moment(tau + side * u) {
                let b = v - log_c + 0.5 * (self.sigma * u).powi(2)
                    - side * u * (self.delta - self.sigma.powi(2) * tau);
                best = best.min((b + 35.).max(1.) / u);
                count += 1;
                if count >= 5 {
                    break;
                }
            }
            u *= 0.5;
        }
        // Often a larger moment exists, particularly for sparse spectra.
        u = 2. / self.sigma;
        for _ in 0..6 {
            let Some(v) = self.moment(tau + side * u) else {
                break;
            };
            let b = v - log_c + 0.5 * (self.sigma * u).powi(2)
                - side * u * (self.delta - self.sigma.powi(2) * tau);
            best = best.min((b + 35.).max(1.) / u);
            u *= 2.;
        }
        ensure!(
            best.is_finite() && best > 0.,
            "cannot bound IC Fourier replicas inside the moment domain"
        );
        Ok(best)
    }

    /// Trapezoidal quadrature of the even real part. Coarse and refined
    /// meshes share every other point. Negative times are their conjugates.
    fn integrate(&mut self, tau: f64, zero_error: f64) -> Result<ConversionRate> {
        let log_c = self.moment(tau).context("invalid IC contour")?;
        let period = self
            .period(tau, log_c, -1.)?
            .max(self.period(tau, log_c, 1.)?);
        let tmax = 11. / self.sigma;
        let intervals = (tmax * period / TAU).ceil().max(16.);
        ensure!(intervals<=131072.,"IC time mesh too large ({intervals:.0} half-intervals). Check the linewidth, release and modes");
        let n = 2 * intervals as usize;
        let dt = tmax / n as f64;
        let energy = self.delta - self.sigma.powi(2) * tau;
        let (mut refined, mut coarse) = (0.5, 0.5);
        for j in 1..=n {
            let t = dt * j as f64;
            let v = self
                .model
                .scaled_at(&mut self.buf, C::new(t * EV_CM, tau * EV_CM), log_c)
                .context("nonfinite IC contour sample")?;
            ensure!(
                v.norm_sqr() <= 1. + 5e-7,
                "IC contour left the moment domain"
            );
            let x = (v * C::from_polar((-0.5 * (self.sigma * t).powi(2)).exp(), energy * t)).re;
            refined += x;
            if j % 2 == 0 {
                coarse += x;
            }
        }
        // The last retained point has full weight, so the omitted monotone
        // Gaussian sum is bounded by the integral starting at tmax.
        let normalized = refined * dt / PI;
        let mesh = ((2. * coarse - refined) / refined).abs();
        let bound = (2. * (-35_f64).exp() / ((2. * PI).sqrt() * (1. - (-1_f64).exp()))
            + (-60.5_f64).exp() / (11. * PI))
            / (self.sigma * normalized);
        ensure!(normalized>0. && mesh<=1e-6 && bound<=1e-6,
            "unresolved IC Fourier integral (mesh change {mesh:.3e}, relative bound {bound:.3e}). Check the gap and linewidth");
        let log_rate = FGR.ln() + normalized.ln() + log_c + 0.5 * (self.sigma * tau).powi(2)
            - self.delta * tau;
        let rate = log_rate.exp();
        ensure!(
            rate.is_normal(),
            "IC rate outside representable range (ln k = {log_rate:.6})"
        );
        Ok(ConversionRate {
            rate_per_s: rate,
            closure_ev2: self.model.closure,
            zero_time_relative_error: zero_error,
            tilt_per_ev: tau,
            dt_per_ev: dt,
            samples: n + 1,
            mesh_relative_change: mesh,
            quadrature_relative_bound: bound,
        })
    }
}

/// Thermal internal conversion with the full Duschinsky transformation.
/// Absorption traverses the supplied map from its column to its row states,
/// emission from its row to its column states. The vertex always belongs to
/// the populated side. The release (including both ZPEs) and Gaussian sigma
/// are in eV. The trace is an incoherent thermal population average of the
/// coherent sum of all promoting-mode amplitudes for each final level.
pub fn internal_conversion(
    map: &HarmonicMap,
    kind: BandKind,
    g_ev: &[f64],
    release_ev: f64,
    sigma_ev: f64,
    kelvin: f64,
) -> Result<ConversionRate> {
    check(g_ev, map.initial_cm1.len(), release_ev, sigma_ev)?;
    let model = Correlation::momentum(map, kind, g_ev, kelvin)?;
    if g_ev.iter().all(|&x| x == 0.) {
        return Ok(ConversionRate {
            rate_per_s: 0.,
            closure_ev2: 0.,
            zero_time_relative_error: 0.,
            tilt_per_ev: 0.,
            dt_per_ev: 0.,
            samples: 0,
            mesh_relative_change: 0.,
            quadrature_relative_bound: 0.,
        });
    }
    let mut trace = Trace {
        buf: model.buffer(),
        model,
        delta: release_ev,
        sigma: sigma_ev,
    };
    let zero = (trace.moment(0.).context("invalid zero-time IC trace")? - trace.model.closure.ln())
        .exp_m1()
        .abs();
    ensure!(
        zero < 1e-7,
        "IC strength violates thermal closure (relative error {zero:.3e})"
    );
    let tau = trace.tilt();
    trace.integrate(tau, zero)
}
