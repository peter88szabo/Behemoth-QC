//! Error-function separation of the Coulomb interaction in Gaussian ERIs.
//!
//! For reduced Gaussian exponent rho=p*q/(p+q), T=rho*|P-Q|^2 and
//! s=omega/sqrt(omega^2+rho), the long-range fundamental moment is
//! s^(2m+1) F_m(s^2 T). Its short-range complement is the integral of
//! u^(2m) exp(-T u^2) from s to 1. Substituting these moments for F_m in
//! the Hermite recurrence leaves all pair expansions and angular algebra
//! intact. This is the radial separation described by Heyd, Scuseria and
//! Ernzerhof, JCP 118, 8207, DOI 10.1063/1.1564060. The implementation is
//! independent Rust; PySCF/libcint and MRCC are validation/design references.

use crate::numeric::boys::boys_sequence;
use anyhow::{ensure, Result};
use std::sync::OnceLock;

/// Radial two-electron operator; omega is in bohr^-1. `Separated` weights
/// erfc(omega*r)/r by `short_range` and erf(omega*r)/r by `long_range`.
/// These are limiting exchange fractions, deliberately not the ambiguous
/// alpha/beta conventions used by different libraries and publications.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoulombKernel {
    Full,
    Separated {
        omega: f64,
        short_range: f64,
        long_range: f64,
    },
}

impl CoulombKernel {
    /// Fundamental moments for one unscreened shell quartet. With dimensionless
    /// exchange fractions `a` (short range), `b` (long range), `rho = pq/(p+q)`
    /// in bohr^-2 and `T = rho |P-Q|^2`, the radial input to Obara-Saika is
    ///
    /// `a F_m(T) + (b-a) s^(2m+1) F_m(s²T)`, `s = omega/sqrt(omega²+rho)`.
    ///
    /// This follows by splitting the Boys interval at s. For b >= a, as
    /// in wB97X and CAM-B3LYP, both contributions are nonnegative. Evaluating
    /// the tiny complementary interval separately would be unnecessary work
    /// in that case. Short-range-dominated kernels such as HSE keep the
    /// cancellation-safe interval quadrature in `boys_moments`. The angular
    /// recurrences and Gaussian normalization factors are unchanged.
    #[inline]
    pub(crate) fn shell_moments(
        self,
        evaluator: crate::numeric::boys::BoysEvaluator,
        rho: f64,
        t: f64,
        out: &mut [f64],
    ) {
        let Self::Separated {
            omega,
            short_range: a,
            long_range: b,
        } = self
        else {
            evaluator.sequence_eri(out.len() - 1, t, out);
            return;
        };
        if a > b {
            return self.boys_moments(rho, t, out);
        }
        let n = out.len() - 1;
        if omega == 0.0 || a == b {
            evaluator.sequence_eri(n, t, out);
            for value in out {
                *value *= a;
            }
            return;
        }
        // Avoid overflow for an unusually large but finite omega, and
        // loss of the ratio if both terms of the squared norm underflow.
        let norm2 = omega * omega + rho;
        let s = if norm2.is_normal() {
            omega / norm2.sqrt()
        } else {
            omega / omega.hypot(rho.sqrt())
        };
        let s2 = s * s;
        let mut weight = (b - a) * s;
        if n == 0 {
            let lr = weight * evaluator.f0(s2 * t);
            out[0] = if a == 0.0 {
                lr
            } else {
                a * evaluator.f0(t) + lr
            };
            return;
        }
        evaluator.sequence_eri(n, s2 * t, out);
        if a == 0.0 {
            for value in out {
                *value *= weight;
                weight *= s2;
            }
            return;
        }
        let mut full = [0.0; 4 * super::eri_mcmurchie::MAX_L + 1];
        evaluator.sequence_eri(n, t, &mut full[..=n]);
        for (lr, &f) in out.iter_mut().zip(full.iter()) {
            *lr = a * f + weight * *lr;
            weight *= s2;
        }
    }

    /// Validate parameters before allocating molecular integral storage.
    /// Omega=0 is the well-defined pure short-range limiting coefficient;
    /// a large finite omega approaches the long-range limiting coefficient.
    pub fn validate(self) -> Result<()> {
        if let Self::Separated {
            omega,
            short_range,
            long_range,
        } = self
        {
            ensure!(
                omega.is_finite() && omega >= 0.0,
                "range-separation omega must be finite and nonnegative (bohr^-1)"
            );
            ensure!(
                [short_range, long_range]
                    .iter()
                    .all(|x| x.is_finite() && *x >= 0.0 && *x <= 1.0),
                "short- and long-range exact-exchange fractions must lie in [0,1]"
            );
        }
        Ok(())
    }

    /// Evaluate fundamental moments for m=0..out.len()-1. The angular
    /// recurrence supplies (-2*rho)^m separately. Full Coulomb retains the
    /// existing Boys implementation. For a small short-range remainder we
    /// integrate its positive interval directly, avoiding cancellation in
    /// F_m(T)-s^(2m+1)F_m(s^2*T). No physical screening threshold is applied.
    pub(crate) fn boys_moments(self, rho: f64, t: f64, out: &mut [f64]) {
        let n = out.len() - 1;
        let Self::Separated {
            omega,
            short_range,
            long_range,
        } = self
        else {
            boys_sequence(n, t, out);
            return;
        };
        if omega == 0.0 || short_range == long_range {
            boys_sequence(n, t, out);
            for value in out {
                *value *= short_range;
            }
            return;
        }
        let radius = omega.hypot(rho.sqrt());
        let s = omega / radius;
        // Algebraically 1-s, evaluated without subtracting nearly equal
        // numbers when omega >> sqrt(rho). Divide before multiplying to
        // avoid overflowing radius*(radius+omega).
        let width = (rho / radius) / (radius + omega);
        let s2 = s * s;
        // The Hessian of an (ii|ii) quartet needs two orders beyond l=24.
        let mut storage = [0.0; 4 * super::eri_mcmurchie::MAX_L + 3];
        let lr = &mut storage[..out.len()];
        boys_sequence(n, s2 * t, lr);
        let mut power = s;
        for value in lr.iter_mut() {
            *value *= power;
            power *= s2;
        }
        if short_range == 0.0 {
            for (v, l) in out.iter_mut().zip(lr.iter()) {
                *v = long_range * l;
            }
            return;
        }
        boys_sequence(n, t, out);
        let cancellation = out.iter().zip(lr.iter()).any(|(&f, &l)| f - l <= 1e-7 * f);
        if cancellation {
            short_range_moments(s, width, t, out);
        } else {
            for (v, l) in out.iter_mut().zip(lr.iter()) {
                *v -= l;
            }
        }
        for (v, l) in out.iter_mut().zip(lr.iter()) {
            *v = short_range * *v + long_range * l;
        }
    }
}

/// Positive quadrature for the incomplete Boys interval. Splitting the
/// interval in u^2 limits each exponential variation to 12, including the
/// boundary-layer regime at large T. Contributions below exp(-745) are
/// outside representable f64 accuracy. The tiny interval width is retained
/// separately so even s rounded to one has a correct nonzero integral.
fn short_range_moments(s: f64, width: f64, t: f64, out: &mut [f64]) {
    out.fill(0.0);
    if width == 0.0 || t * s * s > 745.0 {
        return;
    }
    let upper = if t * width * (1.0 + s) > 745.0 {
        (s * s + 745.0 / t).sqrt()
    } else {
        1.0
    };
    let width = if upper < 1.0 {
        (745.0 / t) / (upper + s)
    } else {
        width
    };
    let span = t * width * (upper + s);
    let panels = ((span / 12.0).ceil() as usize).max(1);
    for panel in 0..panels {
        let lo2 = s * s + width * (upper + s) * (panel as f64 / panels as f64);
        let hi2 = s * s + width * (upper + s) * ((panel + 1) as f64 / panels as f64);
        let lo = lo2.sqrt();
        let hi = hi2.sqrt();
        let interval = if panels == 1 {
            width
        } else {
            width * (upper + s) / (panels as f64 * (lo + hi))
        };
        for &(node, weight) in gauss_legendre_32() {
            let u = if panels == 1 {
                s + width * (node + 1.0) * 0.5
            } else {
                lo + interval * (node + 1.0) * 0.5
            };
            let mut value = 0.5 * interval * weight * (-t * u * u).exp();
            for moment in out.iter_mut() {
                *moment += value;
                value *= u * u;
            }
        }
    }
}

/// Generate and cache the 32-point Gauss-Legendre rule on [-1,1]. Newton
/// solves P_32(x)=0; the weight is 2/[(1-x^2)P'_32(x)^2]. Symmetric roots
/// make the incomplete-moment integration reproducible on all worker counts.
fn gauss_legendre_32() -> &'static [(f64, f64)] {
    static RULE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    RULE.get_or_init(|| {
        let mut rule = Vec::with_capacity(32);
        for i in 0..32 {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / 32.5).cos();
            let mut derivative = 0.0;
            for _ in 0..30 {
                let (mut prev, mut value) = (1.0, x);
                for k in 2..=32 {
                    let next = ((2 * k - 1) as f64 * x * value - (k - 1) as f64 * prev) / k as f64;
                    prev = value;
                    value = next;
                }
                derivative = 32.0 * (x * value - prev) / (x * x - 1.0);
                let step = value / derivative;
                x -= step;
                if step.abs() < 2e-16 {
                    break;
                }
            }
            rule.push((x, 2.0 / ((1.0 - x * x) * derivative * derivative)));
        }
        rule
    })
}
