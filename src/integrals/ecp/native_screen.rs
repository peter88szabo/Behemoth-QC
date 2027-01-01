//! Conservative bounds for omitting negligible radial quadrature panels.
use super::{native::Shell, native_derivatives};

/// Bound the absolute AO polynomial and every requested centre derivative on
/// a sphere of radius r by Σ_d c_d (r+max|A-C|)^d. Coefficients include the
/// ORIGINAL Gaussian normalization and contraction weight. Taking maxima
/// degree by degree is conservative even when different components attain them.
struct PolynomialBound {
    coefficients: Vec<f64>,
    displacement: f64,
}
impl PolynomialBound {
    fn new(shell: &Shell<'_>, primitive: usize, displacement: [f64; 3], order: usize) -> Self {
        let alpha = shell.basis.exponents[primitive];
        let mut coefficients = vec![0.0_f64; shell.l + order + 1];
        for powers in &shell.basis.lshells {
            let normalization = (shell.basis.coefficients[primitive]
                * crate::integrals::nuclear::normalize_prim_gau(alpha, powers))
            .abs();
            for factors in native_derivatives::factors(powers.map(|p| p as usize), alpha, order) {
                let mut bound = vec![0.0; coefficients.len()];
                for (powers, coefficient) in factors {
                    bound[powers.iter().sum::<usize>()] += normalization * coefficient.abs();
                }
                for (a, b) in coefficients.iter_mut().zip(bound) {
                    *a = a.max(b);
                }
            }
        }
        Self {
            coefficients,
            displacement: displacement.iter().map(|x| x.abs()).fold(0.0, f64::max),
        }
    }

    /// Horner evaluation is monotone for r≥0 because all coefficients are
    /// nonnegative. Overflow yields +infinity, disabling screening safely.
    fn value(&self, radius: f64) -> f64 {
        self.coefficients
            .iter()
            .rev()
            .fold(0.0, |v, c| v * (radius + self.displacement) + c)
    }
}

/// Upper bound for an entire radial panel, not a sampled integrand estimate.
/// On a sphere, Cauchy-Schwarz and the projector norm ≤1 bound a scalar
/// angular contraction by 4π max|poly_A| max|poly_B|. The angular generator
/// norm is l, supplied as `angular_norm`. The completed-square Gaussian
/// envelope bounds all angular exponentials without overflow.
pub(super) struct RadialBound {
    a: PolynomialBound,
    b: PolynomialBound,
    logarithm: f64,
    exponent: f64,
    peak: f64,
    power: i32,
}
impl RadialBound {
    pub fn new(
        a: &Shell<'_>,
        b: &Shell<'_>,
        ia: usize,
        ib: usize,
        da: [f64; 3],
        db: [f64; 3],
        order: usize,
        term: &super::EcpTerm,
        exponent: f64,
        peak: f64,
        constant: f64,
        angular_norm: f64,
    ) -> Self {
        Self {
            a: PolynomialBound::new(a, ia, da, order),
            b: PolynomialBound::new(b, ib, db, order),
            logarithm: term.coefficient.abs().ln()
                + (4.0 * std::f64::consts::PI * angular_norm).ln()
                + constant.min(0.0),
            exponent,
            peak,
            power: term.power,
        }
    }

    /// Log of the absolute integral bound on [left,right]. Both polynomial
    /// and r^n maxima lie at right; the Gaussian maximum lies nearest its peak.
    /// This also bounds cancellation-dominated integrals without inspecting
    /// their computed value. The radial integrator charges every omitted panel
    /// against its assigned absolute error budget.
    pub fn log_integral(&self, left: f64, right: f64) -> f64 {
        let distance = (self.peak - self.peak.clamp(left, right)).abs();
        self.logarithm
            + (right - left).ln()
            + self.a.value(right).ln()
            + self.b.value(right).ln()
            + self.power as f64 * right.ln()
            - self.exponent * distance * distance
    }
}

/// A polynomial of degree L on an ECP-centred sphere contains only harmonics
/// L,L-2,... . Centre differentiation raises/lowers it; through order d no
/// harmonic above L+d occurs. Apply parity only to undifferentiated blocks.
pub(super) fn channel_possible(
    shell: &Shell<'_>,
    displacement: [f64; 3],
    channel: usize,
    order: usize,
) -> bool {
    displacement != [0.0; 3]
        || (channel <= shell.l + order && (order > 0 || (shell.l - channel) % 2 == 0))
}
