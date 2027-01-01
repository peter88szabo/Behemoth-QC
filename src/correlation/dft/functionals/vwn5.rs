//! VWN5 local correlation energy and analytic spin potentials.
//!
//! The implementation evaluates the fifth Vosko-Wilk-Nusair parameterization
//! from its compact uniform-electron-gas equations. It combines unpolarized,
//! fully polarized, and spin-stiffness parameter sets through the published
//! spin interpolation. No generated expression or numerical derivative is
//! used in the production path.
//!
//! S. H. Vosko, L. Wilk, and M. Nusair, Canadian Journal of Physics 58,
//! 1200-1211 (1980).

use std::f64::consts::{LN_2, PI};

use super::lda::{nonnegative_density, LdaFunctional, LdaOutput};

/// Densities below this value are treated as the exact vacuum limit.
///
/// Avoiding rs tending to infinity prevents cancellation in the logarithmic
/// expression. The threshold is far below normal molecular-grid pruning and
/// has no observable energy contribution.
const DENSITY_FLOOR: f64 = 1.0e-30;

/// One parameter set in the analytic VWN uniform-gas expression.
#[derive(Clone, Copy)]
struct VwnParameters {
    a: f64,
    b: f64,
    c: f64,
    x0: f64,
}

// VWN5 table values. The high-density coefficients are retained in their
// analytic forms; the fitted numbers use the precision of the publication.
const PARAMAGNETIC: VwnParameters = VwnParameters {
    a: (1.0 - LN_2) / (PI * PI),
    b: 3.72744,
    c: 12.9352,
    x0: -0.10498,
};
const FERROMAGNETIC: VwnParameters = VwnParameters {
    a: 0.5 * (1.0 - LN_2) / (PI * PI),
    b: 7.06042,
    c: 18.0578,
    x0: -0.32500,
};
const SPIN_STIFFNESS: VwnParameters = VwnParameters {
    a: -1.0 / (6.0 * PI * PI),
    b: 1.13107,
    c: 13.0045,
    x0: -0.00475840,
};

/// Denominator of the normalized spin interpolation f(zeta).
const SPIN_INTERPOLATION_DENOMINATOR: f64 = 0.519_842_099_789_746_3;
/// Second derivative f''(0), used to normalize the spin-stiffness term.
const SPIN_INTERPOLATION_SECOND_DERIVATIVE_ZERO: f64 = 1.709_920_934_161_365_6;

/// Spin-resolved VWN5 local correlation functional.
#[derive(Clone, Copy, Debug, Default)]
pub struct Vwn5Correlation;

impl LdaFunctional for Vwn5Correlation {
    fn name(&self) -> &'static str {
        "VWN5 correlation"
    }

    /// Evaluates correlation and applies the analytic n and zeta chain rule.
    #[inline]
    fn evaluate(&self, rho_alpha: f64, rho_beta: f64) -> LdaOutput {
        let alpha = nonnegative_density(rho_alpha);
        let beta = nonnegative_density(rho_beta);
        if !alpha.is_finite() || !beta.is_finite() {
            return nan_output();
        }
        let density = alpha + beta;
        if density <= DENSITY_FLOOR {
            return LdaOutput::default();
        }

        let spin_polarization = ((alpha - beta) / density).clamp(-1.0, 1.0);
        let rs = (3.0 / (4.0 * PI * density)).cbrt();
        let paramagnetic = vwn_value_and_rs_derivative(rs, PARAMAGNETIC);
        let ferromagnetic = vwn_value_and_rs_derivative(rs, FERROMAGNETIC);
        let stiffness = vwn_value_and_rs_derivative(rs, SPIN_STIFFNESS);
        let spin = spin_interpolation(spin_polarization);

        // The VWN spin interpolation combines the unpolarized energy, spin
        // stiffness, and fully polarized limit. The weights depend only on
        // zeta, so they also multiply the corresponding rs derivatives.
        let zeta4 = spin_polarization.powi(4);
        let stiffness_weight =
            spin.value * (1.0 - zeta4) / SPIN_INTERPOLATION_SECOND_DERIVATIVE_ZERO;
        let polarized_weight = spin.value * zeta4;
        let energy_per_electron = paramagnetic.value
            + stiffness.value * stiffness_weight
            + (ferromagnetic.value - paramagnetic.value) * polarized_weight;
        let derivative_rs = paramagnetic.derivative_rs
            + stiffness.derivative_rs * stiffness_weight
            + (ferromagnetic.derivative_rs - paramagnetic.derivative_rs) * polarized_weight;

        let zeta3 = spin_polarization.powi(3);
        let derivative_stiffness_weight = spin.derivative * (1.0 - zeta4)
            / SPIN_INTERPOLATION_SECOND_DERIVATIVE_ZERO
            - 4.0 * zeta3 * spin.value / SPIN_INTERPOLATION_SECOND_DERIVATIVE_ZERO;
        let derivative_polarized_weight = spin.derivative * zeta4 + 4.0 * zeta3 * spin.value;
        let derivative_zeta = stiffness.value * derivative_stiffness_weight
            + (ferromagnetic.value - paramagnetic.value) * derivative_polarized_weight;

        // With f_c = n epsilon_c(rs,zeta), rs is proportional to n^(-1/3)
        // and zeta=(n_alpha-n_beta)/n. This exact chain rule produces both
        // spin potentials without finite differences.
        let common = energy_per_electron - rs * derivative_rs / 3.0;
        let potential_alpha = common + (1.0 - spin_polarization) * derivative_zeta;
        let potential_beta = common - (1.0 + spin_polarization) * derivative_zeta;

        LdaOutput {
            energy_density: density * energy_per_electron,
            potential_alpha,
            potential_beta,
        }
    }

    #[inline]
    fn evaluate_restricted(&self, density: f64) -> LdaOutput {
        let density = nonnegative_density(density);
        if !density.is_finite() {
            return nan_output();
        }
        if density <= DENSITY_FLOOR {
            return LdaOutput::default();
        }
        let rs = (3.0 / (4.0 * PI * density)).cbrt();
        let branch = vwn_value_and_rs_derivative(rs, PARAMAGNETIC);
        let potential = branch.value - rs * branch.derivative_rs / 3.0;
        LdaOutput {
            energy_density: density * branch.value,
            potential_alpha: potential,
            potential_beta: potential,
        }
    }
}

/// One scalar value together with its analytic derivative in rs.
#[derive(Clone, Copy)]
struct ValueAndDerivative {
    value: f64,
    derivative_rs: f64,
}

/// Evaluates one VWN logarithmic parameterization and its rs derivative.
#[inline]
fn vwn_value_and_rs_derivative(rs: f64, parameters: VwnParameters) -> ValueAndDerivative {
    let x = rs.sqrt();
    let x_polynomial = x * x + parameters.b * x + parameters.c;
    let x0_polynomial = parameters.x0 * parameters.x0 + parameters.b * parameters.x0 + parameters.c;
    let q = (4.0 * parameters.c - parameters.b * parameters.b).sqrt();
    let angle = (q / (2.0 * x + parameters.b)).atan();
    let root_coefficient = parameters.b * parameters.x0 / x0_polynomial;

    let first_log = (x * x / x_polynomial).ln();
    let first_angle = 2.0 * parameters.b * angle / q;
    let second_log = ((x - parameters.x0).powi(2) / x_polynomial).ln();
    let second_angle = 2.0 * (parameters.b + 2.0 * parameters.x0) * angle / q;
    let value =
        parameters.a * (first_log + first_angle - root_coefficient * (second_log + second_angle));

    // The identity d/dx atan(Q/(2x+b))=-Q/(2X) reduces the derivative to
    // rational terms and avoids repeatedly differentiating the raw formula.
    let polynomial_derivative = 2.0 * x + parameters.b;
    let derivative_first =
        2.0 / x - polynomial_derivative / x_polynomial - parameters.b / x_polynomial;
    let derivative_second = 2.0 / (x - parameters.x0)
        - polynomial_derivative / x_polynomial
        - (parameters.b + 2.0 * parameters.x0) / x_polynomial;
    let derivative_x = parameters.a * (derivative_first - root_coefficient * derivative_second);

    ValueAndDerivative {
        value,
        derivative_rs: derivative_x / (2.0 * x),
    }
}

/// Normalized spin interpolation and its derivative with respect to zeta.
#[derive(Clone, Copy)]
struct SpinInterpolation {
    value: f64,
    derivative: f64,
}

/// Evaluates f(zeta) while keeping the physical endpoints numerically safe.
#[inline]
fn spin_interpolation(zeta: f64) -> SpinInterpolation {
    let plus = (1.0 + zeta).max(0.0);
    let minus = (1.0 - zeta).max(0.0);
    SpinInterpolation {
        value: (plus.powf(4.0 / 3.0) + minus.powf(4.0 / 3.0) - 2.0)
            / SPIN_INTERPOLATION_DENOMINATOR,
        derivative: (4.0 / 3.0) * (plus.cbrt() - minus.cbrt()) / SPIN_INTERPOLATION_DENOMINATOR,
    }
}

/// Propagates an invalid density through every returned field.
#[inline]
fn nan_output() -> LdaOutput {
    LdaOutput {
        energy_density: f64::NAN,
        potential_alpha: f64::NAN,
        potential_beta: f64::NAN,
    }
}
