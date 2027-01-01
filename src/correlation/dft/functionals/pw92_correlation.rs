//! Perdew-Wang 1992 local-density correlation and its analytic spin potentials.
//!
//! This module implements the PW92 uniform-electron-gas correlation
//! parameterization in the same spin-resolved convention as the existing VWN5
//! kernel.  It contains only pointwise functional mathematics: molecular-grid
//! integration and the Kohn-Sham SCF procedure remain separate layers.
//!
//! J. P. Perdew and Y. Wang, Physical Review B 45, 13244-13249 (1992).

use std::f64::consts::PI;

use super::lda::{nonnegative_density, LdaFunctional, LdaOutput};

/// Densities below this value contribute exactly zero in double precision.
const DENSITY_FLOOR: f64 = 1.0e-30;

/// Coefficients of one PW92 rational-logarithmic energy branch.
#[derive(Clone, Copy)]
struct Pw92Parameters {
    a: f64,
    alpha_1: f64,
    beta_1: f64,
    beta_2: f64,
    beta_3: f64,
    beta_4: f64,
}

/// Unpolarized correlation branch.
const PARAMAGNETIC: Pw92Parameters = Pw92Parameters {
    a: 0.031_091,
    alpha_1: 0.213_70,
    beta_1: 7.595_7,
    beta_2: 3.587_6,
    beta_3: 1.638_2,
    beta_4: 0.492_94,
};

/// Fully spin-polarized correlation branch.
const FERROMAGNETIC: Pw92Parameters = Pw92Parameters {
    a: 0.015_545,
    alpha_1: 0.205_48,
    beta_1: 14.118_9,
    beta_2: 6.197_7,
    beta_3: 3.366_2,
    beta_4: 0.625_17,
};

/// Spin-stiffness branch used by the PW92 spin interpolation.
const SPIN_STIFFNESS: Pw92Parameters = Pw92Parameters {
    a: 0.016_887,
    alpha_1: 0.111_25,
    beta_1: 10.357,
    beta_2: 3.623_1,
    beta_3: 0.880_26,
    beta_4: 0.496_71,
};

/// Normalization f''(0) of the exact exchange spin-scaling interpolant.
const SPIN_INTERPOLATION_SECOND_DERIVATIVE_ZERO: f64 = 1.709_920_934_161_365_6;

/// PW92 branch coefficients as refined by Perdew and Wang after the original
/// publication and used as the local base of the Perdew-Burke-Ernzerhof
/// gradient correction. Only the `a` coefficients change from the original
/// six-digit values above; alpha_1 and every beta remain the published PW92
/// numbers. Both parameterizations agree to about four significant figures,
/// so a calculation built on the wrong one is not obviously wrong until
/// compared against an independent reference at high precision.
const PBE_BASE_PARAMAGNETIC: Pw92Parameters = Pw92Parameters {
    a: 0.031_090_7,
    ..PARAMAGNETIC
};
const PBE_BASE_FERROMAGNETIC: Pw92Parameters = Pw92Parameters {
    a: 0.015_545_35,
    ..FERROMAGNETIC
};
const PBE_BASE_SPIN_STIFFNESS: Pw92Parameters = Pw92Parameters {
    a: 0.016_886_9,
    ..SPIN_STIFFNESS
};

/// Local spin-density PW92 correlation functional.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pw92Correlation;

impl LdaFunctional for Pw92Correlation {
    fn name(&self) -> &'static str {
        "PW92 correlation"
    }

    /// Evaluates the correlation energy per volume and both spin potentials.
    ///
    /// The implementation differentiates the published PW92 expression
    /// analytically with respect to density and spin polarization.  Finite
    /// differences are deliberately avoided in the production grid loop.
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

        let zeta = ((alpha - beta) / density).clamp(-1.0, 1.0);
        let rs = (3.0 / (4.0 * PI * density)).cbrt();
        let epsilon = epsilon_c_and_derivatives(rs, zeta);

        // For e_c = n epsilon_c(r_s,zeta), r_s is proportional to n^(-1/3)
        // and zeta equals (n_alpha-n_beta)/n.  Applying that chain rule gives
        // the spin potentials used directly to assemble V_c.
        let common = epsilon.value - rs * epsilon.derivative_rs / 3.0;
        let potential_alpha = common + (1.0 - zeta) * epsilon.derivative_zeta;
        let potential_beta = common - (1.0 + zeta) * epsilon.derivative_zeta;

        LdaOutput {
            energy_density: density * epsilon.value,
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
        let branch = branch_value_and_rs_derivative(rs, PARAMAGNETIC);
        let potential = branch.value - rs * branch.derivative_rs / 3.0;
        LdaOutput {
            energy_density: density * branch.value,
            potential_alpha: potential,
            potential_beta: potential,
        }
    }
}

/// PW92 epsilon_c(r_s) and its analytic r_s derivative for one branch.
#[derive(Clone, Copy)]
struct ValueAndDerivative {
    value: f64,
    derivative_rs: f64,
}

/// PW92 correlation energy per electron and its analytic r_s and zeta
/// derivatives, exposed for reuse by functionals built on the same uniform
/// electron gas correlation (for example PBE correlation, which adds a
/// gradient correction to exactly this quantity).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EpsilonCAndDerivatives {
    pub(crate) value: f64,
    pub(crate) derivative_rs: f64,
    pub(crate) derivative_zeta: f64,
}

/// Evaluates PW92 Eq. 8, the full spin-interpolated correlation energy per
/// electron, and its analytic derivatives with respect to r_s and zeta.
///
/// This is the same computation performed inline by `Pw92Correlation::
/// evaluate`; it is factored out so that a functional depending on the PW92
/// uniform-electron-gas correlation as a building block, rather than
/// reimplementing it, can call the identical validated expression.
#[inline]
pub(crate) fn epsilon_c_and_derivatives(rs: f64, zeta: f64) -> EpsilonCAndDerivatives {
    epsilon_c_and_derivatives_with_branches(rs, zeta, PARAMAGNETIC, FERROMAGNETIC, SPIN_STIFFNESS)
}

/// Evaluates the same PW92 spin-interpolated expression using the branch
/// coefficients Perdew-Burke-Ernzerhof built their gradient correction on.
///
/// This is not the ordinary `Pw92Correlation` functional: it uses the
/// refined `a` coefficients documented above `PBE_BASE_PARAMAGNETIC`, which
/// differ from the original six-digit PW92 values by about one part in ten
/// thousand. PBE correlation must be built on this base, not on
/// `epsilon_c_and_derivatives`, to reproduce the published functional.
#[inline]
pub(crate) fn epsilon_c_and_derivatives_pbe_base(rs: f64, zeta: f64) -> EpsilonCAndDerivatives {
    epsilon_c_and_derivatives_with_branches(
        rs,
        zeta,
        PBE_BASE_PARAMAGNETIC,
        PBE_BASE_FERROMAGNETIC,
        PBE_BASE_SPIN_STIFFNESS,
    )
}

#[inline]
fn epsilon_c_and_derivatives_with_branches(
    rs: f64,
    zeta: f64,
    paramagnetic_params: Pw92Parameters,
    ferromagnetic_params: Pw92Parameters,
    spin_stiffness_params: Pw92Parameters,
) -> EpsilonCAndDerivatives {
    let paramagnetic = branch_value_and_rs_derivative(rs, paramagnetic_params);
    let ferromagnetic = branch_value_and_rs_derivative(rs, ferromagnetic_params);
    let raw_stiffness = branch_value_and_rs_derivative(rs, spin_stiffness_params);
    // PW92 parameterizes the spin stiffness alpha_c with the negative of the
    // ordinary correlation-branch form. Alpha_c is positive, because a small
    // spin polarization makes correlation less negative.
    let stiffness = ValueAndDerivative {
        value: -raw_stiffness.value,
        derivative_rs: -raw_stiffness.derivative_rs,
    };
    let spin = spin_interpolation(zeta);

    // PW92 Eq. 8. The zeta-four factors ensure that the interpolation
    // reproduces both exact limiting spin branches and its curvature at the
    // unpolarized limit.
    let zeta_4 = zeta.powi(4);
    let stiffness_weight = spin.value * (1.0 - zeta_4) / SPIN_INTERPOLATION_SECOND_DERIVATIVE_ZERO;
    let polarized_weight = spin.value * zeta_4;
    let value = paramagnetic.value
        + stiffness.value * stiffness_weight
        + (ferromagnetic.value - paramagnetic.value) * polarized_weight;
    let derivative_rs = paramagnetic.derivative_rs
        + stiffness.derivative_rs * stiffness_weight
        + (ferromagnetic.derivative_rs - paramagnetic.derivative_rs) * polarized_weight;

    let zeta_3 = zeta.powi(3);
    let derivative_stiffness_weight = spin.derivative * (1.0 - zeta_4)
        / SPIN_INTERPOLATION_SECOND_DERIVATIVE_ZERO
        - 4.0 * zeta_3 * spin.value / SPIN_INTERPOLATION_SECOND_DERIVATIVE_ZERO;
    let derivative_polarized_weight = spin.derivative * zeta_4 + 4.0 * zeta_3 * spin.value;
    let derivative_zeta = stiffness.value * derivative_stiffness_weight
        + (ferromagnetic.value - paramagnetic.value) * derivative_polarized_weight;

    EpsilonCAndDerivatives {
        value,
        derivative_rs,
        derivative_zeta,
    }
}

/// Evaluates PW92 Eq. 10 in a form stable from high to low density.
#[inline]
fn branch_value_and_rs_derivative(rs: f64, parameters: Pw92Parameters) -> ValueAndDerivative {
    let root = rs.sqrt();
    let polynomial = parameters.beta_1 * root
        + parameters.beta_2 * rs
        + parameters.beta_3 * rs * root
        + parameters.beta_4 * rs * rs;
    let q = 2.0 * parameters.a * polynomial;
    // ln(1 + 1/q) through ln_1p(1/q) rather than (1.0 + q.recip()).ln().
    // At low density q grows without bound (polynomial ~ rs^2), so 1/q can
    // fall below one ULP of 1.0. The direct form then rounds 1.0 + 1/q back
    // to exactly 1.0 and silently returns a logarithm, and hence an energy,
    // of exact zero instead of the true tiny nonzero value. ln_1p keeps the
    // small argument itself as the quantity being evaluated and stays
    // accurate arbitrarily far into the low-density limit.
    let logarithm = q.recip().ln_1p();
    let polynomial_derivative = parameters.beta_1 / (2.0 * root)
        + parameters.beta_2
        + 1.5 * parameters.beta_3 * root
        + 2.0 * parameters.beta_4 * rs;
    let q_derivative = 2.0 * parameters.a * polynomial_derivative;

    let prefactor = -2.0 * parameters.a;
    let value = prefactor * (1.0 + parameters.alpha_1 * rs) * logarithm;
    let derivative_rs = prefactor
        * (parameters.alpha_1 * logarithm
            - (1.0 + parameters.alpha_1 * rs) * q_derivative / (q * (q + 1.0)));
    ValueAndDerivative {
        value,
        derivative_rs,
    }
}

/// Spin interpolation f(zeta) and d f / d zeta used by PW92.
#[derive(Clone, Copy)]
struct SpinInterpolation {
    value: f64,
    derivative: f64,
}

#[inline]
fn spin_interpolation(zeta: f64) -> SpinInterpolation {
    let plus = (1.0 + zeta).max(0.0);
    let minus = (1.0 - zeta).max(0.0);
    let denominator = 2.0 * (2.0_f64.powf(1.0 / 3.0) - 1.0);
    SpinInterpolation {
        value: (plus.powf(4.0 / 3.0) + minus.powf(4.0 / 3.0) - 2.0) / denominator,
        derivative: (4.0 / 3.0) * (plus.cbrt() - minus.cbrt()) / denominator,
    }
}

#[inline]
fn nan_output() -> LdaOutput {
    LdaOutput {
        energy_density: f64::NAN,
        potential_alpha: f64::NAN,
        potential_beta: f64::NAN,
    }
}
