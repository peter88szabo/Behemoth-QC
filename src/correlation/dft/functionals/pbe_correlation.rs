//! Perdew-Burke-Ernzerhof (PBE) generalized-gradient correlation.
//!
//! PBE correlation adds a gradient correction H to the Perdew-Wang 1992
//! uniform-electron-gas correlation already implemented in
//! `pw92_correlation`:
//! ```text
//! f_c(rs, zeta, t) = epsilon_c^PW92(rs, zeta) + H(rs, zeta, t)
//! ```
//! where t is the dimensionless reduced gradient of the *total* density,
//! ```text
//! t = |grad rho| / (2 phi(zeta) k_s(rs)),   k_s = sqrt(4 k_F / pi),
//! ```
//! phi(zeta) = [(1+zeta)^(2/3) + (1-zeta)^(2/3)] / 2 is the spin-scaling
//! factor, and the gradient correction is
//! ```text
//! H = gamma phi^3 ln(1 + (beta/gamma) t^2 (1 + A t^2)
//!                                      / (1 + A t^2 + A^2 t^4)),
//!
//! A = beta / (gamma (exp(-epsilon_c / (gamma phi^3)) - 1)).
//! ```
//! Unlike exchange, correlation is not exactly spin-separable: H depends on
//! the *total* density gradient and on zeta through phi and through
//! epsilon_c, so both spin channels and the cross gradient invariant
//! sigma_ab enter through the single combined variable
//! sigma_total = sigma_aa + 2 sigma_ab + sigma_bb.
//!
//! J. P. Perdew, K. Burke, and M. Ernzerhof, Physical Review Letters 77,
//! 3865-3868 (1996).

use std::f64::consts::PI;

use super::gga::{GgaFunctional, GgaOutput};
use super::lda::nonnegative_density;
use super::pw92_correlation::epsilon_c_and_derivatives_pbe_base;

/// Densities below this value contribute exactly zero, matching the floor
/// used by every other functional in this crate.
const DENSITY_FLOOR: f64 = 1.0e-30;

/// PBE gradient-correction parameters, Perdew-Burke-Ernzerhof (1996).
const BETA: f64 = 0.066_724_550_603_149_22;
const GAMMA: f64 = 0.031_090_690_869_654_89; // (1 - ln 2) / pi^2

/// Smallest value of 1 +/- zeta used by the spin-scaling derivative.
///
/// Below this threshold phi'(zeta) is evaluated at the threshold itself
/// rather than at the true argument, bounding the otherwise divergent
/// negative-power derivative at exact full polarization.
const ZETA_DERIVATIVE_FLOOR: f64 = 1.0e-9;

/// Perdew-Burke-Ernzerhof generalized-gradient correlation functional.
#[derive(Clone, Copy, Debug, Default)]
pub struct PbeCorrelation;

impl GgaFunctional for PbeCorrelation {
    fn name(&self) -> &'static str {
        "PBE correlation"
    }

    #[inline]
    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
    ) -> GgaOutput {
        let alpha = nonnegative_density(rho_alpha);
        let beta = nonnegative_density(rho_beta);
        let sigma_total =
            nonnegative_density(sigma_aa) + 2.0 * sigma_ab + nonnegative_density(sigma_bb);
        if !alpha.is_finite() || !beta.is_finite() || !sigma_total.is_finite() {
            return nan_output();
        }

        let density = alpha + beta;
        if density <= DENSITY_FLOOR {
            return GgaOutput::default();
        }
        let zeta = ((alpha - beta) / density).clamp(-1.0, 1.0);
        let rs = (3.0 / (4.0 * PI * density)).cbrt();

        let pw92 = epsilon_c_and_derivatives_pbe_base(rs, zeta);
        let gradient = gradient_correction(rs, zeta, density, sigma_total, pw92.value);

        // The PW92 piece follows exactly the chain rule already validated in
        // `Pw92Correlation::evaluate`; the gradient-correction piece follows
        // the identical rs/zeta chain rule derived in `gradient_correction`,
        // plus its own explicit density dependence through t^2 and its own
        // explicit zeta dependence through phi entering t^2.
        let pw92_common = pw92.value - rs * pw92.derivative_rs / 3.0;
        let common = pw92_common + gradient.value
            - rs * gradient.derivative_rs / 3.0
            - (7.0 / 3.0) * gradient.t_squared * gradient.derivative_t_squared;
        let derivative_zeta_total = pw92.derivative_zeta
            + gradient.derivative_zeta_direct
            + gradient.derivative_t_squared * gradient.t_squared_derivative_zeta;

        let potential_alpha = common + (1.0 - zeta) * derivative_zeta_total;
        let potential_beta = common - (1.0 + zeta) * derivative_zeta_total;

        let sigma_potential =
            density * gradient.derivative_t_squared * gradient.t_squared_per_sigma;

        GgaOutput {
            energy_density: density * (pw92.value + gradient.value),
            potential_alpha,
            potential_beta,
            potential_sigma_aa: sigma_potential,
            potential_sigma_ab: 2.0 * sigma_potential,
            potential_sigma_bb: sigma_potential,
        }
    }
}

/// The gradient correction H and the derivatives needed to build the
/// complete PBE correlation potential.
struct GradientCorrection {
    value: f64,
    /// dH/drs at fixed zeta and t^2.
    derivative_rs: f64,
    /// dH/dzeta at fixed rs and t^2 (the direct zeta dependence through phi
    /// and through A; the indirect dependence through t^2 is applied
    /// separately by the caller using `t_squared_derivative_zeta`).
    derivative_zeta_direct: f64,
    /// dH/d(t^2) at fixed rs and zeta.
    derivative_t_squared: f64,
    /// The reduced-gradient invariant t^2 itself, needed for the explicit
    /// density dependence of H beyond its dependence through rs.
    t_squared: f64,
    /// d(t^2)/d(zeta) at fixed density and sigma_total.
    t_squared_derivative_zeta: f64,
    /// d(t^2)/d(sigma_total), a plain constant at fixed density and zeta.
    t_squared_per_sigma: f64,
}

/// Evaluates H(rs, zeta, t^2) and every derivative required by `evaluate`.
///
/// `epsilon_c` is the already-evaluated PW92 correlation energy per electron
/// at this (rs, zeta), reused so this function performs no redundant work.
#[inline]
fn gradient_correction(
    rs: f64,
    zeta: f64,
    density: f64,
    sigma_total: f64,
    epsilon_c: f64,
) -> GradientCorrection {
    // Spin-scaling factor phi(zeta) and its derivative. Both are even
    // functions of zeta, so their zeta derivative vanishes exactly at the
    // unpolarized point, which is what makes the restricted limit symmetric.
    let plus = (1.0 + zeta).max(0.0);
    let minus = (1.0 - zeta).max(0.0);
    let phi = 0.5 * (plus.powf(2.0 / 3.0) + minus.powf(2.0 / 3.0));
    // phi(zeta) is finite and exactly zero at full polarization, but its
    // derivative genuinely diverges there (a real feature of the exact
    // theory, not a numerical artifact). A restricted calculation always
    // holds zeta at exactly zero and never reaches this branch; a future
    // unrestricted driver can encounter a fully polarized point, for example
    // a single electron on one atom. Clamping 1 +/- zeta away from exact
    // zero before the negative-power derivative avoids an infinite or NaN
    // potential there, following the same threshold construction libxc uses
    // for this identical singularity.
    let plus_derivative_argument = plus.max(ZETA_DERIVATIVE_FLOOR);
    let minus_derivative_argument = minus.max(ZETA_DERIVATIVE_FLOOR);
    let phi_derivative_zeta = (1.0 / 3.0)
        * (plus_derivative_argument.powf(-1.0 / 3.0) - minus_derivative_argument.powf(-1.0 / 3.0));
    let phi_cubed = phi * phi * phi;

    // t^2 = sigma_total / (4 C_ks phi^2 rho^(7/3)), with
    // k_s^2 = C_ks rho^(1/3), C_ks = 4 (3 pi^2)^(1/3) / pi.
    let c_ks = 4.0 * (3.0 * PI * PI).cbrt() / PI;
    let rho_seven_thirds = density.powf(7.0 / 3.0);
    let t_squared_per_sigma = 1.0 / (4.0 * c_ks * phi * phi * rho_seven_thirds);
    let t_squared = t_squared_per_sigma * sigma_total;

    // A = beta / (gamma w), w = exp(-epsilon_c / (gamma phi^3)) - 1. exp_m1
    // keeps w accurate even when the exponent is small, which happens near
    // the unpolarized high-density limit where epsilon_c/(gamma phi^3) is
    // itself small.
    let exponent = -epsilon_c / (GAMMA * phi_cubed);
    let w = exponent.exp_m1();
    let a = BETA / (GAMMA * w);

    let t2 = t_squared;
    let t4 = t2 * t2;
    let numerator = t2 + a * t4;
    let denominator = 1.0 + a * t2 + a * a * t4;
    let g = numerator / denominator;
    let u = (BETA / GAMMA) * g;
    let ln1pu = u.ln_1p();
    let value = GAMMA * phi_cubed * ln1pu;

    // dH/du = gamma phi^3 / (1+u); every subsequent derivative below reuses
    // this common factor multiplied by the appropriate d(u)/d(...) term.
    let du_du_factor = GAMMA * phi_cubed / (1.0 + u);

    // dg/d(t^2) at fixed A, from g = N/D with N = t^2 + A t^4.
    let numerator_derivative_t2 = 1.0 + 2.0 * a * t2;
    let denominator_derivative_t2 = a + 2.0 * a * a * t2;
    let g_derivative_t2 = (numerator_derivative_t2 * denominator
        - numerator * denominator_derivative_t2)
        / (denominator * denominator);
    let derivative_t_squared = du_du_factor * (BETA / GAMMA) * g_derivative_t2;

    // dg/dA at fixed t^2, from N = t^2 + A t^4 and D = 1 + A t^2 + A^2 t^4.
    let numerator_derivative_a = t4;
    let denominator_derivative_a = t2 + 2.0 * a * t4;
    let g_derivative_a = (numerator_derivative_a * denominator
        - numerator * denominator_derivative_a)
        / (denominator * denominator);
    let du_da_factor = du_du_factor * (BETA / GAMMA) * g_derivative_a;

    // dA/drs and dA/dzeta through w = exp(exponent) - 1, i.e. dw = (w+1) d(exponent).
    // exponent = -epsilon_c/(gamma phi^3), so
    //   d(exponent)/drs   = -epsilon_c_drs/(gamma phi^3)
    //   d(exponent)/dzeta = -epsilon_c_dzeta/(gamma phi^3) + 3 epsilon_c phi_derivative_zeta/(gamma phi^4)
    // dA/dw = -beta/(gamma w^2).
    let epsilon_c_and_grad = epsilon_c_and_derivatives_pbe_base(rs, zeta);
    let da_dw = -BETA / (GAMMA * w * w);
    let exponent_derivative_rs = -epsilon_c_and_grad.derivative_rs / (GAMMA * phi_cubed);
    let exponent_derivative_zeta = -epsilon_c_and_grad.derivative_zeta / (GAMMA * phi_cubed)
        + 3.0 * epsilon_c * phi_derivative_zeta / (GAMMA * phi_cubed * phi);
    let w_derivative_rs = (w + 1.0) * exponent_derivative_rs;
    let w_derivative_zeta = (w + 1.0) * exponent_derivative_zeta;
    let a_derivative_rs = da_dw * w_derivative_rs;
    let a_derivative_zeta_direct = da_dw * w_derivative_zeta;

    let derivative_rs = du_da_factor * a_derivative_rs;

    // dH/dzeta at fixed rs and t^2 has three sources: the explicit gamma
    // phi^3 prefactor, A's zeta dependence through epsilon_c and phi, and
    // beta/gamma being multiplied by phi through no other path (the overall
    // ln argument carries no independent phi factor beyond A).
    let prefactor_derivative_zeta = 3.0 * GAMMA * phi * phi * phi_derivative_zeta * ln1pu;
    let derivative_zeta_direct =
        prefactor_derivative_zeta + du_da_factor * a_derivative_zeta_direct;

    // d(t^2)/dzeta at fixed density and sigma_total: t^2 is proportional to
    // phi^(-2), so its logarithmic zeta derivative is -2 phi'/phi.
    let t_squared_derivative_zeta = t_squared * (-2.0 * phi_derivative_zeta / phi);

    GradientCorrection {
        value,
        derivative_rs,
        derivative_zeta_direct,
        derivative_t_squared,
        t_squared,
        t_squared_derivative_zeta,
        t_squared_per_sigma,
    }
}

#[inline]
fn nan_output() -> GgaOutput {
    GgaOutput {
        energy_density: f64::NAN,
        potential_alpha: f64::NAN,
        potential_beta: f64::NAN,
        potential_sigma_aa: f64::NAN,
        potential_sigma_ab: f64::NAN,
        potential_sigma_bb: f64::NAN,
    }
}
