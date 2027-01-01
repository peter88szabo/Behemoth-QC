//! Perdew-Burke-Ernzerhof (PBE) generalized-gradient exchange.
//!
//! PBE exchange obeys the exact spin-scaling relation of every local and
//! semilocal exchange functional,
//! ```text
//! E_x[rho_alpha, rho_beta] = (1/2) (E_x^unpolarized[2 rho_alpha]
//!                                   + E_x^unpolarized[2 rho_beta]),
//! ```
//! so it is evaluated independently for each spin channel and has no
//! dependence on the cross gradient invariant sigma_ab. Substituting the
//! unpolarized PBE exchange energy density
//! ```text
//! e_x(n, s) = -3/4 (6/pi)^(1/3) n^(4/3) F(s^2)
//! ```
//! with n = 2 rho_sigma and the reduced density gradient
//! ```text
//! s = |grad rho_sigma| / (2 (6 pi^2)^(1/3) rho_sigma^(4/3))
//! ```
//! gives, after the spin-scaling factor of one-half cancels the factor of two
//! from n = 2 rho_sigma raised to the four-thirds power, exactly the
//! spin-resolved Slater-Dirac exchange energy density from `DiracExchange`
//! multiplied by the PBE enhancement factor:
//! ```text
//! e_x[rho_alpha, rho_beta] = sum_sigma e_x^Slater(rho_sigma) F(s_sigma^2).
//! ```
//! The enhancement factor is evaluated in the cancellation-free form
//! ```text
//! F(s^2) = 1 + kappa mu s^2 / (kappa + mu s^2)
//! ```
//! which never subtracts two comparable numbers, unlike the algebraically
//! equivalent 1 + kappa - kappa/(1 + mu s^2/kappa).
//!
//! J. P. Perdew, K. Burke, and M. Ernzerhof, Physical Review Letters 77,
//! 3865-3868 (1996).

use std::f64::consts::PI;

use super::gga::{GgaFunctional, GgaOutput};
use super::lda::nonnegative_density;

/// Densities below this value contribute exactly zero, matching the floor
/// used by every other functional in this crate.
const DENSITY_FLOOR: f64 = 1.0e-30;

/// PBE enhancement-factor parameters, Perdew-Burke-Ernzerhof (1996).
const KAPPA: f64 = 0.8040;
const MU: f64 = 0.219_514_972_764_517_1;

/// Perdew-Burke-Ernzerhof generalized-gradient exchange functional.
#[derive(Clone, Copy, Debug, Default)]
pub struct PbeExchange;

/// Energy density and derivatives contributed by one spin channel.
struct ChannelOutput {
    energy_density: f64,
    potential_density: f64,
    potential_sigma: f64,
}

impl GgaFunctional for PbeExchange {
    fn name(&self) -> &'static str {
        "PBE exchange"
    }

    #[inline]
    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        _sigma_ab: f64,
        sigma_bb: f64,
    ) -> GgaOutput {
        let alpha = channel(rho_alpha, sigma_aa);
        let beta = channel(rho_beta, sigma_bb);
        GgaOutput {
            energy_density: alpha.energy_density + beta.energy_density,
            potential_alpha: alpha.potential_density,
            potential_beta: beta.potential_density,
            potential_sigma_aa: alpha.potential_sigma,
            potential_sigma_ab: 0.0,
            potential_sigma_bb: beta.potential_sigma,
        }
    }

    // The trait default evaluate_restricted (rho/2, rho/2, sigma/4 in every
    // channel) is exact here: it calls evaluate() above, which already
    // returns potential_sigma_ab = 0.0 unconditionally, matching exchange's
    // genuine lack of any cross-spin gradient dependence. An override that
    // instead assigned the diagonal channel's potential_sigma to sigma_ab was
    // tried and found wrong: it silently invented a nonzero cross term and
    // was caught by the independent PySCF/libxc reference comparison.
}

/// Evaluates one spin channel's Slater-times-enhancement exchange energy and
/// its density and gradient-invariant derivatives.
///
/// `sigma` is grad(rho) . grad(rho) for this channel's own density; PBE
/// exchange never mixes the two spin channels, so the caller supplies only
/// the diagonal invariant for the channel being evaluated.
#[inline]
fn channel(rho: f64, sigma: f64) -> ChannelOutput {
    let density = nonnegative_density(rho);
    let gradient_squared = nonnegative_density(sigma);
    if !density.is_finite() || !gradient_squared.is_finite() || density <= DENSITY_FLOOR {
        return ChannelOutput {
            energy_density: 0.0,
            potential_density: 0.0,
            potential_sigma: 0.0,
        };
    }

    // Slater-Dirac exchange energy density and its exact density derivative
    // for this one spin channel, matching `DiracExchange::evaluate` exactly.
    let slater_prefactor = -0.75 * (6.0 / PI).cbrt();
    let density_four_thirds = density * density.cbrt();
    let slater_energy_density = slater_prefactor * density_four_thirds;

    // Reduced gradient squared, s^2 = c_s^2 sigma / rho^(8/3), built without
    // ever dividing by a quantity that can vanish before the density floor
    // has already routed the point to the zero branch above.
    let reduced_gradient_scale = 1.0 / (2.0 * (6.0 * PI * PI).cbrt());
    let inverse_density_four_thirds = density_four_thirds.recip();
    let s_squared = reduced_gradient_scale
        * reduced_gradient_scale
        * gradient_squared
        * inverse_density_four_thirds
        * inverse_density_four_thirds;

    // Cancellation-free enhancement factor and its derivative with respect
    // to s^2, both finite at s^2 = 0: F(0) = 1, F'(0) = mu.
    let denominator = KAPPA + MU * s_squared;
    let enhancement = 1.0 + KAPPA * MU * s_squared / denominator;
    let enhancement_derivative = KAPPA * KAPPA * MU / (denominator * denominator);

    let energy_density = slater_energy_density * enhancement;

    // d(e)/d(rho) = (4/3) e_Slater/rho * [F - 2 s^2 F'], from differentiating
    // rho^(4/3) F(s^2(rho, sigma)) and using d(s^2)/d(rho) = -(8/3) s^2/rho.
    let potential_density = (4.0 / 3.0)
        * (slater_energy_density / density)
        * (enhancement - 2.0 * s_squared * enhancement_derivative);

    // d(e)/d(sigma) = e_Slater * F'(s^2) * d(s^2)/d(sigma), and
    // d(s^2)/d(sigma) = c_s^2 / rho^(8/3) is exactly s^2/sigma when sigma is
    // nonzero; the scale-squared form is used directly so no division by
    // sigma is ever needed.
    let potential_sigma = slater_energy_density
        * enhancement_derivative
        * reduced_gradient_scale
        * reduced_gradient_scale
        * inverse_density_four_thirds
        * inverse_density_four_thirds;

    ChannelOutput {
        energy_density,
        potential_density,
        potential_sigma,
    }
}
