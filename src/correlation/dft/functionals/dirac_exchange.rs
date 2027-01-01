//! Slater-Dirac local exchange energy and potential.
//!
//! This is the exchange component of SVWN5. It evaluates the uniform-electron
//! gas exchange expression independently for alpha and beta densities and
//! returns its exact first density derivatives.
//!
//! P. A. M. Dirac, Proceedings of the Cambridge Philosophical Society 26,
//! 376-385 (1930).
//! J. C. Slater, Physical Review 81, 385-390 (1951).

use std::f64::consts::PI;

use super::lda::{nonnegative_density, LdaFunctional, LdaOutput};

/// Spin-resolved Slater-Dirac exchange functional.
#[derive(Clone, Copy, Debug, Default)]
pub struct DiracExchange;

impl LdaFunctional for DiracExchange {
    fn name(&self) -> &'static str {
        "Slater-Dirac exchange"
    }

    /// Evaluates exchange without numerical differentiation or temporary data.
    #[inline]
    fn evaluate(&self, rho_alpha: f64, rho_beta: f64) -> LdaOutput {
        let alpha = nonnegative_density(rho_alpha);
        let beta = nonnegative_density(rho_beta);
        if !alpha.is_finite() || !beta.is_finite() {
            return LdaOutput {
                energy_density: f64::NAN,
                potential_alpha: f64::NAN,
                potential_beta: f64::NAN,
            };
        }

        // The spin-scaling form uses one constant for each independent spin
        // density. Multiplying rho^(4/3) as rho times its cube root is cheaper
        // than a general power and preserves the exact zero-density limit.
        let potential_prefactor = -(6.0 / PI).cbrt();
        let alpha_root = alpha.cbrt();
        let beta_root = beta.cbrt();
        let potential_alpha = potential_prefactor * alpha_root;
        let potential_beta = potential_prefactor * beta_root;
        let energy_density = 0.75 * (alpha * potential_alpha + beta * potential_beta);

        LdaOutput {
            energy_density,
            potential_alpha,
            potential_beta,
        }
    }

    #[inline]
    fn evaluate_restricted(&self, density: f64) -> LdaOutput {
        let density = nonnegative_density(density);
        if !density.is_finite() {
            return LdaOutput {
                energy_density: f64::NAN,
                potential_alpha: f64::NAN,
                potential_beta: f64::NAN,
            };
        }
        let potential = -(3.0 / PI).cbrt() * density.cbrt();
        LdaOutput {
            energy_density: 0.75 * density * potential,
            potential_alpha: potential,
            potential_beta: potential,
        }
    }
}
