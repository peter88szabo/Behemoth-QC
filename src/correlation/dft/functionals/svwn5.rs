//! Fused Slater-Dirac exchange plus VWN5 correlation.
//!
//! The composite is intentionally small: the independently tested exchange
//! and correlation kernels remain available for diagnostics, while ordinary
//! RKS integration obtains their sum through one stable public method.

use super::dirac_exchange::DiracExchange;
use super::lda::{LdaFunctional, LdaOutput};
use super::vwn5::Vwn5Correlation;

/// Conventional SVWN5 local spin-density functional.
#[derive(Clone, Copy, Debug, Default)]
pub struct Svwn5;

impl LdaFunctional for Svwn5 {
    fn name(&self) -> &'static str {
        "SVWN5-LDA"
    }

    /// Evaluates exchange and correlation at the same pair of spin densities.
    #[inline]
    fn evaluate(&self, rho_alpha: f64, rho_beta: f64) -> LdaOutput {
        DiracExchange
            .evaluate(rho_alpha, rho_beta)
            .add(Vwn5Correlation.evaluate(rho_alpha, rho_beta))
    }

    #[inline]
    fn evaluate_restricted(&self, density: f64) -> LdaOutput {
        DiracExchange
            .evaluate_restricted(density)
            .add(Vwn5Correlation.evaluate_restricted(density))
    }
}
