//! Fused Slater-Dirac exchange plus Perdew-Wang 1992 correlation.
//!
//! The separate exchange and PW92 correlation kernels remain independently
//! testable.  This composite is the ordinary LDA_X,LDA_C_PW choice exposed by
//! the restricted Kohn-Sham driver.

use super::dirac_exchange::DiracExchange;
use super::lda::{LdaFunctional, LdaOutput};
use super::pw92_correlation::Pw92Correlation;

/// Conventional Slater exchange plus PW92 local correlation functional.
#[derive(Clone, Copy, Debug, Default)]
pub struct Spw92;

impl LdaFunctional for Spw92 {
    fn name(&self) -> &'static str {
        "SPW92-LDA"
    }

    #[inline]
    fn evaluate(&self, rho_alpha: f64, rho_beta: f64) -> LdaOutput {
        DiracExchange
            .evaluate(rho_alpha, rho_beta)
            .add(Pw92Correlation.evaluate(rho_alpha, rho_beta))
    }

    #[inline]
    fn evaluate_restricted(&self, density: f64) -> LdaOutput {
        DiracExchange
            .evaluate_restricted(density)
            .add(Pw92Correlation.evaluate_restricted(density))
    }
}
