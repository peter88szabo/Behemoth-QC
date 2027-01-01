//! Fused Perdew-Burke-Ernzerhof exchange plus correlation.
//!
//! The composite is intentionally small, mirroring `Svwn5`: the independently
//! tested exchange and correlation kernels remain available for diagnostics,
//! while ordinary RKS integration obtains their sum through one stable public
//! method.

use super::gga::{GgaFunctional, GgaOutput};
use super::pbe_correlation::PbeCorrelation;
use super::pbe_exchange::PbeExchange;

/// Conventional PBE generalized-gradient functional.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pbe;

impl GgaFunctional for Pbe {
    fn name(&self) -> &'static str {
        "PBE-GGA"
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
        PbeExchange
            .evaluate(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb)
            .add(PbeCorrelation.evaluate(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb))
    }

    #[inline]
    fn evaluate_restricted(&self, density: f64, sigma_total: f64) -> GgaOutput {
        PbeExchange
            .evaluate_restricted(density, sigma_total)
            .add(PbeCorrelation.evaluate_restricted(density, sigma_total))
    }
}
