//! Public selection type for the supported local-density functionals.
//!
//! A value enum keeps the RKS integrator monomorphized and allocation-free
//! while allowing callers to switch between independently implemented LDA
//! correlation parameterizations through `RksOptions`.

use super::lda::{LdaFunctional, LdaOutput};
use super::slater_pw92::Spw92;
use super::svwn5::Svwn5;

/// Restricted local-density functional available to the RKS driver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LdaFunctionalChoice {
    /// Slater exchange with the Vosko-Wilk-Nusair fifth correlation set.
    #[default]
    Svwn5,
    /// Slater exchange with the Perdew-Wang 1992 correlation parameterization.
    SlaterPw92,
    Svwn5Legacy,
    SlaterPw92Legacy,
}

impl LdaFunctionalChoice {
    /// Short label printed in RKS output and suitable for a calculation log.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Svwn5 => "SVWN5-LDA (LibXC)",
            Self::Svwn5Legacy => "SVWN5-LDA-LEGACY",
            Self::SlaterPw92 => "SPW92-LDA (LibXC)",
            Self::SlaterPw92Legacy => "SPW92-LDA-LEGACY",
        }
    }
}

impl LdaFunctional for LdaFunctionalChoice {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        (*self).name()
    }

    #[inline]
    fn evaluate(&self, rho_alpha: f64, rho_beta: f64) -> LdaOutput {
        match self {
            Self::Svwn5 | Self::Svwn5Legacy => Svwn5.evaluate(rho_alpha, rho_beta),
            Self::SlaterPw92 | Self::SlaterPw92Legacy => Spw92.evaluate(rho_alpha, rho_beta),
        }
    }

    #[inline]
    fn evaluate_restricted(&self, density: f64) -> LdaOutput {
        match self {
            Self::Svwn5 | Self::Svwn5Legacy => Svwn5.evaluate_restricted(density),
            Self::SlaterPw92 | Self::SlaterPw92Legacy => Spw92.evaluate_restricted(density),
        }
    }
}
