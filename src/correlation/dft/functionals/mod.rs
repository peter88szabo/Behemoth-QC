//! Local-density exchange and correlation functionals.
//!
//! This module contains only the mathematical density-functional kernels. It
//! deliberately knows nothing about molecular grids, AO values, density
//! matrices, or SCF convergence. That separation permits every formula and
//! analytic density derivative to be tested before numerical integration is
//! involved.

mod choice;
mod dirac_exchange;
mod gga;
mod lda;
#[cfg(feature = "libxc")]
mod libxc;
mod mgga;
mod no_semilocal;
mod pbe;
mod pbe_correlation;
mod pbe_exchange;
mod pw92_correlation;
mod slater_pw92;
mod svwn5;
mod vwn5;

pub use choice::LdaFunctionalChoice;
pub use dirac_exchange::DiracExchange;
pub use gga::{
    GgaFunctional, GgaKernelFunctional, GgaOutput, GgaThirdDerivativeFunctional,
    RestrictedGgaKernelOutput, RestrictedGgaThirdDerivativeOutput, SpinGgaKernelOutput,
    SpinGgaThirdDerivativeOutput,
};
pub use lda::{
    LdaFunctional, LdaKernelChannel, LdaKernelFunctional, LdaKernelOutput, LdaOutput,
    LdaThirdDerivativeFunctional, LdaThirdDerivativeOutput,
};
#[cfg(feature = "libxc")]
pub(crate) use libxc::{spin_index, SpinHigher};
#[cfg(feature = "libxc")]
pub use libxc::{
    libxc_semilocal_family, LibxcAssembledGga, LibxcAssembledHybridMgga, LibxcAssembledLda,
    LibxcAssembledMgga, LibxcFunctionalRole, LibxcGga, LibxcGgaPair, LibxcHybridGga,
    LibxcHybridMgga, LibxcLda, LibxcLdaPair, LibxcMgga, LibxcMggaPair, LibxcSemilocalFamily,
    Pbeh3cGga,
};
#[cfg(feature = "libxc")]
pub(crate) use mgga::packed_mgga_index;
pub use mgga::{
    MggaFunctional, MggaKernelFunctional, MggaKernelOutput, MggaOutput,
    MggaThirdDerivativeFunctional, MggaThirdDerivativeOutput, RestrictedMggaKernelOutput,
    RestrictedMggaThirdDerivativeOutput,
};
pub use no_semilocal::NoSemilocal;
pub use pbe::Pbe;
pub use pbe_correlation::PbeCorrelation;
pub use pbe_exchange::PbeExchange;
pub use pw92_correlation::Pw92Correlation;
pub use slater_pw92::Spw92;
pub use svwn5::Svwn5;
pub use vwn5::Vwn5Correlation;

#[cfg(test)]
mod gga_tests;
#[cfg(all(test, feature = "libxc"))]
mod libxc_tests;
#[cfg(test)]
mod tests;
