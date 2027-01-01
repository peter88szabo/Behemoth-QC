//! Geometry derivatives of atom-centred molecular Gaussian integrals.
//!
//! The derivatives here move nuclei at fixed exponents, coefficients and
//! Cartesian axes. Lengths are in bohr and energies are in hartree. The
//! contracted results are **explicit** (fixed AO density) terms. The orbital
//! response and the exchange-correlation quadrature belong to the SCF Hessian.
//!
//! A local integral carries derivatives with respect to centre *roles*. The
//! last role is eliminated by translation. Restore it only on extraction or
//! when scattering to nuclei. Distinct roles may be on the same atom.

mod centers;
mod coulomb;
#[cfg(test)]
mod coulomb_tests;
mod direct;
mod horizontal;
#[cfg(test)]
mod libcint_tests;
mod molecular;
#[cfg(test)]
mod molecular_reference_tests;
#[cfg(test)]
mod molecular_tests;
mod one_electron;
#[cfg(test)]
mod one_electron_tests;
mod ri;
#[cfg(test)]
mod ri_tests;
#[cfg(test)]
mod shift_reference;
mod vertical;

pub use centers::{AttractionDerivatives, EriDerivatives, IntegralDerivatives, PairDerivatives};
pub(crate) use direct::{correlated, optical};
#[cfg(feature = "libxc")]
pub(crate) use direct::excited as excited_integrals;
pub use coulomb::{EriHessianEngine, MetricHessianEngine, ThreeCenterHessianEngine};
pub use molecular::{
    one_electron_derivatives, restricted_integral_derivatives, unrestricted_integral_derivatives,
    IntegralHessian, IntegralHessianOptions, OneElectronContribution,
};
pub use one_electron::{nuclear_attraction, nuclear_repulsion, overlap_kinetic};
pub(crate) use one_electron::{position_derivatives, position_response, OneElectronPair};
pub use ri::{RiDerivativeBlock, RiHessianEngine};
pub(crate) use ri::RiDerivativeEngine;
