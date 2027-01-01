//! Second-order perturbation theory of Møller and Plesset,
//! <https://doi.org/10.1103/PhysRev.46.618>. The derivative modules cite
//! the stationary formulations used for nuclear and electric perturbations.

pub(crate) mod dense_pair_contractions;
pub mod derivatives;
mod driver;
mod effective_two_particle_density;
pub(crate) mod energy;
pub mod frozen_core;
mod gradient;
pub(crate) use gradient::closed_shell_mp2_density;
mod gradient_intermediates;
mod gradient_options;
mod gradient_reference;
#[cfg(test)]
mod gradient_reference_tests;
pub(crate) use gradient_reference::validate_gradient_reference;
mod gradient_output;
mod gradient_result;
pub mod natural_orbitals;
pub mod unrestricted_natural_orbitals;
mod options;
mod output;
mod pair_store;
mod result;

pub use driver::closed_shell_mp2;
pub use derivatives::{closed_shell_mp2_hessian, Pt2Energy, Pt2Gradient, Pt2Hessian};
pub use gradient::closed_shell_mp2_gradient;
pub use gradient_options::Mp2GradientOptions;
pub use gradient_result::{Mp2GradientResult, Mp2GradientTimings};
pub use options::Mp2Options;
pub use result::Mp2Result;

#[cfg(test)]
mod tests;
