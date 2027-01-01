//! Conventional frozen-core restricted MP2 energy and analytical gradient.
//!
//! The frozen-core orbital partition, energy, and gradient live here as a
//! separate implementation. The established all-electron MP2 energy and
//! analytical-gradient paths remain independent fallback and regression paths.

mod driver;
mod energy;
mod gradient;
pub(super) use gradient::frozen_core_mp2_density;
mod gradient_intermediates;
mod gradient_output;
mod gradient_pairs;
mod gradient_result;
mod options;
mod orbital_spaces;
mod output;
mod result;

#[cfg(test)]
mod gradient_reference_tests;
#[cfg(test)]
mod gradient_tests;
#[cfg(test)]
mod tests;

pub use driver::closed_shell_frozen_core_mp2;
pub use gradient::closed_shell_frozen_core_mp2_gradient;
pub use gradient_result::FrozenCoreMp2GradientResult;
pub use options::{FrozenCoreMp2Options, FrozenCoreSelection};
pub use orbital_spaces::FrozenCoreOrbitalSpaces;
pub use result::FrozenCoreMp2Result;
