//! Correlation-only RI-MP2 and RI-UMP2 energies and analytical derivatives.
//!
//! RI-MP2, Bernholdt and Harrison, <https://doi.org/10.1016/0009-2614(96)00054-1>.
//! For first derivatives see Weigend and Häser, <https://doi.org/10.1007/S002140050269>.

mod driver;
pub(crate) mod energy;
pub(crate) mod factors;
mod gradient;
mod gradient_intermediates;
mod gradient_output;
mod gradient_pairs;
mod gradient_result;
mod metric;
mod options;
mod output;
mod result;
mod separable_density;
pub(crate) mod unrestricted;

pub use driver::closed_shell_frozen_core_ri_mp2;
pub use gradient::closed_shell_frozen_core_ri_mp2_gradient;
pub use gradient_result::{RiMp2GradientResult, RiMp2GradientTimings};
pub use options::{RiFrozenCoreSelection, RiMp2Options};
pub use result::{RiMp2Result, RiMp2Timings};
pub use unrestricted::{unrestricted_ri_mp2, RiUmp2Result};
pub use super::mp2::derivatives::{
    closed_shell_frozen_core_ri_mp2_hessian, unrestricted_ri_mp2_gradient, unrestricted_ri_mp2_hessian,
};

#[cfg(test)]
mod tests;
