//! SPC/Fw flexible water: published parameters, explicit topology, and the
//! energy/gradient kernel. Each lives in its own file; this file only declares.

mod parameters;
pub mod spcfw;
mod topology;

pub use parameters::SpcFwParameters;
pub use spcfw::{spcfw_energy_and_gradient, SpcFwEnergy};
pub use topology::{WaterTopology, WaterTopologyError};

#[cfg(test)]
mod spcfw_tests;
