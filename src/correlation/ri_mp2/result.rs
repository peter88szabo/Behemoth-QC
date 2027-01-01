use crate::correlation::mp2::frozen_core::{FrozenCoreOrbitalSpaces, FrozenCoreSelection};
use crate::correlation::mp2::Mp2Result;

/// Detailed wall times for a correlation-only RI-MP2 energy calculation.
#[derive(Clone, Copy, Debug, Default)]
pub struct RiMp2Timings {
    pub three_center_and_metric_seconds: f64,
    pub metric_factorization_seconds: f64,
    pub ao_to_mo_and_whitening_seconds: f64,
    pub pair_energy_seconds: f64,
    pub wall_time_seconds: f64,
}

/// Frozen-core RI-MP2 energy and reproducibility metadata.
#[derive(Clone, Debug)]
pub struct RiMp2Result {
    pub mp2: Mp2Result,
    pub auxiliary_basis: String,
    pub auxiliary_functions: usize,
    pub selection: FrozenCoreSelection,
    pub orbital_spaces: FrozenCoreOrbitalSpaces,
    pub timings: RiMp2Timings,
}
