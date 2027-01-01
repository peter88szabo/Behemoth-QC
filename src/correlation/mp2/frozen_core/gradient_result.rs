//! Public result of a conventional frozen-core MP2 analytical gradient.

use crate::correlation::mp2::Mp2GradientResult;

use super::options::FrozenCoreSelection;
use super::orbital_spaces::FrozenCoreOrbitalSpaces;

/// Frozen-core model fingerprint together with the ordinary gradient result.
#[derive(Debug, Clone)]
pub struct FrozenCoreMp2GradientResult {
    /// Energy, gradient components, response diagnostics, and timings.
    pub mp2_gradient: Mp2GradientResult,
    /// Original user selection retained for checkpoint and geometry tracking.
    pub selection: FrozenCoreSelection,
    /// Validated canonical RHF orbital partition used by this calculation.
    pub orbital_spaces: FrozenCoreOrbitalSpaces,
    /// Frobenius norm of the symmetric P(K,i) occupied-density block.
    pub core_active_density_norm: f64,
}

impl FrozenCoreMp2GradientResult {
    /// Largest absolute Cartesian component in Hartree per bohr.
    pub fn maximum_component(&self) -> f64 {
        self.mp2_gradient.maximum_component()
    }
}
