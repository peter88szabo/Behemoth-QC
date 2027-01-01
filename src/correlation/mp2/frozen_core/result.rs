use super::options::FrozenCoreSelection;
use super::orbital_spaces::FrozenCoreOrbitalSpaces;
use crate::correlation::mp2::Mp2Result;

/// Result of a conventional frozen-core MP2 energy calculation.
///
/// `mp2` retains the familiar energy and timing fields. `orbital_spaces` is
/// intentionally preserved as a model fingerprint for the later frozen-core
/// analytical-gradient and geometry-tracking implementation.
#[derive(Debug, Clone)]
pub struct FrozenCoreMp2Result {
    pub mp2: Mp2Result,
    pub selection: FrozenCoreSelection,
    pub orbital_spaces: FrozenCoreOrbitalSpaces,
}
