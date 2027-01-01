use anyhow::{bail, Result};

use crate::numeric::memory::default_max_memory_mb;

/// Selects the occupied molecular orbitals excluded from MP2 correlation.
///
/// Orbital numbers in `OccupiedMoIndices` are zero-based Rust indices into the
/// canonical RHF molecular-orbital coefficient matrix. They must designate
/// occupied orbitals only. `LowestOccupied` is the usual frozen-core model
/// and retains the fastest selected-block AO-to-MO transformation path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrozenCoreSelection {
    /// Freeze the specified number of lowest canonical occupied orbitals.
    LowestOccupied(usize),
    /// Freeze an explicit set of canonical occupied molecular-orbital indices.
    OccupiedMoIndices(Vec<usize>),
}

impl Default for FrozenCoreSelection {
    fn default() -> Self {
        Self::LowestOccupied(0)
    }
}

/// Controls a conventional closed-shell frozen-core MP2 energy calculation.
///
/// The RHF reference always remains all-electron. This choice changes only
/// the occupied orbitals admitted to the MP2 excitation manifold.
#[derive(Debug, Clone)]
pub struct FrozenCoreMp2Options {
    /// Maximum memory available to MP2 transformations and intermediates in MiB.
    pub max_memory_mb: usize,

    /// Frozen occupied molecular orbitals in the canonical RHF reference.
    pub selection: FrozenCoreSelection,

    /// Smallest allowed absolute orbital-energy denominator in Hartree.
    pub denominator_tolerance: f64,

    /// Controls the standard frozen-core MP2 summary. Zero is silent.
    pub verbosity: u8,
}

impl Default for FrozenCoreMp2Options {
    fn default() -> Self {
        Self {
            max_memory_mb: default_max_memory_mb(),
            selection: FrozenCoreSelection::default(),
            denominator_tolerance: 1.0e-12,
            verbosity: 1,
        }
    }
}

impl FrozenCoreMp2Options {
    /// Validates method-wide numerical controls before transformations begin.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.max_memory_mb == 0 {
            bail!("frozen-core MP2 max_memory_mb must be greater than zero");
        }
        if !self.denominator_tolerance.is_finite() || self.denominator_tolerance <= 0.0 {
            bail!("frozen-core MP2 denominator_tolerance must be finite and greater than zero");
        }
        Ok(())
    }
}
