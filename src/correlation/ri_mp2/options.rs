use anyhow::{bail, Result};

use crate::correlation::mp2::frozen_core::FrozenCoreSelection;
use crate::molecule::Molecule;
use crate::numeric::memory::default_max_memory_mb;

/// Frozen occupied space used by an RI-MP2 calculation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum RiFrozenCoreSelection {
    #[default]
    /// Freezes chemically inactive inner shells from the atomic numbers.
    ChemicalCore,
    /// Uses an explicit selection compatible with conventional frozen-core MP2.
    Explicit(FrozenCoreSelection),
    /// Molecular electron count to restore once the real sites and ECPs
    /// of the reference molecule are known.
    UnfreezeElectrons(usize),
}

impl From<crate::correlation::frozen_core::FrozenCorePolicy> for RiFrozenCoreSelection {
    /// `mp2_frozen_core` for RI-MP2: `auto` keeps the chemical-core path (the
    /// shared table), `none` and a count become explicit selections. The CLI
    /// used to ignore the keyword for RI-MP2 altogether.
    fn from(policy: crate::correlation::frozen_core::FrozenCorePolicy) -> Self {
        use crate::correlation::frozen_core::FrozenCorePolicy;
        match policy {
            FrozenCorePolicy::ChemicalCore => Self::ChemicalCore,
            FrozenCorePolicy::UnfreezeElectrons(n) => Self::UnfreezeElectrons(n),
            FrozenCorePolicy::AllElectron => Self::Explicit(FrozenCoreSelection::LowestOccupied(0)),
            FrozenCorePolicy::LowestOccupied(count) => {
                Self::Explicit(FrozenCoreSelection::LowestOccupied(count))
            }
        }
    }
}

/// Controls the correlation fit independently of the RHF reference.
#[derive(Clone, Debug)]
pub struct RiMp2Options {
    /// Correlation-fitting basis file from the Behemoth basis directory.
    pub auxiliary_basis: String,
    /// Frozen occupied orbital policy. Chemical core is the production default.
    pub frozen_core: RiFrozenCoreSelection,
    /// Maximum memory for integral transformations and intermediates in MiB.
    pub max_memory_mb: usize,
    /// Smallest permitted absolute MP2 denominator in Hartree.
    pub denominator_tolerance: f64,
    /// Controls the calculation summary. Zero is silent.
    pub verbosity: u8,
}

impl Default for RiMp2Options {
    fn default() -> Self {
        Self {
            auxiliary_basis: "cc-pvdz-rifit".to_string(),
            frozen_core: RiFrozenCoreSelection::ChemicalCore,
            max_memory_mb: default_max_memory_mb(),
            denominator_tolerance: 1.0e-12,
            verbosity: 1,
        }
    }
}

impl RiMp2Options {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.auxiliary_basis.trim().is_empty() {
            bail!("RI-MP2 requires a correlation-fitting auxiliary basis name");
        }
        if self.max_memory_mb == 0 {
            bail!("RI-MP2 max_memory_mb must be greater than zero");
        }
        if !self.denominator_tolerance.is_finite() || self.denominator_tolerance <= 0.0 {
            bail!("RI-MP2 denominator tolerance must be finite and positive");
        }
        Ok(())
    }

    pub(crate) fn resolved_selection(&self, molecule: &Molecule) -> Result<FrozenCoreSelection> {
        match &self.frozen_core {
            RiFrozenCoreSelection::Explicit(selection) => Ok(selection.clone()),
            RiFrozenCoreSelection::UnfreezeElectrons(n) => {
                use crate::correlation::frozen_core::FrozenCorePolicy;
                let frozen = FrozenCorePolicy::UnfreezeElectrons(*n).requested_orbitals(molecule)?;
                Ok(FrozenCoreSelection::LowestOccupied(frozen))
            }
            RiFrozenCoreSelection::ChemicalCore => {
                // Match the chemical core of conventional MP2.
                let frozen = crate::correlation::frozen_core::chemical_core_orbitals(molecule)?;
                Ok(FrozenCoreSelection::LowestOccupied(frozen))
            }
        }
    }
}
