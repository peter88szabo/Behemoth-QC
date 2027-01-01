//! Settings for SC-NEVPT2.

/// Where the electron-repulsion integrals come from.
#[derive(Debug, Clone, PartialEq)]
pub enum FactorSource {
    /// Pivoted Cholesky vectors of the AO integrals, decomposed to this
    /// threshold (Eh). The default: an error bound set by one number, no
    /// auxiliary basis, and exact in the limit (tau = 1e-8 reproduces exact
    /// SC-NEVPT2 to 1e-10 on N2/cc-pVDZ).
    Cholesky { threshold: f64 },
    /// Density fitting with a named auxiliary basis.
    Ri { auxiliary_basis: String },
}

impl Default for FactorSource {
    fn default() -> Self {
        Self::Cholesky { threshold: 1.0e-6 }
    }
}

/// How the active-space density products are built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityAlgorithm {
    /// `E_pq Psi` for every `pq` over the whole determinant space, and
    /// `E_rs E_tu Psi` in full-length chunks sized by `max_memory_mb`.
    Full,
    /// Summed over blocks of determinants; nothing full-length but `Psi`
    /// ([`super::active_products_blocked`]).
    Blocked,
}

/// Which one-particle density defines the inactive and virtual orbital
/// energies of a root of a state average (the Dyall `H0` of that root).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitalEnergyReference {
    /// Each root's own density: `F = F^I + F^A[gamma_m]`, re-canonicalised per
    /// root. Angeli's definition (JCP 117, 9138 (2002)), PySCF
    /// `NEVPT(mc, root=i)` and OpenMolcas (`qdnevpt.F`, per-state Fock).
    StateSpecific,
    /// The state-averaged density for every root (Nishimoto's "SA-Fock");
    /// cheaper bookkeeping, misplaces charge-transfer states (Lang 2020).
    StateAveraged,
}

/// How the first-order space is contracted (Angeli, Cimiraglia and Malrieu,
/// JCP 117, 9138 (2002)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NevptVariant {
    /// One perturber per set of inactive/virtual labels (SC-NEVPT2).
    #[default]
    StronglyContracted,
    /// Every active-index string of the class for each set of labels, the
    /// Dyall Hamiltonian diagonalised in that space (PC-NEVPT2; ORCA's
    /// FIC-NEVPT2). Lower than SC in every class, and invariant to rotations
    /// among degenerate inactive or virtual orbitals.
    PartiallyContracted,
}

impl NevptVariant {
    /// `SC-NEVPT2` or `PC-NEVPT2`, for output.
    pub fn label(self) -> &'static str {
        match self {
            Self::StronglyContracted => "SC-NEVPT2",
            Self::PartiallyContracted => "PC-NEVPT2",
        }
    }
}

#[derive(Debug, Clone)]
pub struct NevptOptions {
    pub variant: NevptVariant,
    /// PC-NEVPT2 requires a finite, positive metric cutoff (default 1e-6).
    /// Directions below it or indistinguishable from zero at the numerical
    /// scale of the class are excluded from canonical orthogonalization.
    pub linear_dependency: f64,
    pub factors: FactorSource,
    /// Perturbers with a norm below this are skipped (PySCF `NUMERICAL_ZERO`).
    pub zero_norm: f64,
    /// Lowest inactive orbitals left uncorrelated (excluded from the core
    /// sums, kept in the inactive Fock). 0 matches PySCF, which has no frozen core.
    pub frozen_core: usize,
    /// Which CI root the correction is for ([`super::sc_nevpt2`] only).
    pub root: usize,
    /// How many of the lowest roots of the state average
    /// [`super::sc_nevpt2_roots`] corrects. A state average often carries more
    /// roots than are wanted at second order (to stabilise the orbitals), so
    /// the default is the lowest root only.
    pub roots: usize,
    pub orbital_energies: OrbitalEnergyReference,
    /// Lowest inactive orbitals the CASSCF kept fixed; the per-root
    /// canonicalisation leaves them alone, as the CASSCF's own did (PySCF's
    /// `mc.frozen` convention).
    pub casscf_frozen_core: usize,
    /// Put degenerate inactive/virtual orbitals in the fixed convention of
    /// `casscf::degenerate_convention` after each root's canonicalisation.
    pub fix_degenerate_orbitals: bool,
    /// Memory budget (MB) for the 3-body density build; sets how many
    /// `E_rs E_tu Psi` vectors each thread holds at once.
    pub max_memory_mb: usize,
    pub densities: DensityAlgorithm,
    pub verbosity: u8,
}

impl NevptOptions {
    /// Reject an invalid PC cutoff before decomposition or density builds.
    /// The strongly contracted variant does not use this option.
    pub(super) fn validate_pc(&self) -> anyhow::Result<()> {
        if self.variant == NevptVariant::PartiallyContracted {
            super::pc_space::validate_threshold(self.linear_dependency)?;
        }
        Ok(())
    }
}

impl Default for NevptOptions {
    fn default() -> Self {
        Self {
            variant: NevptVariant::default(),
            linear_dependency: 1.0e-6,
            factors: FactorSource::default(),
            zero_norm: 1.0e-14,
            frozen_core: 0,
            root: 0,
            roots: 1,
            orbital_energies: OrbitalEnergyReference::StateSpecific,
            casscf_frozen_core: 0,
            fix_degenerate_orbitals: true,
            max_memory_mb: 4000,
            // N2 CAS(12,12): 16.1 GB -> 0.5 GB and 20% faster, identical E(2).
            densities: DensityAlgorithm::Blocked,
            verbosity: 1,
        }
    }
}
