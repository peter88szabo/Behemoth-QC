//! Settings of a UNOSLGPT2 calculation.

/// Orbitals of the doubly occupied (one-orbital) geminal subspaces. The theory
/// is not invariant to rotations among them: each has its own geminal
/// Hamiltonian with its on-site repulsion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OccupiedOrbitalChoice {
    /// Eigenvectors of the generalized Fock matrix `F = F^alpha + F^beta` of
    /// the SLG reference within the doubly occupied block. Better total
    /// energies in the paper.
    #[default]
    PseudoCanonical,
    /// Foster-Boys localized. Better singlet-triplet gaps in the paper.
    Boys,
}

/// Zero-order Hamiltonian of the virtual space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VirtualPartitioning {
    /// One-electron part only (paper's Eq. 13b): MP2-like cost.
    #[default]
    V1,
    /// One- and two-electron parts (Eq. 13a): needs (VV|VV).
    V2,
}

/// Source of the two-electron integrals.
#[derive(Clone, Debug, PartialEq)]
pub enum UnoslgptIntegrals {
    /// Pivoted Cholesky vectors of the exact integrals, to this threshold (Eh).
    Cholesky(f64),
    /// Density-fitting factors in this JK-fitting auxiliary basis.
    Ri(String),
}

#[derive(Clone, Debug)]
pub struct UnoslgptOptions {
    /// A UNO pair is split (a two-orbital subspace) when the occupation of
    /// its weak partner, `1 - lambda`, exceeds this. Pulay's standard 0.02
    /// (occupations 1.98/0.02); the "wider" setting is 0.005.
    pub split_threshold: f64,
    pub occupied_orbitals: OccupiedOrbitalChoice,
    pub virtual_partitioning: VirtualPartitioning,
    /// Put the triplet root into one geminal (the one with the strongest
    /// split) to describe the M_S = 0 triplet instead of the singlet.
    pub triplet: bool,
    pub integrals: UnoslgptIntegrals,
    /// Number of doubly occupied geminals (lowest diagonal Fock energy)
    /// excluded from every excitation of the second-order correction.
    pub frozen_core_pairs: usize,
    /// Self-consistency of the coupled geminal problems.
    pub max_iterations: usize,
    pub energy_tolerance: f64,
    pub coefficient_tolerance: f64,
    /// Also evaluate the other virtual partitioning (both V1 and V2 printed).
    pub report_both_partitionings: bool,
    pub verbosity: u8,
}

impl Default for UnoslgptOptions {
    fn default() -> Self {
        Self {
            split_threshold: 0.02,
            occupied_orbitals: OccupiedOrbitalChoice::default(),
            virtual_partitioning: VirtualPartitioning::default(),
            triplet: false,
            integrals: UnoslgptIntegrals::Cholesky(1.0e-9),
            frozen_core_pairs: 0,
            max_iterations: 200,
            energy_tolerance: 1.0e-11,
            coefficient_tolerance: 1.0e-9,
            report_both_partitionings: false,
            verbosity: 1,
        }
    }
}
