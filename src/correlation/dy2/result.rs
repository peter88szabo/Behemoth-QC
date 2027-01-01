use super::options::{DenominatorModel, DressedOrbitalSelection};
use super::spectrum::QuasiparticleSpectrum;

/// Energies, dressed spectrum, and diagnostics of a DY2 or MP2-MP2 calculation.
#[derive(Debug, Clone)]
pub struct Dy2Result {
    /// Denominator model that produced this energy.
    ///
    /// One-shot and nonlinear Dyson roots are different approximations with
    /// measurably different energies, so the model is part of the result rather
    /// than an input detail.
    pub denominator_model: DenominatorModel,

    /// Which orbitals were dressed. Occupied-only is the literature-validated
    /// `DY2-occ` scope; dressing virtuals is a different, worse-behaved
    /// approximation and is recorded here so results are never ambiguous.
    pub dressed_orbital_selection: DressedOrbitalSelection,

    /// Total energy of the converged restricted Hartree-Fock reference.
    pub reference_energy: f64,

    /// Opposite-spin contribution to the dressed correlation energy.
    pub opposite_spin_correlation_energy: f64,

    /// Same-spin contribution to the dressed correlation energy.
    pub same_spin_correlation_energy: f64,

    /// Sum of the opposite-spin and same-spin contributions.
    pub correlation_energy: f64,

    /// Reference energy plus the dressed correlation correction.
    pub total_energy: f64,

    /// Correlation-dressed one-particle spectrum and its root diagnostics.
    pub spectrum: QuasiparticleSpectrum,

    /// Number of lowest occupied spatial orbitals excluded from correlation.
    pub frozen_occupied_orbitals: usize,

    /// Number of doubly occupied spatial orbitals included in correlation.
    pub correlated_occupied_orbitals: usize,

    /// Number of virtual spatial orbitals included in correlation.
    pub virtual_orbitals: usize,

    /// Number of spatial occupied-pair and virtual-pair terms evaluated.
    pub excitation_terms: usize,

    /// Smallest absolute dressed double-excitation denominator in Hartree.
    pub smallest_dressed_denominator: f64,

    /// Smallest absolute Hartree-Fock double-excitation denominator in Hartree.
    ///
    /// Comparing this with the dressed value shows whether the dressing opened
    /// or closed the excitation gap, which is the mechanism by which these
    /// methods change the correlation energy.
    pub smallest_hartree_fock_denominator: f64,

    /// Wall-clock time for the AO-to-MO transformations of every integral block.
    pub integral_transformation_seconds: f64,

    /// Wall-clock time spent evaluating self-energies and solving roots.
    pub root_solution_seconds: f64,

    /// Wall-clock time for the dressed MP2 energy contraction.
    pub energy_evaluation_seconds: f64,

    /// Total wall-clock time of the correlation step.
    pub wall_time_seconds: f64,
}
