/// Canonical restricted closed-shell MP2 energies and calculation dimensions.
#[derive(Debug, Clone)]
pub struct Mp2Result {
    /// Total energy of the converged restricted Hartree-Fock reference.
    pub reference_energy: f64,

    /// Opposite-spin contribution to the MP2 correlation energy.
    pub opposite_spin_correlation_energy: f64,

    /// Same-spin contribution to the MP2 correlation energy.
    pub same_spin_correlation_energy: f64,

    /// Sum of the opposite-spin and same-spin MP2 contributions.
    pub correlation_energy: f64,

    /// Restricted Hartree-Fock energy plus the MP2 correlation correction.
    pub total_energy: f64,

    /// Number of lowest occupied spatial orbitals excluded from correlation.
    pub frozen_occupied_orbitals: usize,

    /// Number of doubly occupied spatial orbitals included in correlation.
    pub correlated_occupied_orbitals: usize,

    /// Number of virtual spatial orbitals included in correlation.
    pub virtual_orbitals: usize,

    /// Number of spatial occupied-pair and virtual-pair terms evaluated.
    pub excitation_terms: usize,

    /// Smallest absolute orbital-energy denominator encountered in Hartree.
    pub smallest_denominator: f64,

    /// Wall-clock time for the AO-to-occupied-virtual MO integral transformation.
    pub integral_transformation_seconds: f64,

    /// Wall-clock time for evaluating the MP2 denominator and energy expression.
    pub energy_evaluation_seconds: f64,

    /// Wall-clock time spent transforming integrals and evaluating MP2 energy.
    pub wall_time_seconds: f64,
}
