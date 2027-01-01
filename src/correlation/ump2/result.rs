/// Canonical unrestricted (UHF-reference) MP2 energies and calculation dimensions.
#[derive(Debug, Clone)]
pub struct UmpResult {
    /// Total energy of the converged UHF reference.
    pub reference_energy: f64,

    /// Alpha-alpha (same-spin) contribution to the MP2 correlation energy.
    pub alpha_alpha_correlation_energy: f64,

    /// Beta-beta (same-spin) contribution to the MP2 correlation energy.
    pub beta_beta_correlation_energy: f64,

    /// Alpha-beta (opposite-spin) contribution to the MP2 correlation energy.
    /// Coulomb-only: the opposite-spin exchange integral is exactly zero for
    /// orthogonal spin functions, so no antisymmetrization term appears here.
    pub alpha_beta_correlation_energy: f64,

    /// Sum of the three spin-sector contributions.
    pub correlation_energy: f64,

    /// UHF total energy plus the UMP2 correlation correction.
    pub total_energy: f64,

    pub frozen_alpha_occupied_orbitals: usize,
    pub frozen_beta_occupied_orbitals: usize,
    pub correlated_alpha_occupied_orbitals: usize,
    pub correlated_beta_occupied_orbitals: usize,
    pub alpha_virtual_orbitals: usize,
    pub beta_virtual_orbitals: usize,

    /// Smallest absolute orbital-energy denominator encountered in Hartree,
    /// across all three spin sectors.
    pub smallest_denominator: f64,

    /// Wall-clock time for the three AO-to-MO integral transformations
    /// (alpha-alpha, beta-beta, alpha-beta).
    pub integral_transformation_seconds: f64,

    /// Wall-clock time for evaluating the UMP2 denominators and energy expression.
    pub energy_evaluation_seconds: f64,

    /// Wall-clock time spent transforming integrals and evaluating the UMP2 energy.
    pub wall_time_seconds: f64,
}
