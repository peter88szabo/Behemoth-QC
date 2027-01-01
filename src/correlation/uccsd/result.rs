//! Result and timings of an unrestricted CCSD calculation.

use super::triples::TriplesCorrection;

/// Wall seconds per stage, summed over the iterations.
#[derive(Clone, Copy, Debug, Default)]
pub struct UccsdTimings {
    /// Semicanonical orbitals for (T).
    pub semicanonical: f64,
    /// MO factors, the effective one-electron operator and the fixed
    /// Coulomb blocks.
    pub setup: f64,
    pub mp2: f64,
    /// T1 dressing of the factors and the dressed Fock matrices.
    pub dressing: f64,
    pub singles_and_fock: f64,
    /// Driving terms, Fock terms and `W_mnij`.
    pub hole_hole: f64,
    pub ladder: f64,
    pub rings: f64,
    pub diis_and_energy: f64,
    pub iterations: usize,
    pub total: f64,
}

impl UccsdTimings {
    pub fn iteration_seconds(&self) -> f64 {
        self.dressing + self.singles_and_fock + self.hole_hole + self.ladder + self.rings + self.diis_and_energy
    }
}

#[derive(Clone, Debug)]
pub struct UccsdResult {
    pub reference_label: &'static str,
    pub reference_energy: f64,
    /// Iteration 0: UMP2 for a UHF reference.
    pub mp2_correlation_energy: f64,
    pub correlation_energy: f64,
    pub total_energy: f64,
    /// True only after verifying the equations at the last mixed vector.
    pub converged: bool,
    /// Largest |Ω/D| in the final dimensionless DIIS representation, also
    /// available at the iteration limit. Independent same-spin doubles
    /// carry the factor of two used by `Amplitudes::to_vector`.
    pub amplitude_residual_norm: f64,
    pub iterations: usize,
    /// `[alpha, beta]` correlated occupied and virtual orbitals.
    pub active_occupied: [usize; 2],
    pub active_virtual: [usize; 2],
    pub frozen_occupied: usize,
    pub integrals: String,
    pub timings: UccsdTimings,
    /// `E(T)` and its cost, when requested; `total_energy` stays the CCSD one.
    pub triples: Option<TriplesCorrection>,
}
