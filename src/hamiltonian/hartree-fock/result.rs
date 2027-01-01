use crate::molecule_integrals::PackedAoEri;
use ndarray::{Array2, Array4};

use super::options::{HartreeFockTwoElectronMode, RhfBasisRepresentation};
use crate::integrals::ri_jk::GaussianBasisIdentity;

/// Diagnostic values recorded after one closed-shell SCF density update.
#[derive(Debug, Clone)]
pub struct RhfIteration {
    /// One-based SCF iteration number.
    pub iteration: usize,
    /// Electronic Hartree-Fock energy in Hartree.
    pub electronic_energy: f64,
    /// Electronic plus nuclear-repulsion energy in Hartree.
    pub total_energy: f64,
    /// Absolute energy change from the preceding density update.
    pub energy_change: f64,
    /// Root mean square change of the spin-summed AO density matrix.
    pub density_rms: f64,
    /// Root mean square F P S minus S P F residual for the updated density.
    pub commutator_rms: f64,
}

/// Converged restricted closed-shell Hartree-Fock wavefunction and energies.
#[derive(Debug, Clone)]
pub struct RhfResult {
    /// External operator snapshot used during SCF; its electronic energy is
    /// already in `electronic_energy`, and its nuclear energy in `nuclear_repulsion_energy`.
    pub embedding: Option<crate::embedding::PreparedGaussianEmbedding>,
    /// Angular representation used by every AO-indexed result matrix.
    pub basis_representation: RhfBasisRepresentation,
    /// Actual two-electron energy model, independent of ERI storage/algorithm.
    pub two_electron_mode: HartreeFockTwoElectronMode,
    pub(crate) reference_identity: GaussianBasisIdentity,

    /// For an Aufbau SCF, the energy step, density step and commutator
    /// must all pass their tolerances, and the final determinant must agree
    /// with the occupied subspace of the rebuilt unshifted matrix.
    pub converged: bool,
    /// Total electronic plus nuclear-repulsion energy in Hartree.
    pub total_energy: f64,
    /// Electronic Hartree-Fock energy in Hartree.
    pub electronic_energy: f64,
    /// Classical nuclear-repulsion energy in Hartree.
    pub nuclear_repulsion_energy: f64,
    /// Number of occupied, doubly occupied spatial molecular orbitals.
    pub occupied_orbitals: usize,
    /// Canonical spatial-orbital energies in ascending order.
    pub orbital_energies: Vec<f64>,
    /// Canonical spatial molecular-orbital coefficients.
    pub molecular_orbitals: Array2<f64>,
    /// Spin-summed AO density matrix with occupancy two per occupied MO.
    pub density: Array2<f64>,
    /// Final AO Fock matrix built from the returned density.
    pub fock: Array2<f64>,
    /// One-electron core Hamiltonian containing kinetic and nuclear attraction.
    pub core_hamiltonian: Array2<f64>,
    /// AO overlap matrix used by the generalized eigenvalue problem.
    pub overlap: Array2<f64>,
    /// Symmetry-packed chemists-notation AO electron-repulsion integrals.
    /// This is the retained production representation used by post-HF methods.
    pub packed_ao_electron_repulsion_integrals: Option<PackedAoEri>,
    /// Optional dense AO ERI export for compatibility and diagnostics only.
    pub ao_electron_repulsion_integrals: Array4<f64>,
    /// Number of SCF density updates performed.
    pub iterations: usize,
    /// Wall-clock time required to construct one-electron AO matrices.
    pub one_electron_integral_seconds: f64,
    /// Wall-clock time used to construct retained AO ERIs.
    pub ao_eri_build_seconds: f64,
    /// Wall-clock time used to construct and project the initial density.
    pub initial_guess_seconds: f64,
    /// Total wall-clock time for SCF work after initial integrals exist.
    pub scf_seconds: f64,
    /// Wall-clock time spent building Fock matrices.
    pub fock_build_seconds: f64,
    /// Wall-clock time spent solving the generalized Fock eigenproblem during SCF.
    pub fock_diagonalization_seconds: f64,
    /// SCF time after subtracting Fock construction.
    pub scf_solver_seconds: f64,
    /// Wall-clock time spent in RHF integral construction and SCF iteration.
    pub wall_time_seconds: f64,
    /// Complete convergence history for inspection or reporting.
    pub history: Vec<RhfIteration>,
}

impl RhfResult {
    /// Reports whether retained packed AO ERIs are available for post-HF use.
    pub fn has_packed_ao_eris(&self) -> bool {
        self.packed_ao_electron_repulsion_integrals.is_some()
    }

    /// Reports whether the optional dense AO ERI compatibility export exists.
    pub fn has_ao_eri_tensor(&self) -> bool {
        !self.ao_electron_repulsion_integrals.is_empty()
    }
}
