//! Converged unrestricted Kohn--Sham wavefunction and diagnostics.

use ndarray::Array2;

use crate::dispersion::MolecularCorrectionResult;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule_integrals::PackedAoEri;

use crate::correlation::dft::rks::RksTimings;

#[derive(Clone, Debug)]
pub struct UksIteration {
    pub iteration: usize,
    pub total_energy: f64,
    pub electronic_energy: f64,
    pub xc_energy: f64,
    pub energy_change: f64,
    pub density_rms: f64,
    /// Combined RMS in Eh, used as a progress indicator.
    pub commutator_rms: f64,
    /// Separate alpha and beta orthonormal commutator RMS in Eh.
    pub spin_residuals: [f64; 2],
    /// True for a pair of integer projectors, false for a damped update.
    pub determinant: bool,
    /// Completed direct minimisations before this update.
    pub rescues: usize,
    pub integrated_alpha_electrons: f64,
    pub integrated_beta_electrons: f64,
}

#[derive(Clone, Debug)]
pub struct UksPreliminaryScf {
    /// Entire preliminary call, including setup and disposal of its grid/provider.
    pub total_seconds: f64,
    pub scf_seconds: f64,
    pub xc_seconds: f64,
    pub jk_seconds: f64,
    pub iterations: usize,
    pub grid_points: usize,
}

#[derive(Clone, Debug)]
pub struct UksResult {
    /// Weighted erf/erfc exchange operator; None denotes a global hybrid or pure DFT.
    pub range_separation: Option<crate::integrals::range_separated::CoulombKernel>,
    /// VV10 contribution included in xc_energy, reported separately in Hartree.
    pub nonlocal_correlation_energy: f64,
    pub(crate) gradient_reference: super::gradient_reference::UksGradientReference,
    /// External operator snapshot used during SCF; its electronic energy is
    /// already in `electronic_energy`, and its nuclear energy in `nuclear_repulsion_energy`.
    pub embedding: Option<crate::embedding::PreparedGaussianEmbedding>,
    pub basis_representation: RhfBasisRepresentation,
    pub converged: bool,
    pub total_energy: f64,
    pub electronic_energy: f64,
    pub nuclear_repulsion_energy: f64,
    pub coulomb_energy: f64,
    /// Global HF exchange fraction, or the SR limit when range_separation is
    /// Some. Separated references require the full kernel metadata as well.
    pub exact_exchange_fraction: f64,
    /// Complete weighted exact-exchange energy (including both SR and LR).
    pub exact_exchange_energy: f64,
    pub xc_energy: f64,
    pub molecular_corrections: MolecularCorrectionResult,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
    pub alpha_orbital_energies: Vec<f64>,
    pub beta_orbital_energies: Vec<f64>,
    pub alpha_molecular_orbitals: Array2<f64>,
    pub beta_molecular_orbitals: Array2<f64>,
    pub alpha_density: Array2<f64>,
    pub beta_density: Array2<f64>,
    pub density: Array2<f64>,
    pub core_hamiltonian: Array2<f64>,
    pub overlap: Array2<f64>,
    pub coulomb_matrix: Array2<f64>,
    pub alpha_xc_matrix: Array2<f64>,
    pub beta_xc_matrix: Array2<f64>,
    pub alpha_kohn_sham_matrix: Array2<f64>,
    pub beta_kohn_sham_matrix: Array2<f64>,
    pub spin_squared: f64,
    pub target_spin_squared: f64,
    /// All final-grid UKS updates, including verification after every rescue.
    pub iterations: usize,
    /// Separate count of direct orbital minimisation steps on the final grid.
    pub minimisation_iterations: usize,
    /// Energy and spin Fock evaluations in minimisation, including trial steps.
    pub minimisation_evaluations: usize,
    /// All final-grid pairs of KS builds, including bootstrap and minimisation.
    pub fock_builds: usize,
    pub grid_points: usize,
    pub integrated_alpha_electrons: f64,
    pub integrated_beta_electrons: f64,
    pub packed_ao_electron_repulsion_integrals: Option<PackedAoEri>,
    pub timings: RksTimings,
    /// Optional coarse-grid orbital guess. Its complete cost is included in
    /// `timings.initial_guess_seconds` and `timings.total_seconds`; other
    /// timing fields and `history` describe only final-grid reconvergence.
    pub preliminary_scf: Option<UksPreliminaryScf>,
    pub history: Vec<UksIteration>,
}
