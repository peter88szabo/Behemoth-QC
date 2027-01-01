//! Converged RKS wavefunction, diagnostics, and detailed timings.

use crate::correlation::rijk::RiJkOptions;
use ndarray::Array2;

use crate::dispersion::MolecularCorrectionResult;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule_integrals::PackedAoEri;

/// Diagnostics recorded after one restricted Kohn-Sham density update.
#[derive(Clone, Debug)]
pub struct RksIteration {
    /// One-based SCF iteration number printed in the convergence table.
    pub iteration: usize,
    /// Electronic plus nuclear-repulsion energy in Hartree.
    pub total_energy: f64,
    /// Density-dependent electronic energy in Hartree.
    pub electronic_energy: f64,
    /// Integrated exchange-correlation contribution in Hartree.
    pub xc_energy: f64,
    /// Absolute change of total energy from the preceding iteration.
    ///
    /// The first iteration stores positive infinity internally because no
    /// preceding energy exists; formatted output deliberately displays a dash.
    pub energy_change: f64,
    /// RMS change of the spin-summed AO density matrix.
    pub density_rms: f64,
    /// RMS value of the F P S minus S P F commutator error.
    pub commutator_rms: f64,
    /// Electron count obtained by integrating the current grid density.
    pub integrated_electron_count: f64,
}

/// Work done by the optional corrected-grid SCF. Counts refer to actual
/// retained molecular nodes and completed diagonalizations. Only parent
/// evaluations appear in the public energy history.
#[derive(Clone, Copy, Debug, Default)]
pub struct CorrectedGridStats {
    pub pilot_points: usize,
    pub compact_points: usize,
    pub pilot_iterations: usize,
    pub compact_iterations: usize,
    /// Parent checks after compact solves, excluding the initial calibration.
    pub parent_checks: usize,
    /// A conventional parent SCF was needed after the corrected iteration.
    pub parent_fallback: bool,
}

/// Wall-clock decomposition for a complete RKS calculation.
#[derive(Clone, Copy, Debug, Default)]
pub struct RksTimings {
    /// None for the ordinary single-grid calculation.
    pub corrected_grid: Option<CorrectedGridStats>,
    /// Overlap, kinetic, and electron-nuclear attraction construction time.
    pub one_electron_integral_seconds: f64,
    /// Retained packed four-centre AO ERI construction time.
    pub ao_eri_build_seconds: f64,
    /// Atom-centred grid generation and Becke partitioning time.
    pub molecular_grid_seconds: f64,
    /// Shell preparation and optional complete AO-grid cache construction time.
    pub ao_grid_preparation_seconds: f64,
    /// Core-Hamiltonian diagonalization and initial-density construction time.
    pub initial_guess_seconds: f64,
    /// Accumulated pure Coulomb J-matrix construction time over all SCF builds.
    pub coulomb_build_seconds: f64,
    /// Accumulated hybrid J+K Fock construction time (not exchange alone).
    pub exact_exchange_build_seconds: f64,
    /// Accumulated AO value evaluation time not already paid by a complete cache.
    pub ao_evaluation_seconds: f64,
    /// Accumulated grid-density formation and electron-count integration time.
    pub density_integration_seconds: f64,
    /// Accumulated local functional-kernel evaluation time.
    pub functional_seconds: f64,
    /// Accumulated numerical Vxc matrix quadrature time.
    pub xc_matrix_seconds: f64,
    /// Combined density, functional and XC-matrix wall time when fused.
    pub fused_xc_seconds: f64,
    /// Accumulated tau-dependent derivative-AO matrix quadrature time.
    pub tau_matrix_seconds: f64,
    /// Accumulated generalized Kohn-Sham matrix diagonalization time.
    pub fock_diagonalization_seconds: f64,
    /// Raw SCF residual evaluation, separate from Fock construction.
    pub scf_residual_seconds: f64,
    /// DIIS and optional level-shift/controller work.
    pub scf_acceleration_seconds: f64,
    /// Occupied density construction and optional mixing.
    pub scf_density_seconds: f64,
    /// Time spent in density-dependent builds, DIIS, and diagonalizations.
    pub scf_seconds: f64,
    /// Wall time for the complete call, including integral and grid setup.
    pub total_seconds: f64,
    /// D3/gCP evaluation, including the analytical correction gradient cached
    /// for a possible gradient job.
    pub molecular_correction_seconds: f64,
}

/// HF functional of an RI-JK reference and the fit that defines it.
#[derive(Clone, Debug)]
pub(crate) struct FittedExchangeReference {
    /// Energy in Hartree, including nuclear repulsion.
    pub(crate) energy: f64,
    /// Rebuilds the same J and K for other orbitals.
    pub(crate) options: RiJkOptions,
}

/// Converged restricted closed-shell local-density Kohn-Sham result.
#[derive(Clone, Debug)]
pub struct RksResult {
    /// Optional HF functional in Eh on the converged spin-summed RKS
    /// density, including nuclear repulsion. Both J and K use the same
    /// RI-JK basis. This quantity is separate from the SCF total.
    pub(crate) fitted_exchange_reference: Option<FittedExchangeReference>,
    /// Weighted erf/erfc exchange operator; None denotes a global hybrid or pure DFT.
    pub range_separation: Option<crate::integrals::range_separated::CoulombKernel>,
    /// VV10 contribution included in xc_energy, reported separately in Hartree.
    pub nonlocal_correlation_energy: f64,
    /// Hamiltonian, functional and quadrature used to check derivative reuse.
    pub(crate) gradient_reference: super::gradient_reference::GradientReference,
    /// External operator snapshot used during SCF; its electronic energy is
    /// already in `electronic_energy`, and its nuclear energy in `nuclear_repulsion_energy`.
    pub embedding: Option<crate::embedding::PreparedGaussianEmbedding>,
    /// AO representation used for every returned matrix and orbital coefficient.
    pub basis_representation: RhfBasisRepresentation,
    /// For an Aufbau SCF, the energy step, density step and commutator
    /// must all pass their tolerances, and the final determinant must agree
    /// with the occupied subspace of the rebuilt unshifted matrix.
    pub converged: bool,
    /// Final electronic plus nuclear-repulsion energy in Hartree.
    pub total_energy: f64,
    /// Final electronic energy in Hartree.
    pub electronic_energy: f64,
    /// Classical nuclear-repulsion energy in Hartree.
    pub nuclear_repulsion_energy: f64,
    /// Classical electron-electron Coulomb contribution in Hartree.
    pub coulomb_energy: f64,
    /// Global HF exchange fraction, or the SR limit when range_separation is
    /// Some. Separated references require the full kernel metadata as well.
    pub exact_exchange_fraction: f64,
    /// Complete weighted exact-exchange energy (including both SR and LR).
    pub exact_exchange_energy: f64,
    /// Numerically integrated semilocal exchange-correlation energy in Hartree.
    pub xc_energy: f64,
    /// Geometry-only post-SCF correction energies and cached gradients.
    pub molecular_corrections: MolecularCorrectionResult,
    /// Number of doubly occupied spatial Kohn-Sham orbitals.
    pub occupied_orbitals: usize,
    /// Final Kohn-Sham orbital eigenvalues in ascending order, in Hartree.
    pub orbital_energies: Vec<f64>,
    /// AO-to-MO coefficient matrix whose columns are Kohn-Sham orbitals.
    pub molecular_orbitals: Array2<f64>,
    /// Final spin-summed AO density matrix.
    pub density: Array2<f64>,
    /// Kinetic plus electron-nuclear attraction matrix.
    pub core_hamiltonian: Array2<f64>,
    /// AO overlap matrix.
    pub overlap: Array2<f64>,
    /// Final pure Coulomb J matrix.
    pub coulomb_matrix: Array2<f64>,
    /// Final local exchange-correlation potential matrix.
    pub xc_matrix: Array2<f64>,
    /// Final H plus J, optional exact exchange, and Vxc Kohn-Sham matrix.
    pub kohn_sham_matrix: Array2<f64>,
    /// Packed AO ERIs retained so later response and gradient code can reuse them.
    /// `None` after an RI-JK, factorized or integral-direct SCF.
    pub packed_ao_electron_repulsion_integrals: Option<PackedAoEri>,
    /// Number of completed density updates.
    pub iterations: usize,
    /// Number of retained molecular quadrature points.
    pub grid_points: usize,
    /// Electron count obtained by integrating the final grid density.
    pub integrated_electron_count: f64,
    /// Per-iteration convergence diagnostics.
    pub history: Vec<RksIteration>,
    /// Wall-clock decomposition of the calculation.
    pub timings: RksTimings,
}
