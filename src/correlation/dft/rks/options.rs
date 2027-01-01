//! User options and validation for restricted Kohn-Sham LDA.

use anyhow::{bail, Result};

use crate::correlation::rijk::RiJkOptions;
use crate::dispersion::MolecularCorrectionOptions;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm, RhfInitialGuess};
use crate::molecule_integrals::EriShellScreening;
use crate::numeric::memory::default_max_memory_mb;
use crate::solver::restricted_scf::{RestrictedScfOptions, ScfAcceleratorKind};

use super::super::functionals::LdaFunctionalChoice;
use super::super::molecular_grid::{GridPruning, MolecularGridOptions};

/// Product quadrature used *inside* the optional corrected-grid RKS solver.
/// The physical functional, orbital basis, convergence tolerances and final
/// quadrature are still specified by the ordinary [`RksOptions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CorrectedGrid {
    /// Aim for about 8192 molecular points before Becke weight filtering,
    /// with a floor on radial resolution for large systems.
    #[default]
    Auto,
    /// Explicit unpruned radial and Lebedev orders on every atom.
    Fixed {
        radial_points: usize,
        angular_points: usize,
    },
}

impl CorrectedGrid {
    /// Resolve the compact rule once per geometry. Start with 14 x 26 per
    /// atom. When 26 directions would leave fewer than ten radial shells,
    /// switch to 14 directions. The 9--14 shell bounds and point target are
    /// cost choices from the molecular grid controls, not accuracy thresholds.
    /// For an explicitly smaller parent, respect its resolution ceiling.
    pub fn compact_rule(
        self,
        parent: &MolecularGridOptions,
        atom_count: usize,
    ) -> Result<MolecularGridOptions> {
        anyhow::ensure!(atom_count > 0, "a corrected XC grid requires at least one atom");
        let (radial_points, angular_points) = match self {
            Self::Auto => {
                let per_atom = 8192.0 / atom_count as f64;
                let angular = if per_atom >= 10.0 * 26.0 { 26 } else { 14 };
                let radial = ((per_atom / angular as f64).round() as usize).clamp(9, 14);
                (radial.min(parent.radial_points), angular.min(parent.angular_points))
            }
            Self::Fixed { radial_points, angular_points } => {
                anyhow::ensure!(
                    radial_points <= parent.radial_points && angular_points <= parent.angular_points,
                    "the corrected compact orders cannot exceed the parent radial and angular orders"
                );
                (radial_points, angular_points)
            }
        };
        let rule = MolecularGridOptions {
            radial_points,
            angular_points,
            pruning: GridPruning::None,
            ..parent.clone()
        };
        rule.validate()?;
        Ok(rule)
    }
}

#[derive(Clone, Debug, Default)]
pub enum DftTwoElectronMode {
    #[default]
    Exact,
    /// Density fitting for *both* Coulomb and exact-exchange fraction from
    /// one shared auxiliary basis. Requires the default orbital-reproducing
    /// density update (no density damping or Broyden mixing).
    Rijk(RiJkOptions),
}

/// Controls a closed-shell local-density restricted Kohn-Sham calculation.
///
/// Thresholds use atomic units. The density threshold is the RMS change of the
/// spin-summed AO density. The grid options are explicit so a calculation can
/// reproduce an unpruned reference quadrature or a later production grid.
#[derive(Clone, Debug)]
pub struct RksOptions {
    /// Total memory planning target for ERIs, grid AO values, and scratch.
    pub max_memory_mb: usize,
    /// Cartesian or normalized real-spherical AO representation.
    pub basis_representation: RhfBasisRepresentation,
    /// Four-centre ERI algorithm used to prepare the Coulomb contraction.
    pub eri_algorithm: RhfEriAlgorithm,
    /// Absolute shell screening threshold used by OS-family ERI builders.
    pub eri_screening_tolerance: f64,
    /// Shell-quartet bound used before OS-family integral evaluation.
    pub eri_shell_screening: EriShellScreening,
    /// Exact packed ERIs or the RI-JK approximation provider.
    pub two_electron_mode: DftTwoElectronMode,
    /// Recompute the screened four-centre integrals for every Kohn-Sham matrix
    /// instead of storing them, with incremental (density-difference) J and K
    /// builds, as the Hartree-Fock option of the same name does. Memory falls
    /// from about n^4 bytes to a few n x n matrices; each iteration costs more.
    /// The converged energy is that of the stored-integral route. Pure and
    /// global-hybrid functionals only. The result then retains no integrals.
    pub use_integral_direct_fock: bool,
    /// Switch to the direct build by itself when the packed integrals exceed
    /// `max_memory_mb`. Off by default, so that callers that need the integrals
    /// after the SCF get an error before it instead of after it.
    pub direct_fock_when_memory_is_short: bool,
    /// Drive a direct run with RI-JK (def2-universal-jkfit) iterations that
    /// carry an exact correction matrix. This leaves two or three direct builds
    /// instead of one per iteration; the solution is still the exact one.
    pub rijk_start_for_direct: bool,
    /// Evaluate HF on the final RKS orbitals with the SCF RI-JK basis.
    /// Used for optional frozen-reference exchange diagnostics. Pure DFT by itself
    /// never requests this extra K contraction.
    pub evaluate_rijk_reference_exchange: bool,
    /// Optional direct Cholesky threshold (Hartree) for BOTH full Hartree and
    /// separated exchange. This initial adapter is limited to range-separated
    /// single-point SCF; it is mutually exclusive with auxiliary RI fitting.
    pub range_cholesky_threshold: Option<f64>,
    /// Atom-centred radial, angular, partition, and weight settings.
    ///
    /// `MolecularGridOptions::from_level` builds this field from one of four
    /// discrete density presets (`GridLevel::Coarse` through `GridLevel::Fine`)
    /// instead of choosing radial and angular point counts directly, e.g.
    /// `RksOptions { grid: MolecularGridOptions::from_level(GridLevel::Fine), ..RksOptions::default() }`.
    /// The default here is `GridLevel::Standard`'s point counts.
    pub grid: MolecularGridOptions,
    /// Optional repeatedly corrected small XC quadrature for closed-shell
    /// ground-state SCF. None runs the existing single-grid solver unchanged.
    /// Only the parent grid above defines the returned energy and derivatives.
    pub corrected_grid: Option<CorrectedGrid>,
    /// Separate quadrature for self-consistent VV10, enabled by its functional
    /// recipe. D3/D4 replacements disable VV10 to avoid double counting.
    pub nonlocal: super::super::vv10_integrator::NonlocalOptions,
    /// Internal physical parameters selected from LibXC by the SCF dispatcher.
    pub nonlocal_correlation: Option<super::super::vv10::Vv10Parameters>,
    /// Differentiate the motion of atom-centered grid points and their
    /// normalized Becke weights. Enabled by default for RKS and UKS, as
    /// in the CLI. This differentiates the discrete energy on a fixed
    /// grid topology. It does not differentiate changes in pruning.
    ///
    /// An explicit `false` requests the historical fixed-grid approximation
    /// where supported. Embedding still includes grid motion. The RI-JK UKS
    /// and excited-state gradient drivers require the full response.
    pub grid_response: bool,
    /// Use a 35/110 orbital-guess SCF for pure meta-GGA UKS RI-JK gradients on grids
    /// at least 99/590, with full response and no density damping. The final
    /// grid is fully reconverged; explicit root following bypasses this guess.
    /// Set false for a direct fine-grid control.
    pub uks_mgga_preliminary_grid: bool,
    /// Local exchange-correlation parameterization integrated on the grid.
    pub functional: LdaFunctionalChoice,
    /// User-facing functional label used in calculation tables.
    ///
    /// Runtime LibXC identifiers remain internal when a literature-style
    /// keyword was supplied by the CLI or input file.
    pub functional_display_name: Option<String>,
    /// Optional D3 dispersion and geometric counterpoise corrections.
    pub molecular_corrections: MolecularCorrectionOptions,
    /// Chemically meaningful density construction used before the first RKS build.
    ///
    /// This reuses the established RHF generators. The default superposes
    /// screened free-atom densities solved in the requested Cartesian or pure
    /// spherical basis. CoreHamiltonian and the other guesses remain available
    /// for explicit comparisons.
    /// A density to start from, bypassing [`Self::initial_guess`] entirely.
    ///
    /// In `basis_representation`, i.e. the representation the SCF actually
    /// solves in -- unlike the constructed guesses, which are built in the
    /// Cartesian basis and projected. Molecular dynamics supplies the previous
    /// step's converged density here; see [`crate::moldyn::scf_guess`].
    pub initial_density: Option<ndarray::Array2<f64>>,

    /// Spin-resolved densities to start an unrestricted SCF from.
    ///
    /// Supplied together, and in `basis_representation`. These beat
    /// [`Self::initial_density`] and every constructed guess, because they
    /// carry the one thing a total density cannot: which orbital the unpaired
    /// electron is in. A total density handed to an open-shell SCF has to be
    /// split between the spins by electron ratio, which spreads the spin
    /// density over every occupied orbital and throws away exactly the
    /// information a radical guess exists to supply.
    pub initial_alpha_density: Option<ndarray::Array2<f64>>,
    /// Partner of [`Self::initial_alpha_density`]; both or neither.
    pub initial_beta_density: Option<ndarray::Array2<f64>>,

    /// Build the starting orbitals from the same system minus one electron.
    ///
    /// The difficult part of a radical or stretched-bond SCF is the singly
    /// occupied orbital. Removing one electron from a doublet gives a
    /// closed-shell singlet cation, which has no open shell to be ambiguous
    /// about and converges without complaint; its LUMO is then the radical's
    /// singly occupied orbital. See
    /// [`crate::solver::minus_one_electron_guess`].
    pub minus_one_electron_guess: bool,
    /// Basis the minus-one-electron guess runs in. A guess does not need the
    /// target's accuracy, so this defaults to something small.
    pub minus_one_electron_guess_basis: String,

        pub initial_guess: RhfInitialGuess,
    /// Minimal Gaussian basis used by projected-atomic and Huckel guesses.
    pub initial_guess_minimal_basis: String,
    /// Maximum number of density updates.
    pub max_iterations: usize,

    /// Rescue a non-convergent SCF by direct energy minimisation.
    ///
    /// DIIS accelerates a fixed-point search and has no notion of the energy
    /// going down, so it can oscillate or stall. When it gives up, this
    /// minimises the energy directly over orbital rotations starting from the
    /// orbitals it reached: every accepted step lowers the energy, so it cannot
    /// oscillate. It costs several Fock builds per iteration, which is why it
    /// runs only after DIIS has failed rather than instead of it.
    ///
    /// On by default -- a failed SCF is useless, so there is nothing to lose by
    /// trying. Set false to have a non-convergent SCF raise its error as before,
    /// which is what you want when the failure itself is the thing under
    /// investigation.
    pub scf_direct_minimisation_fallback: bool,

    /// Settings for detecting a DIIS SCF that has failed.
    ///
    /// Every field is reachable from the input file as `scf_stall_<field>`, so
    /// a difficult system can be tuned without rebuilding. The rescue itself is
    /// governed separately by [`Self::scf_direct_minimisation_fallback`]:
    /// this only decides *when* it engages. See
    /// [`crate::solver::scf_stall_detector`].
    pub scf_stall: crate::solver::scf_stall_detector::StallDetectorOptions,

    /// Required absolute total-energy change in Hartree.
    pub energy_tolerance: f64,
    /// Required RMS change of the spin-summed AO density in RKS.
    /// UKS takes the RMS over both spin matrices without summing them.
    pub density_tolerance: f64,
    /// Enables Pulay Fock-matrix DIIS.
    pub use_diis: bool,
    /// Method-independent accelerator applied by the restricted SCF solver.
    pub scf_accelerator: ScfAcceleratorKind,
    /// First iteration allowed to use an extrapolated Fock matrix.
    pub diis_start_iteration: usize,
    /// Maximum number of Fock/error pairs retained by DIIS.
    pub diis_subspace: usize,
    /// Fraction of the latest raw Fock retained after DIIS extrapolation.
    pub diis_damping: f64,
    /// Fraction of the old density retained after diagonalization.
    pub density_damping: f64,

    /// Virtual-orbital level shift in Hartree applied before diagonalization.
    /// Zero disables shifting; see [`crate::hamiltonian::hartree_fock::RhfOptions`].
    pub level_shift: f64,

    /// Orbital-gradient RMS below which the level shift is removed.
    pub level_shift_removal_threshold: f64,

    /// Required RMS orbital gradient in the orthonormal basis (Eh).
    /// Both spin commutators must independently meet this threshold in UKS.
    pub orbital_gradient_tolerance: f64,
    /// Tracks the occupied alpha/beta orbital subspaces between UKS cycles.
    ///
    /// Disabled by default so UKS follows the Aufbau ground state. Enable it
    /// only when deliberately continuing a specified open-shell excited root.
    /// Direct energy minimisation is disabled for this request because it
    /// does not constrain the orbital overlap and can change the state.
    pub use_open_shell_root_following: bool,
    /// Linear step used by modified Broyden density mixing.
    pub broyden_beta: f64,
    /// Consecutive stagnant residuals before adaptive DIIS is restarted.
    pub diis_watchdog_cycles: usize,
    /// Smallest permitted overlap eigenvalue in Löwdin orthogonalization.
    /// A smaller eigenvalue rejects the basis; it is never clamped.
    pub overlap_eigenvalue_floor: f64,
    /// Zero suppresses calculation tables; one prints each SCF iteration.
    pub verbosity: u8,
}

impl Default for RksOptions {
    fn default() -> Self {
        Self {
            max_memory_mb: default_max_memory_mb(),
            basis_representation: RhfBasisRepresentation::Spherical,
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            eri_screening_tolerance: 1.0e-12,
            eri_shell_screening: EriShellScreening::default(),
            two_electron_mode: DftTwoElectronMode::Exact,
            use_integral_direct_fock: false,
            direct_fock_when_memory_is_short: false,
            rijk_start_for_direct: true,
            evaluate_rijk_reference_exchange: false,
            range_cholesky_threshold: None,
            grid: MolecularGridOptions::default(),
            corrected_grid: None,
            nonlocal: Default::default(),
            nonlocal_correlation: None,
            grid_response: true,
            uks_mgga_preliminary_grid: true,
            functional: LdaFunctionalChoice::default(),
            functional_display_name: None,
            molecular_corrections: MolecularCorrectionOptions::default(),
            initial_density: None,
            initial_alpha_density: None,
            initial_beta_density: None,
            minus_one_electron_guess: false,
            minus_one_electron_guess_basis: crate::solver::minus_one_electron_guess::
                DEFAULT_GUESS_BASIS
                .to_string(),
            initial_guess: RhfInitialGuess::default(),
            initial_guess_minimal_basis: "sto-3g".to_string(),
            max_iterations: 100,
            scf_direct_minimisation_fallback: true,
            scf_stall: Default::default(),
            energy_tolerance: 1.0e-10,
            density_tolerance: 1.0e-8,
            use_diis: true,
            scf_accelerator: ScfAcceleratorKind::default(),
            diis_start_iteration: 2,
            diis_subspace: 10,
            diis_damping: 0.0,
            density_damping: 0.0,
            level_shift: 0.0,
            level_shift_removal_threshold: 1.0e-4,
            orbital_gradient_tolerance: 1.0e-9,
            use_open_shell_root_following: false,
            broyden_beta: 0.4,
            diis_watchdog_cycles: 3,
            overlap_eigenvalue_floor: 1.0e-10,
            verbosity: 1,
        }
    }
}

impl RksOptions {
    /// Replaces the convergence thresholds with those of a named tier.
    ///
    /// Apply this before any individual threshold override so that a specific
    /// threshold setting still wins over the tier.
    pub fn apply_convergence_tier(
        &mut self,
        tier: crate::solver::scf_convergence_tier::ScfConvergenceTier,
    ) {
        let thresholds = tier.thresholds();
        self.energy_tolerance = thresholds.energy_tolerance;
        self.density_tolerance = thresholds.density_tolerance;
        self.orbital_gradient_tolerance = thresholds.orbital_gradient_tolerance;
        self.max_iterations = thresholds.max_iterations;
    }

    /// Convenience form of [`Self::apply_convergence_tier`] for builders.
    pub fn with_convergence_tier(
        mut self,
        tier: crate::solver::scf_convergence_tier::ScfConvergenceTier,
    ) -> Self {
        self.apply_convergence_tier(tier);
        self
    }

    /// Returns the public functional label when one was supplied, otherwise
    /// the implementation-level name used by direct library callers.
    pub(crate) fn display_functional_name<'a>(&'a self, fallback: &'a str) -> &'a str {
        self.functional_display_name.as_deref().unwrap_or(fallback)
    }

    /// Converts DFT options into the method-independent SCF solver contract.
    pub(crate) fn restricted_scf_options(&self) -> RestrictedScfOptions {
        RestrictedScfOptions {
            scf_stall: self.scf_stall.clone(),
            method_name: "RKS",
            max_iterations: self.max_iterations,
            energy_tolerance: self.energy_tolerance,
            density_tolerance: self.density_tolerance,
            use_acceleration: self.use_diis,
            accelerator: self.scf_accelerator,
            diis_start_iteration: self.diis_start_iteration,
            diis_subspace: self.diis_subspace,
            diis_damping: self.diis_damping,
            density_damping: self.density_damping,
            broyden_beta: self.broyden_beta,
            diis_watchdog_cycles: self.diis_watchdog_cycles,
            level_shift: self.level_shift,
            level_shift_removal_threshold: self.level_shift_removal_threshold,
            orbital_gradient_tolerance: self.orbital_gradient_tolerance,
        }
    }

    /// Rejects settings that would make memory, convergence, or DIIS ambiguous.
    pub fn validate(&self) -> Result<()> {
        if let Some(compact) = self.corrected_grid {
            // Validate explicit orders before any integral allocations.
            compact.compact_rule(&self.grid, 1)?;
        }
        if let Some(t)=self.range_cholesky_threshold {
            anyhow::ensure!(t.is_finite() && t>0.0,"range Cholesky threshold must be finite and positive");
            anyhow::ensure!(matches!(self.two_electron_mode,DftTwoElectronMode::Exact),"choose RI or Cholesky, not both");
        }
        if self.use_integral_direct_fock
            && (!matches!(self.two_electron_mode, DftTwoElectronMode::Exact)
                || self.range_cholesky_threshold.is_some()
                || self.eri_algorithm == RhfEriAlgorithm::McMurchieDavidson)
        {
            bail!("the integral-direct DFT Fock build requires exact Obara-Saika integrals, not RI-JK or Cholesky");
        }
        if self.max_memory_mb == 0 {
            bail!("RKS max_memory_mb must be greater than zero");
        }
        if !self.eri_screening_tolerance.is_finite() || self.eri_screening_tolerance < 0.0 {
            bail!("RKS eri_screening_tolerance must be finite and nonnegative");
        }
        self.restricted_scf_options().validate()?;
        if self.initial_guess_minimal_basis.trim().is_empty() {
            bail!("RKS initial_guess_minimal_basis must not be empty");
        }
        if !self.overlap_eigenvalue_floor.is_finite() || self.overlap_eigenvalue_floor <= 0.0 {
            bail!("RKS overlap_eigenvalue_floor must be finite and positive");
        }
        self.grid.validate()?;
        if matches!(self.two_electron_mode, DftTwoElectronMode::Rijk(_))
            && (self.density_damping != 0.0
                || (self.use_diis && self.scf_accelerator == ScfAcceleratorKind::Broyden))
        {
            bail!(
                "RI-JK RKS requires the ordinary Roothaan density update (zero density_damping \
                 and a non-Broyden accelerator): its exchange build needs occupied orbitals \
                 that actually reproduce the trial density, which damped or Broyden-mixed \
                 densities do not provide"
            );
        }
        if self.basis_representation == RhfBasisRepresentation::Spherical
            && self.eri_algorithm == RhfEriAlgorithm::McMurchieDavidson
        {
            bail!("spherical RKS currently requires Obara-Saika or hybrid Obara-Saika ERIs");
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "libxc"))]
#[path = "grid_response_default_tests.rs"]
mod grid_response_default_tests;
