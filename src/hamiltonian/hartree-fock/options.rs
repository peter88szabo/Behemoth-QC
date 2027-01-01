use anyhow::{bail, Result};

use crate::correlation::rijk::RiJkOptions;
use crate::molecule_integrals::EriShellScreening;
use crate::numeric::memory::default_max_memory_mb;
use crate::solver::restricted_scf::RestrictedScfOptions;
pub use crate::solver::restricted_scf::ScfAcceleratorKind as RhfScfAccelerator;
use crate::solver::scf_convergence_tier::ScfConvergenceTier;

/// Selects the angular representation of shells used by the wavefunction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RhfBasisRepresentation {
    /// Retains every Cartesian component, including six d functions.
    #[default]
    Cartesian,

    /// Uses normalized real spherical functions, including five d functions.
    Spherical,
}

impl RhfBasisRepresentation {
    /// Human-readable name used by calculation and benchmark diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cartesian => "Cartesian Gaussian",
            Self::Spherical => "real spherical Gaussian",
        }
    }
}
/// Selects the four-center electron-repulsion integral implementation.
///
/// Both implementations return the same chemists-notation Cartesian AO
/// tensor. The choice changes only the algorithm used to construct it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RhfEriAlgorithm {
    /// McMurchie-Davidson with prepared primitive-pair expansions.
    #[default]
    McMurchieDavidson,

    /// Obara-Saika in the optimized HGP ordering supplied with the project.
    ObaraSaika,

    /// Hybrid low-L explicit kernels with the generic Obara-Saika fallback.
    HybridObaraSaika,
}

/// Selects exact four-centre two-electron integrals or RI-JK.
///
/// This option is independent of the recurrence selected by
/// `RhfEriAlgorithm`: that recurrence remains the exact-reference path.
#[derive(Debug, Clone, Default)]
pub enum HartreeFockTwoElectronMode {
    /// Exact Coulomb and exchange from packed or integral-direct four-centre
    /// electron-repulsion integrals.
    #[default]
    Exact,
    /// Density fitting for *both* Coulomb and exchange from one shared
    /// auxiliary basis (the "V approximation" applied to both integrals).
    /// No four-centre AO tensor is retained. Requires the default
    /// orbital-reproducing density update (no density damping or Broyden
    /// mixing) since the exchange build needs occupied orbitals, not just a
    /// density matrix.
    Rijk(RiJkOptions),
}

impl RhfEriAlgorithm {
    /// Human-readable name used in calculation diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::McMurchieDavidson => "McMurchie-Davidson",
            Self::ObaraSaika => "Obara-Saika HGP",
            Self::HybridObaraSaika => "Hybrid explicit low-L / Obara-Saika",
        }
    }
}

/// Selects the density used to start the restricted SCF iteration.
///
/// The variants deliberately describe the mathematical construction rather
/// than borrowing program-specific keyword names. This makes the numerical
/// construction explicit and independent of any external input convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RhfInitialGuess {
    /// Occupies the lowest eigenvectors of the molecular core Hamiltonian.
    CoreHamiltonian,

    /// Keeps only the diagonal of bare-nucleus atomic density blocks.
    DiagonalAtomicDensity,

    /// Superposes converged spherically averaged free-atom SCF densities.
    ///
    /// Each element is solved once with its own Coulomb and exchange
    /// interaction, so the superposed density is screened. This is the
    /// default SAD guess. Free atoms use the requested Cartesian or pure
    /// spherical basis, avoiding projection loss from extra Cartesian trace
    /// components in d and higher shells.
    #[default]
    SuperpositionAtomicDensity,

    /// Projects a neutral-atom minimal-basis density into the target basis.
    MinimalBasisProjection,

    /// Diagonalizes an extended-Huckel Hamiltonian in minimal atomic orbitals.
    Huckel,

    /// Projects converged GFN1-xTB valence orbitals and adds atomic core orbitals.
    Gfn1Xtb,
}

impl RhfInitialGuess {
    /// Human-readable name used in calculation diagnostics and benchmarks.
    pub const fn name(self) -> &'static str {
        match self {
            Self::CoreHamiltonian => "core Hamiltonian",
            Self::DiagonalAtomicDensity => "diagonal atomic density",
            Self::SuperpositionAtomicDensity => "superposition of atomic densities",
            Self::MinimalBasisProjection => "minimal-basis atomic projection",
            Self::Huckel => "extended Huckel",
            Self::Gfn1Xtb => "projected GFN1-xTB",
        }
    }
}

/// Controls a restricted closed-shell Hartree-Fock calculation.
///
/// All thresholds use atomic units. The density threshold is the root mean
/// square change of the spin-summed AO density matrix. The energy threshold
/// applies to the total energy, although the nuclear repulsion is constant at
/// a fixed geometry and therefore cancels from the difference.
#[derive(Debug, Clone)]
pub struct RhfOptions {
    /// Maximum memory available to Hartree-Fock integral and scratch storage in MiB.
    /// A density to start the SCF from, bypassing [`Self::initial_guess`].
    ///
    /// Molecular dynamics is the reason this exists. Consecutive steps differ
    /// by a fraction of a bohr, so the converged density of the previous step
    /// is a far better starting point than any guess built from atoms, and
    /// feeding it back typically halves the iteration count. The caller owns
    /// the extrapolation; see [`crate::moldyn::scf_guess`].
    ///
    /// Must be in `basis_representation` and have the dimension of the current
    /// basis, which the SCF checks: a density from a different geometry is
    /// fine, one from a different basis is not.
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

        pub max_memory_mb: usize,

    /// Cartesian or pure real spherical molecular AO representation.
    pub basis_representation: RhfBasisRepresentation,

    /// Algorithm used to construct the four-center AO ERI tensor.
    pub eri_algorithm: RhfEriAlgorithm,

    /// Exact four-centre or approximate RI-JK two-electron construction.
    pub two_electron_mode: HartreeFockTwoElectronMode,

    /// Builds each Obara-Saika Fock directly from screened shell quartets.
    /// RHF, ROHF, and UHF use this mode explicitly or select it automatically
    /// when packed ERIs exceed max_memory_mb. Spherical open-shell drivers
    /// transform densities and Focks around the Cartesian direct kernel.
    pub use_integral_direct_fock: bool,
    /// Before an exact integral-direct SCF, converge the same problem with
    /// RI-JK (def2-universal-jkfit) and start the direct iterations from that
    /// density. The final energy is the exact four-centre one; only the number
    /// of expensive direct iterations changes.
    pub rijk_start_for_direct: bool,
    /// Exports a complete dense AO ERI tensor in the final result.
    /// Packed ERIs remain the normal retained representation for RHF and MP2.
    /// Enable this only for compatibility or diagnostics that require Array4.
    pub retain_ao_eri_tensor: bool,

    /// Absolute Obara-Saika shell and density-weighted screening tolerance.
    /// Zero disables numerical screening while retaining symmetry reduction.
    pub eri_screening_tolerance: f64,

    /// Shell-quartet estimator used by the Obara-Saika and hybrid ERI paths.
    pub eri_shell_screening: EriShellScreening,

    /// Largest number of SCF iterations allowed before the calculation fails.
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
    /// which is what you want when the failure itself is under investigation.
    pub scf_direct_minimisation_fallback: bool,

    /// Settings for detecting a DIIS SCF that has failed.
    ///
    /// Every field is reachable from the input file as `scf_stall_<field>`, so
    /// a difficult system can be tuned without rebuilding. The rescue itself is
    /// governed separately by [`Self::scf_direct_minimisation_fallback`]:
    /// this only decides *when* it engages. See
    /// [`crate::solver::scf_stall_detector`].
    pub scf_stall: crate::solver::scf_stall_detector::StallDetectorOptions,


    /// Required absolute change in the total energy in Hartree.
    pub energy_tolerance: f64,

    /// Required root mean square change in the AO density matrix.
    pub density_tolerance: f64,

    /// Construction used for the first SCF density matrix.
    pub initial_guess: RhfInitialGuess,

    /// Minimal Gaussian basis used by the projected atomic and Huckel guesses.
    pub initial_guess_minimal_basis: String,

    /// Enables the selected iterative accelerator.
    ///
    /// This field is retained for compatibility with existing callers that
    /// disabled DIIS explicitly. When false it overrides scf_accelerator.
    pub use_diis: bool,

    /// Iterative accelerator used when use_diis is true.
    pub scf_accelerator: RhfScfAccelerator,

    /// Experimental restricted trial-Fock Kalman/DIIS controller. Off by default.
    pub kalman_diis: Option<crate::solver::kalman_diis::KalmanDiisOptions>,

    /// First SCF iteration on which an available DIIS extrapolation is used.
    pub diis_start_iteration: usize,

    /// Maximum number of Fock matrices retained in the DIIS history.
    pub diis_subspace: usize,

    /// Fraction of the latest Fock matrix retained after DIIS extrapolation.
    /// Zero requests the undamped Pulay extrapolation.
    pub diis_damping: f64,

    /// Fraction of the previous density retained in a density update.
    /// Zero gives the ordinary Roothaan update.
    pub density_damping: f64,

    /// Virtual-orbital level shift in Hartree applied before diagonalization.
    ///
    /// A positive value raises the virtual block of the effective matrix,
    /// which enlarges the occupied-virtual gap and suppresses the oscillation
    /// that near-degenerate open-shell references otherwise show. Zero
    /// disables shifting. The shift changes only the iteration path; it does
    /// not change the converged solution, because it vanishes once the
    /// occupied space stops moving.
    pub level_shift: f64,

    /// Commutator RMS below which the level shift is switched off.
    ///
    /// Retaining a shift all the way to convergence slows the final cycles, so
    /// it is removed once the orbital gradient is small enough for the plain
    /// Roothaan step to be stable.
    pub level_shift_removal_threshold: f64,

    /// Required root mean square orbital gradient in the orthonormal basis.
    ///
    /// This is the residual other programs converge on, and unlike a density
    /// RMS taken over all matrix elements it is a basis-independent
    /// stationarity measure. Either this or `density_tolerance` satisfies the
    /// stationarity half of the convergence test.
    ///
    /// The default is calibrated to be equivalent to `density_tolerance`, not
    /// looser than it: on the internal benchmark molecules a density RMS of
    /// 1e-8 is reached at the same cycle as an orbital gradient of 1e-9.
    /// Loosening it speeds up energy-only work but costs analytic-gradient
    /// precision, so raise it only when no gradient is requested.
    pub orbital_gradient_tolerance: f64,
    /// Follows occupied orbitals by AO-metric overlap after diagonalization.
    /// This prevents near-degenerate frontier orbitals from changing the
    /// intended open-shell determinant during UHF and ROHF iterations.
    pub use_open_shell_root_following: bool,

    /// Uses convex energy interpolation for large open-shell residuals and
    /// switches through ADIIS to CDIIS as convergence improves.
    pub use_adaptive_energy_diis: bool,

    /// Commutator RMS below which EDIIS begins blending into ADIIS and CDIIS.
    pub ediis_switch_threshold: f64,

    /// Commutator RMS below which the open-shell accelerator uses pure CDIIS.
    pub cdiis_switch_threshold: f64,

    /// Performs a finite occupied-virtual UHF stability search after convergence.
    pub uhf_stability_analysis: bool,
    /// For an M_S = 0 UHF started from a fresh guess: build one Fock matrix
    /// from the guess density, then mix HOMO and LUMO by +45 degrees in the
    /// alpha and -45 degrees in the beta orbitals (Gaussian's guess=mix).
    /// This breaks spin symmetry, so a triplet-unstable singlet can reach its
    /// broken-symmetry UHF solution instead of staying on RHF.
    pub uhf_guess_mix: bool,

    /// Number of highest occupied orbitals examined by the UHF stability search.
    pub uhf_stability_occupied_window: usize,

    /// Number of lowest virtual orbitals examined by the UHF stability search.
    pub uhf_stability_virtual_window: usize,

    /// Trial occupied-virtual rotation angle in radians for stability curvature.
    pub uhf_stability_rotation: f64,

    /// Energy lowering required to accept a stability-search displacement.
    pub uhf_stability_tolerance: f64,

    /// Maximum number of automatic UHF stability restarts.
    pub uhf_stability_max_restarts: usize,

    /// Linear step used by the modified Broyden density mixer.
    pub broyden_beta: f64,

    /// Number of consecutive non-improving residuals that restarts adaptive DIIS.
    pub diis_watchdog_cycles: usize,

    /// Smallest permitted overlap eigenvalue in Löwdin orthogonalization.
    /// A smaller eigenvalue rejects the basis; it is never clamped.
    pub overlap_eigenvalue_floor: f64,

    /// Controls SCF table output. Zero is silent and one prints each cycle.
    pub verbosity: u8,
}

impl Default for RhfOptions {
    fn default() -> Self {
        Self {
            initial_density: None,
            initial_alpha_density: None,
            initial_beta_density: None,
            minus_one_electron_guess: false,
            minus_one_electron_guess_basis: crate::solver::minus_one_electron_guess::
                DEFAULT_GUESS_BASIS
                .to_string(),
            max_memory_mb: default_max_memory_mb(),
            basis_representation: RhfBasisRepresentation::default(),
            eri_algorithm: RhfEriAlgorithm::default(),
            two_electron_mode: HartreeFockTwoElectronMode::default(),
            use_integral_direct_fock: false,
            rijk_start_for_direct: true,
            retain_ao_eri_tensor: false,
            eri_screening_tolerance: 1.0e-12,
            eri_shell_screening: EriShellScreening::default(),
            max_iterations: 100,
            scf_direct_minimisation_fallback: true,
            scf_stall: Default::default(),
            energy_tolerance: 1.0e-10,
            density_tolerance: 1.0e-8,
            initial_guess: RhfInitialGuess::default(),
            initial_guess_minimal_basis: "sto-3g".to_string(),
            use_diis: true,
            scf_accelerator: RhfScfAccelerator::default(),
            kalman_diis: None,
            diis_start_iteration: 2,
            diis_subspace: 10,
            diis_damping: 0.0,
            density_damping: 0.0,
            level_shift: 0.0,
            level_shift_removal_threshold: 1.0e-4,
            orbital_gradient_tolerance: 1.0e-9,
            use_open_shell_root_following: true,
            use_adaptive_energy_diis: true,
            ediis_switch_threshold: 5.0e-2,
            cdiis_switch_threshold: 2.0e-3,
            uhf_stability_analysis: false,
            uhf_stability_occupied_window: 3,
            uhf_stability_virtual_window: 3,
            uhf_guess_mix: false,
            uhf_stability_rotation: 0.05,
            uhf_stability_tolerance: 1.0e-7,
            uhf_stability_max_restarts: 1,
            broyden_beta: 0.4,
            diis_watchdog_cycles: 3,
            overlap_eigenvalue_floor: 1.0e-10,
            verbosity: 1,
        }
    }
}

impl RhfOptions {
    /// Replaces the convergence thresholds with those of a named tier.
    ///
    /// Apply this before any individual threshold override so that a specific
    /// `--scf-ethresh`-style setting still wins over the tier.
    pub fn apply_convergence_tier(&mut self, tier: ScfConvergenceTier) {
        let thresholds = tier.thresholds();
        self.energy_tolerance = thresholds.energy_tolerance;
        self.density_tolerance = thresholds.density_tolerance;
        self.orbital_gradient_tolerance = thresholds.orbital_gradient_tolerance;
        self.max_iterations = thresholds.max_iterations;
    }

    /// Convenience form of [`Self::apply_convergence_tier`] for builders.
    pub fn with_convergence_tier(mut self, tier: ScfConvergenceTier) -> Self {
        self.apply_convergence_tier(tier);
        self
    }

    /// Converts method options into the method-independent SCF solver contract.
    pub(crate) fn restricted_scf_options(&self) -> RestrictedScfOptions {
        RestrictedScfOptions {
            scf_stall: self.scf_stall.clone(),
            method_name: "RHF",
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

    /// Reject settings that would make convergence tests or mixing ambiguous.
    pub(crate) fn validate(&self) -> Result<()> {
        if let Some(kalman) = &self.kalman_diis {
            kalman.validate()?;
            if !self.use_diis || !matches!(self.scf_accelerator,
                RhfScfAccelerator::Diis | RhfScfAccelerator::AdaptiveDiis)
                || self.density_damping != 0.0 || self.level_shift != 0.0 {
                bail!("Kalman RHF requires DIIS, zero density damping and zero level shift");
            }
        }
        if self.max_memory_mb == 0 {
            bail!("Hartree-Fock max_memory_mb must be greater than zero");
        }
        if !self.eri_screening_tolerance.is_finite() || self.eri_screening_tolerance < 0.0 {
            bail!("RHF eri_screening_tolerance must be finite and nonnegative");
        }
        if matches!(self.two_electron_mode, HartreeFockTwoElectronMode::Rijk(_)) {
            if self.retain_ao_eri_tensor {
                bail!("RI-JK Hartree-Fock cannot retain an exact four-centre AO ERI tensor");
            }
            if self.density_damping != 0.0
                || (self.use_diis && self.scf_accelerator == RhfScfAccelerator::Broyden)
            {
                bail!(
                    "RI-JK Hartree-Fock requires the ordinary Roothaan density update (zero \
                     density_damping and a non-Broyden accelerator): its exchange build needs \
                     occupied orbitals that actually reproduce the trial density, which damped \
                     or Broyden-mixed densities do not provide"
                );
            }
        }
        self.restricted_scf_options().validate()?;
        if self.initial_guess_minimal_basis.trim().is_empty() {
            bail!("RHF initial_guess_minimal_basis must not be empty");
        }
        if !self.ediis_switch_threshold.is_finite()
            || !self.cdiis_switch_threshold.is_finite()
            || self.ediis_switch_threshold <= self.cdiis_switch_threshold
            || self.cdiis_switch_threshold <= 0.0
        {
            bail!("SCF EDIIS and CDIIS thresholds must be finite, positive, and descending");
        }
        if self.uhf_stability_occupied_window == 0 || self.uhf_stability_virtual_window == 0 {
            bail!("UHF stability occupied and virtual windows must be greater than zero");
        }
        if !self.uhf_stability_rotation.is_finite()
            || self.uhf_stability_rotation <= 0.0
            || self.uhf_stability_rotation >= 0.5
        {
            bail!("UHF stability rotation must be finite and in the interval (0, 0.5)");
        }
        if !self.uhf_stability_tolerance.is_finite() || self.uhf_stability_tolerance < 0.0 {
            bail!("UHF stability tolerance must be finite and nonnegative");
        }
        if !self.overlap_eigenvalue_floor.is_finite() || self.overlap_eigenvalue_floor <= 0.0 {
            bail!("RHF overlap_eigenvalue_floor must be finite and greater than zero");
        }
        Ok(())
    }
}
