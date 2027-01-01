//! The parsed command line, and the enumerations its fields take.
//!
//! Types only. Parsing lives in [`super::parse`], the string-to-enum helpers in
//! [`super::value_parsers`], and cross-option consistency in
//! [`super::validate`].

use super::*;

#[derive(Debug, Clone)]
pub(crate) struct Cli {
    pub(crate) optimization_tolerances: OptimizationTolerances,
    pub(crate) xyz_path: PathBuf,
    pub(crate) xyz_inline: Option<String>,
    /// `todo = counterpoise` / `--counterpoise "[1-3] [4-6]"`: the fragments
    /// of a counterpoise-corrected interaction energy.
    pub(crate) counterpoise: Option<behemoth::workflows::counterpoise::CounterpoiseRequest>,
    pub(crate) input_source: Option<PathBuf>,
    /// Normal input-file transport section; its parameters have explicit units.
    pub(crate) negf: Option<behemoth::transport::calculation_input::NegfInput>,
    pub(crate) xyz_reactant_path: Option<PathBuf>,
    pub(crate) xyz_product_path: Option<PathBuf>,
    pub(crate) gfn1_json_params: Option<PathBuf>,
    pub(crate) method: MethodChoice,
    /// Set when `--method` was literally `hf-3c`/`hf3c` rather than plain
    /// `hf`/`uhf`/`rohf`. `method` itself still resolves to
    /// [`MethodChoice::Hf`] (so the existing RHF/UHF/ROHF spin dispatch is
    /// unchanged) -- this flag is what tells `apply_hf3c_composite_defaults`
    /// and `run_hf` to pull in HF-3c's basis, dispersion, and gCP/SRB recipe.
    pub(crate) hf3c: bool,
    /// Set when `--method` was spelled `gtasi` rather than `tasi`.
    ///
    /// Both select the same TASI model and share every capability rule; they
    /// differ only in the atomic-orbital basis the integrals are evaluated in.
    /// `tasi` uses exact Slater orbitals, `gtasi` the historical rescaled
    /// STO-3G expansion. Carrying this as a basis flag rather than a separate
    /// `MethodChoice` variant keeps the two spellings from drifting apart in
    /// which features they support.
    pub tasi_gaussian_basis: bool,

    /// Lattice vectors, verbatim as written. `None` means a molecule.
    ///
    /// Kept as text rather than parsed here so that `--lattice` and
    /// `--lattice-units` may appear in either order on the command line.
    pub lattice: Option<String>,
    /// Units for [`Cli::lattice`] and for both periodic cutoffs.
    pub lattice_units: super::periodic::LatticeUnits,
    /// Brillouin-zone divisions, as written. `None` is the Gamma point alone.
    pub kmesh: Option<String>,
    /// Overlap image cutoff, in [`Cli::lattice_units`]. `None` takes the default.
    pub periodic_overlap_cutoff: Option<f64>,
    /// Repulsion image cutoff, in [`Cli::lattice_units`].
    pub periodic_repulsion_cutoff: Option<f64>,
    /// Dispersion image cutoff, in [`Cli::lattice_units`].
    pub periodic_dispersion_cutoff: Option<f64>,
    /// What a periodic `--opt` is allowed to move: atoms, cell, or both.
    pub relax: super::periodic::RelaxationChoice,
    /// External pressure in GPa; a periodic `--opt` then minimizes `E + pV`.
    pub pressure_gpa: f64,

    /// Set when `--method` was spelled `tasi1` or `gtasi1`.
    ///
    /// TASI1 is the same Hamiltonian with the short-range repulsion resolved by
    /// atomic shell rather than by atom type. It shares every capability rule
    /// with `tasi` for the same reason `gtasi` does.
    ///
    /// Independent of [`Cli::tasi_gaussian_basis`]: the repulsion is a classical
    /// two-body term, so the four combinations `tasi`, `gtasi`, `tasi1` and
    /// `gtasi1` are all meaningful.
    pub tasi1_shell_repulsion: bool,
    pub(crate) tasi_params: Option<PathBuf>,
    pub(crate) basis: Option<String>,
    pub(crate) ecp_backend: behemoth::integrals::ecp::EcpBackend,
    pub(crate) basis_by_atom: Option<Vec<String>>,
    pub(crate) ri_mp2_auxiliary_basis: Option<String>,
    /// Auxiliary basis for fitted pCCD; `None` resolves `<basis>-rifit`.
    pub(crate) pccd_auxiliary_basis: Option<String>,
    /// `@unoslgpt` settings (`--unoslgpt-*`).
    pub(crate) unoslgpt: UnoslgptCliSettings,
    pub(crate) functional: Option<String>,
    /// Evaluate the selected DFA once on a converged HF density (@dft density).
    pub(crate) dft_hf_density: bool,
    pub(crate) dft_temperature: Option<f64>,
    pub(crate) dft_cholesky_threshold: Option<f64>,
    pub(crate) cdft: Option<behemoth::correlation::dft::constrained::ConstrainedOptions>,
    pub(crate) dft_tuning: super::dft_extensions::TuningSettings,
    pub(crate) dispersion: Option<String>,
    pub(crate) d3_atm: bool,
    /// Disables the direct-minimisation rescue of a non-convergent SCF.
    ///
    /// The rescue is on by default: when DIIS gives up, the energy is minimised
    /// directly over orbital rotations from the orbitals it reached. Setting
    /// this restores the old behaviour, where a non-convergent SCF is an error.
    /// That is what you want when the failure itself is under investigation.
    pub(crate) no_scf_fallback: bool,
    /// Settings for detecting a failed DIIS SCF, every field reachable as
    /// `scf_stall_<field>` in `@scf` or `--scf-stall-<field>` on the
    /// command line.
    pub(crate) scf_stall: behemoth::solver::scf_stall_detector::StallDetectorOptions,
    /// pCCD behaviour, reached as `pccd_<field>` / `--pccd-<field>`.
    pub(crate) pccd: PccdSettings,
    /// Correlation and root settings for CC2 and RI-CC2.
    pub(crate) cc2: super::cc2::Settings,
    /// Separate ADC(2) controls prevent a stray @cc2 block from selecting a surface.
    pub(crate) adc2: super::cc2::Settings,
    /// Target spin, excited-state roots and CCSD response settings.
    pub(crate) eom: super::eom::Settings,
    /// CCSD behaviour, reached as `ccsd_<field>` / `--ccsd-<field>`.
    pub(crate) ccsd: CcsdSettings,
    /// Auto selects analytical curvature where implemented. Explicit
    /// full or coloured requests always select the corresponding stencil.
    pub(crate) hessian_method: HessianMethod,
    /// Distance beyond which the coloured Hessian assumes atoms do not
    /// couple, in Angstrom.
    pub(crate) hessian_cutoff_angstrom: f64,
    /// Frozen-core policy for conventional MP2, `mp2_frozen_core`.
    pub(crate) mp2_frozen_core: behemoth::correlation::frozen_core::FrozenCorePolicy,
    /// Dedicated @double_hybrid core policy; None selects the chemical core.
    pub(crate) double_hybrid_frozen_core: Option<behemoth::correlation::frozen_core::FrozenCorePolicy>,
    /// State-specific CIS(D) controls. Ground-state PT2 weights are fixed by the functional.
    pub(crate) double_hybrid_response: super::double_hybrid::ResponseControls,
    pub(crate) minus_1electron_guess: bool,
    /// Basis that guess runs in; `None` keeps the library default.
    pub(crate) minus_1electron_guess_basis: Option<String>,
    pub(crate) gcp: Option<String>,
    pub(crate) two_electron: TwoElectronChoice,
    /// An explicit backend takes precedence over the molecular DFT default.
    pub(crate) explicit_two_electron: bool,
    /// Report why automatic RI-JK was inapplicable before the first SCF.
    pub(crate) fitting_fallback: Option<String>,
    pub(crate) eri_engine: Option<EnergyEriEngine>,
    /// Integral-direct, incremental HF/RKS/UKS Fock builds (`direct_scf`).
    pub(crate) direct_scf: bool,
    /// `direct_scf = plain`: exact direct builds only, without RI-JK iterations.
    pub(crate) direct_scf_plain: bool,
    pub(crate) nao: nao::NaoCliOptions,
    pub(crate) jk_basis: String,
    pub(crate) dft_grid: MolecularGridOptions,
    pub(crate) corrected_grid: Option<behemoth::correlation::dft::CorrectedGrid>,
    pub(crate) nlc_grid: MolecularGridOptions,
    pub(crate) grid_explicit: bool,
    pub(crate) max_memory_mb: Option<usize>,
    pub(crate) nproc: Option<usize>,
    pub(crate) charge: isize,
    pub(crate) multiplicity: usize,
    /// Electronic levels (cm-1 above the ground level, degeneracy) for the thermochemistry; empty: the ground level
    /// with degeneracy `multiplicity`.
    pub(crate) electronic_levels: Vec<(f64, f64)>,
    pub(crate) spin: SpinPol,
    pub(crate) spin_explicit: bool,
    pub(crate) scf_mixer: ScfMixer,
    pub(crate) scf_energy_threshold: f64,
    pub(crate) scf_charge_threshold: f64,
    pub(crate) scf_damping: f64,
    pub(crate) scf_emergency_damping: f64,
    pub(crate) scf_level_shift: f64,
    pub(crate) scf_diis_max: usize,
    pub(crate) elec_temp: f64,
    pub(crate) verbosity: u8,
    pub(crate) energy: bool,
    pub(crate) adiabatic: Option<super::adiabatic::Options>,
    pub(crate) opt: bool,
    pub(crate) conformer_search: bool,
    pub(crate) conformer_search_options: ConformerSearchOptions,
    pub(crate) scan: bool,
    pub(crate) scan_coordinate: Option<ScanCoordinateChoice>,
    pub(crate) scan_atoms: Option<String>,
    pub(crate) scan_start: Option<f64>,
    pub(crate) scan_end: Option<f64>,
    pub(crate) scan_points: usize,
    /// Explicit scan targets (A or degrees) in scan order, from `@scan points`
    /// given as a list (`points = 2.2 2.25 2.3 ...`); `None` for `points = N`
    /// evenly spaced from `start` to `end`.
    pub(crate) scan_values: Option<Vec<f64>>,
    pub(crate) scan_mode: ScanModeChoice,
    pub(crate) scan_controls: super::scan_controls::Controls,
    pub(crate) opt_coord: OptimizationCoordinateChoice,
    pub(crate) opt_ts: bool,
    pub(crate) opt_irc: bool,
    pub(crate) opt_spincrossing: bool,
    pub(crate) bse_crossing: Option<super::gw_geometry::crossing::Options>,
    /// `todo = emission`: the full absorption-and-emission study.
    pub(crate) emission: bool,
    pub(crate) emission_skip_zero_point: bool,
    pub(crate) emission_hessian_step: f64,
    pub(crate) emission_resolution_cm1: f64,
    pub(crate) emission_quanta: usize,
    /// `todo = meci`: the minimum-energy conical intersection between two
    /// excited states, both counted from one.
    pub(crate) opt_meci: bool,
    pub(crate) meci_lower: usize,
    pub(crate) meci_upper: usize,
    pub(crate) meci_gap_tolerance: f64,
    pub(crate) opt_poormans_neb: bool,
    pub(crate) rda: bool,
    pub(crate) opt_ts_with_rda: bool,
    pub(crate) opt_neb_images: usize,
    pub(crate) opt_neb_maxiter: usize,
    pub(crate) irc_steps: usize,
    pub(crate) index_base: usize,
    pub(crate) reaction_bond_specs: Vec<String>,
    pub(crate) reaction_angle_specs: Vec<String>,
    pub(crate) reaction_dihedral_specs: Vec<String>,
    pub(crate) reaction_coordinate_specs: Vec<String>,
    pub(crate) reaction_transfer_spec: Option<String>,
    pub(crate) extra_bond_specs: Vec<String>,
    pub(crate) extra_angle_specs: Vec<String>,
    pub(crate) extra_dihedral_specs: Vec<String>,
    pub(crate) ts_max_cycles: usize,
    pub(crate) ts_initial_hessian: TransitionStateInitialHessian,
    pub(crate) ts_mode_tracking: TransitionStateModeTracking,
    pub(crate) ts_model_negative_curvature: f64,
    pub(crate) ts_hessian_recalc_interval: usize,
    pub(crate) ts_trust_radius: Option<f64>,
    pub(crate) ts_trust_radius_min: f64,
    pub(crate) ts_trust_radius_max: Option<f64>,
    pub(crate) ts_max_rejected_steps: usize,
    pub(crate) ts_project_eckart: bool,
    pub(crate) gradient: bool,
    pub(crate) point_charge_file: Option<PathBuf>,
    pub(crate) point_charge_pcgrad: Option<PathBuf>,
    pub(crate) engrad: bool,
    pub(crate) embedding_requested: bool,
    pub(crate) hessian: bool,
    pub(crate) freq: bool,
    /// Optional portable, full-precision molecular modes for normal-coordinate scans.
    pub(crate) save_modes: Option<PathBuf>,
    pub(crate) population: bool,
    pub(crate) natural_orbitals: bool,
    pub(crate) wf2molden: bool,
    pub(crate) electric_properties: bool,
    pub(crate) casci: bool,
    pub(crate) casci_active_orbitals: Vec<usize>,
    pub(crate) casci_electrons: Option<usize>,
    pub(crate) casci_orbitals: Option<usize>,
    pub(crate) casci_spin_sector: Option<(usize, usize)>,
    pub(crate) casci_integrals: CasciIntegralChoice,
    pub(crate) casci_auxiliary_basis: Option<String>,
    pub(crate) casci_solver: CasciSolverChoice,
    pub(crate) casci_roots: usize,
    pub(crate) casci_davidson_tolerance: f64,
    pub(crate) casci_davidson_max_iterations: usize,
    pub(crate) casci_davidson_verbose: bool,
    pub(crate) casci_leading_determinants: usize,
    pub(crate) casci_print: bool,
    pub(crate) apsg: bool,
    pub(crate) rpa: bool,
    pub(crate) tda: bool,
    pub(crate) stda: bool,
    pub(crate) stddft: bool,
    pub(crate) exact_response: exact_response::ExactResponseCli,
    pub(crate) gw: gw::GwCli,
    pub(crate) casscf: super::casscf::CasscfCli,
    pub(crate) qmmm: qmmm::QmmmCli,
    pub(crate) solvation: solvation::SolvationCli,
    pub(crate) stda_roots: usize,
    /// `stda_chemical_labels`: Pipek-Mezey labels in the sTDA decompositions
    /// (off; the localization costs far more than the sTDA).
    pub(crate) stda_chemical_labels: bool,
    pub(crate) stda_roots_explicit: bool,
    pub(crate) stda_orbitals: StddftOrbitalSource,
    pub(crate) stda_orbitals_explicit: bool,
    pub(crate) xtb4stda_executable: Option<PathBuf>,
    pub(crate) stddft_damping: Option<StddftKernelParameterization>,
    pub(crate) stddft_y_j: Option<f64>,
    pub(crate) stddft_y_k: Option<f64>,
    pub(crate) stddft_emax_ev: Option<f64>,
    pub(crate) moldyn: Option<MdEnsemble>,
    pub(crate) timestep_fs: f64,
    pub(crate) maxstep: usize,

    /// How each molecular-dynamics step seeds its SCF from previous steps.
    ///
    /// Distinct from the one-shot SCF initial guess (sad, core, huckel and
    /// friends), which decides how a *single* calculation starts from
    /// nothing.
    pub(crate) md_scf_guess: behemoth::moldyn::scf_guess::Scheme,

    /// Which matrix that extrapolation acts on.
    pub(crate) md_scf_guess_target: behemoth::moldyn::scf_guess::GuessTarget,
    /// Excited-state MD (`@mdrun tddft_guess`): start each step's TDDFT solve
    /// from the QTR-extrapolated transition densities of the previous steps
    /// (`true`, the default) or from gap unit vectors (`false`).
    pub(crate) md_tddft_guess: bool,
    /// `@mdrun grid_freeze`: one DFT grid topology for the whole trajectory.
    pub(crate) md_grid_freeze: bool,
    /// Energy/temperature line every this many MD steps; 1 prints every step.
    pub(crate) md_print_interval: usize,
    /// Trajectory frame every this many MD steps; 1 writes every step.
    pub(crate) trajectory_interval: usize,
    pub(crate) integrator: MdIntegrator,
    pub(crate) xtb_md_initial_guess: Option<XtbMdInitialGuessStrategy>,
    pub(crate) xtb_md_scf_diagnostics: bool,
    pub(crate) xtb_md_guess_linear_alpha: f64,
    pub(crate) xtb_md_guess_quadratic_alpha1: f64,
    pub(crate) xtb_md_guess_quadratic_alpha2: f64,
    pub(crate) xtb_md_guess_max_charge_step: f64,
    pub(crate) xtb_md_guess_slow_factor: f64,
    pub(crate) xtb_md_guess_slow_margin: usize,
    pub(crate) xtb_md_guess_min_slow_iterations: usize,
    pub(crate) xtb_md_guess_aux_omega_dt: f64,
    pub(crate) xtb_md_guess_aux_damping: f64,
    pub(crate) nvt_temp: f64,
    pub(crate) init_temp: Option<f64>,
    pub(crate) nvt_thermostat: ThermostatChoice,
    pub(crate) nvt_thermostat_parameter: f64,
    pub(crate) apsg_max_migration_sweeps: usize,
    pub(crate) apsg_max_subspace_size: usize,
    pub(crate) apsg_migration_threshold: f64,
    pub(crate) apsg_localize: LocalizationChoice,
    pub(crate) rpa_active_energy_window_ev: f64,
    pub(crate) rpa_response_kernel_scale: f64,
    pub(crate) rpa_atomic_hardness_source: RpaAtomicHardnessSource,
    pub(crate) rpa_kernel_model: RpaKernelModel,
    pub(crate) rpa_stability_threshold: f64,
    pub(crate) rpa_multipole_kernel: bool,
    pub(crate) rpa_multipole_lmax: usize,
    pub(crate) rpa_multipole_lambda_dipole: f64,
    pub(crate) rpa_multipole_lambda_quadrupole: f64,
    pub(crate) rpa_multipole_exchange_eta: f64,
    pub(crate) rpa_multipole_exchange_alpha: f64,
    pub(crate) finite_field_dipole: bool,
    pub(crate) finite_field_polarizability: bool,
    pub(crate) field: f64,
    /// Uniform field added to the Gaussian one-electron Hamiltonian, in Eh/(e a0).
    pub(crate) electric_field: [f64; 3],
    pub(crate) localize: Option<LocalizationChoice>,
    pub(crate) ab_initio_scf: AbInitioScfOverrides,
    pub(crate) kalman_diis: Option<behemoth::solver::kalman_diis::KalmanDiisOptions>,
    pub(crate) roks_solver: RoksSolver,
    pub(crate) roks: LowspinRoksOverrides,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct AbInitioScfOverrides {
    pub(crate) mixer: Option<ScfMixer>,
    pub(crate) max_iterations: Option<usize>,
    pub(crate) energy_tolerance: Option<f64>,
    pub(crate) density_tolerance: Option<f64>,
    pub(crate) density_damping: Option<f64>,
    pub(crate) diis_subspace: Option<usize>,
    pub(crate) convergence_tier: Option<ScfConvergenceTier>,
    pub(crate) initial_guess: Option<RhfInitialGuess>,
    pub(crate) level_shift: Option<f64>,
    pub(crate) orbital_gradient_tolerance: Option<f64>,
    /// `@scf uhf_stability`: the UHF stability search after convergence.
    pub(crate) uhf_stability: Option<bool>,
    /// `@scf guess_mix`: HOMO-LUMO mixed symmetry-breaking UHF guess.
    pub(crate) uhf_guess_mix: Option<bool>,
}

/// Which two-electron integrals CCSD uses: CCSD, CD-CCSD or RI-CCSD on the
/// method line (`--ccsd-integrals`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CcsdIntegralChoice {
    /// Exact AO integrals, transformed once.
    Exact,
    /// Cholesky vectors of the AO integrals (`@ccsd cholesky_threshold`).
    Cholesky,
    /// Density fitting in a correlation-fitting (RIFIT) basis (`auxbasis`).
    Ri,
}

/// User-settable CCSD behaviour, reached as `ccsd_<field>`.
#[derive(Clone, Debug)]
pub(crate) struct CcsdSettings {
    /// Occupied orbitals kept out of the correlation: the chemical core by
    /// default, as for every correlation method.
    pub(crate) frozen_core: behemoth::correlation::frozen_core::FrozenCorePolicy,
    /// `None` means exact, or RI when the SCF itself runs on RI-JK (it then
    /// keeps no four-index integrals to transform).
    pub(crate) integrals: Option<CcsdIntegralChoice>,
    pub(crate) cholesky_threshold: f64,
    /// RI auxiliary basis; `None` resolves `<basis>-rifit`.
    pub(crate) auxiliary_basis: Option<String>,
    pub(crate) max_iterations: Option<usize>,
    pub(crate) energy_tolerance: Option<f64>,
    pub(crate) amplitude_tolerance: Option<f64>,
    /// `ccsd_ladder`: auto (default), stored or direct.
    pub(crate) ladder: behemoth::correlation::ccsd::CcsdLadder,
    /// `ccsd_triples`: auto (default), occupied or virtual.
    pub(crate) triples: behemoth::correlation::ccsd::CcsdTriples,
    /// The determinant of UCCSD: `method = UHF CCSD` (default) or
    /// `method = ROHF CCSD` (`--uccsd-reference uhf|rohf`).
    pub(crate) rohf_reference: bool,
}

impl Default for CcsdSettings {
    fn default() -> Self {
        Self {
            frozen_core: Default::default(),
            integrals: None,
            cholesky_threshold: 1.0e-8,
            auxiliary_basis: None,
            max_iterations: None,
            energy_tolerance: None,
            amplitude_tolerance: None,
            ladder: Default::default(),
            triples: Default::default(),
            rohf_reference: false,
        }
    }
}

/// User-settable pCCD behaviour, reached as `pccd_<field>`.
#[derive(Clone, Debug)]
pub(crate) struct PccdSettings {
    /// Optimise the orbitals. **On by default**: pCCD without orbital
    /// optimisation is size extensive but *not size consistent*, so it gets
    /// binding energies and reaction energies wrong. Switching it off is for
    /// comparison against a frozen-orbital reference, not for production.
    pub(crate) orbital_optimisation: bool,
    /// Which occupied orbitals to keep out of the correlation treatment.
    pub(crate) frozen_core: behemoth::correlation::frozen_core::FrozenCorePolicy,
    /// Whether the user named a frozen core rather than inheriting the default.
    ///
    /// The distinction matters because orbital optimisation and a frozen core
    /// cannot currently be combined. A *defaulted* frozen core therefore yields
    /// to orbital optimisation silently but visibly, while one the user asked
    /// for is refused outright -- quietly correlating electrons someone asked to
    /// freeze would be the worse failure.
    pub(crate) frozen_core_explicit: bool,
    /// Virtual orbitals dropped from the top of the active space.
    pub(crate) frozen_virtual: usize,
}

impl Default for PccdSettings {
    fn default() -> Self {
        Self {
            orbital_optimisation: true,
            frozen_core: Default::default(),
            frozen_core_explicit: false,
            frozen_virtual: 0,
        }
    }
}

/// Select the electronic Hessian or an explicit gradient-difference stencil.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HessianMethod {
    /// Analytical for supported models, otherwise dense differences.
    Auto,
    /// One coordinate per gradient pair: `6 N_atoms` evaluations, no assumptions.
    Full,
    /// One colour per gradient pair. Exact for every atom pair within the
    /// cutoff; the coupling beyond it is neglected, and how much was
    /// neglected is measured from the rows no displaced atom touched and
    /// reported. See `normalmode::fd_hessian_coloured`.
    Coloured,
}

impl HessianMethod {
    pub(crate) fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "full" | "dense" | "column" | "numerical" | "fd" => Ok(Self::Full),
            "coloured" | "colored" | "colouring" | "coloring" | "sparse" => Ok(Self::Coloured),
            other => anyhow::bail!("hessian_method must be `auto`, `full` or `coloured`, got `{other}`"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FunctionalChoice {
    Svwn5,
    SlaterPw92,
    Svwn5Legacy,
    SlaterPw92Legacy,
    Pbe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OptimizationCoordinateChoice {
    Cartesian,
    Internal,
    PulayRedundantInternal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScanCoordinateChoice {
    Bond,
    Angle,
    Dihedral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ScanModeChoice {
    Rigid,
    #[default]
    Relaxed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocalizationChoice {
    Boys,
    PipekMezey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum CasciIntegralChoice {
    #[default]
    Exact,
    Ri,
    RiJk,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum CasciSolverChoice {
    #[default]
    Davidson,
    Dense,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThermostatChoice {
    Langevin,
    Berendsen,
    Andersen,
    AndersenCollective,
    NoseHoover,
    NoseHooverGlobal,
    Gle,
}

/// `@unoslgpt` settings as given; validated when the method runs.
#[derive(Debug, Clone, Default)]
pub(crate) struct UnoslgptCliSettings {
    /// `singlet` (default) or `triplet`.
    pub(crate) state: Option<String>,
    /// Weak-UNO occupation above which a pair is split (default 0.02).
    pub(crate) threshold: Option<f64>,
    /// `pseudocanonical` (default) or `boys`.
    pub(crate) orbitals: Option<String>,
    /// `v1` (default), `v2` or `both`.
    pub(crate) virtual_partitioning: Option<String>,
    /// Policy for the doubly occupied geminals. Omission retains the
    /// historical default of zero frozen pairs for this method.
    pub(crate) frozen_core: Option<behemoth::correlation::frozen_core::FrozenCorePolicy>,
    /// `cholesky` (default) or `ri`.
    pub(crate) integrals: Option<String>,
    /// JK-fitting basis for `integrals = ri`.
    pub(crate) auxiliary_basis: Option<String>,
    /// Cholesky threshold (default 1e-9 Eh).
    pub(crate) cholesky_threshold: Option<f64>,
}
