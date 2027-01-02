//! Turning an argument vector into a [`Cli`].

use super::*;

#[path = "ri_flags.rs"]
mod ri_flags;

impl Cli {
    pub(crate) fn parse(args: Vec<String>) -> Result<Self> {
        let unfitted_screening = args.windows(2).any(|w| {
            matches!(w[0].as_str(), "--gw-ri-aux" | "--rpa-ri-aux" | "--bse-ri-aux")
                && w[1].eq_ignore_ascii_case("false")
        });
        let mut cli = Self::parse_fields(ri_flags::expand(args)?)?;
        if unfitted_screening && cli.gw.rpa_energy_fitted() {
            bail!("this GW/RPA route requires fitted integrals, remove the false RI switch");
        }
        if matches!(cli.casci_integrals, CasciIntegralChoice::Ri) {
            let basis = cli.basis.as_deref().ok_or_else(|| anyhow::anyhow!("RI-CASCI requires --basis"))?;
            cli.casci_auxiliary_basis = Some(crate::advanced::auxiliary_basis_for(basis)?);
        }
        cli.resolve_cli_jk_basis()?;
        cli.resolve_reference_fitting()?;
        Ok(cli)
    }

    /// Handle informational requests before parsing a calculation. Returning
    /// leaves the caller in control of output flushing and the exit status.
    pub(crate) fn print_information(args: &[String]) -> Result<bool> {
        if args.first().is_some_and(|argument| argument == "--list") {
            if args.len() != 2 {
                bail!(
                    "--list requires exactly one category: func, xc, abinitio, basis, disp, vdw, or scf"
                );
            }
            print_list_catalog(&args[1])?;
            return Ok(true);
        }

        if args.is_empty() || args.iter().any(|arg| arg == "-h" || arg == "--help") {
            print_requested_help(args)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Shared argument pass. File input still has to attach the geometry,
    /// atomwise basis and electronic overrides before backend validation.
    pub(super) fn parse_fields(args: Vec<String>) -> Result<Self> {
        let default_xtb_md_guess = XtbMdInitialGuessOptions::default();
        let mut cli = Self {
            optimization_tolerances: Default::default(),
            xyz_path: PathBuf::new(),
            xyz_inline: None,
            counterpoise: None,
            input_source: None,
            negf: None,
            xyz_reactant_path: None,
            xyz_product_path: None,
            gfn1_json_params: None,
            tasi_params: None,
            method: MethodChoice::Xtb,
            hf3c: false,
            tasi_gaussian_basis: false,
            lattice: None,
            kmesh: None,
            lattice_units: super::periodic::LatticeUnits::default(),
            periodic_overlap_cutoff: None,
            periodic_repulsion_cutoff: None,
            periodic_dispersion_cutoff: None,
            relax: super::periodic::RelaxationChoice::default(),
            pressure_gpa: 0.0,
            tasi1_shell_repulsion: false,
            basis: None,
            ecp_backend: behemoth::integrals::ecp::EcpBackend::Auto,
            basis_by_atom: None,
            ri_mp2_auxiliary_basis: None,
            pccd_auxiliary_basis: None,
            unoslgpt: Default::default(),
            functional: None,
            dispersion: None,
            d3_atm: false,
            no_scf_fallback: false,
            scf_stall: Default::default(),
            pccd: Default::default(),
            cc2: Default::default(),
            adc2: Default::default(),
            eom: Default::default(),
            ccsd: Default::default(),
            hessian_method: HessianMethod::Auto,
            hessian_cutoff_angstrom: 8.0,
            mp2_frozen_core: Default::default(),
            double_hybrid_frozen_core: None,
            double_hybrid_response: Default::default(),
            dft_hf_density: false,
            dft_temperature: None,
            dft_cholesky_threshold: None,
            cdft: None,
            dft_tuning: Default::default(),
            minus_1electron_guess: false,
            minus_1electron_guess_basis: None,
            gcp: None,
            two_electron: TwoElectronChoice::Exact,
            explicit_two_electron: false,
            fitting_fallback: None,
            eri_engine: None,
            direct_scf: false,
            direct_scf_plain: false,
            nao: Default::default(),
            jk_basis: "auto".to_string(),
            dft_grid: MolecularGridOptions::default(),
            corrected_grid: None,
            nlc_grid: behemoth::correlation::dft::vv10_integrator::NonlocalOptions::default().grid,
            grid_explicit: false,
            max_memory_mb: None,
            nproc: None,
            charge: 0,
            multiplicity: 1,
            electronic_levels: Vec::new(),
            spin: SpinPol::Rohf,
            spin_explicit: false,
            scf_mixer: ScfMixer::Broyden,
            scf_energy_threshold: 1.0e-9,
            scf_charge_threshold: 2.0e-5,
            scf_damping: 0.3,
            scf_emergency_damping: 0.15,
            scf_level_shift: 0.0,
            scf_diis_max: 6,
            elec_temp: 300.0,
            verbosity: 0,
            energy: false,
            adiabatic: None,
            opt: false,
            conformer_search: false,
            conformer_search_options: ConformerSearchOptions::default(),
            scan: false,
            scan_coordinate: None,
            scan_atoms: None,
            scan_start: None,
            scan_end: None,
            scan_points: 11,
            scan_values: None,
            scan_mode: ScanModeChoice::Relaxed,
            scan_controls: Default::default(),
            opt_coord: OptimizationCoordinateChoice::Internal,
            opt_ts: false,
            opt_irc: false,
            opt_spincrossing: false,
            bse_crossing: None,
            emission: false,
            emission_skip_zero_point: false,
            emission_hessian_step: 5.0e-3,
            emission_resolution_cm1: 10.0,
            emission_quanta: 12,
            opt_meci: false,
            meci_lower: 1,
            meci_upper: 2,
            meci_gap_tolerance: 1.0e-4,
            opt_poormans_neb: false,
            rda: false,
            opt_ts_with_rda: false,
            opt_neb_images: 9,
            opt_neb_maxiter: 50,
            irc_steps: 50,
            index_base: 1,
            reaction_bond_specs: Vec::new(),
            reaction_angle_specs: Vec::new(),
            reaction_dihedral_specs: Vec::new(),
            reaction_coordinate_specs: Vec::new(),
            reaction_transfer_spec: None,
            extra_bond_specs: Vec::new(),
            extra_angle_specs: Vec::new(),
            extra_dihedral_specs: Vec::new(),
            ts_max_cycles: 100,
            ts_initial_hessian: TransitionStateInitialHessian::Exact,
            ts_mode_tracking: TransitionStateModeTracking::Internal,
            ts_model_negative_curvature: 0.05,
            ts_hessian_recalc_interval: 0,
            ts_trust_radius: None,
            ts_trust_radius_min: 1.0e-4,
            ts_trust_radius_max: None,
            ts_max_rejected_steps: 8,
            ts_project_eckart: true,
            gradient: false,
            point_charge_file: None,
            point_charge_pcgrad: None,
            engrad: false,
            embedding_requested: false,
            hessian: false,
            freq: false,
            save_modes: None,
            population: false,
            natural_orbitals: false,
            wf2molden: false,
            electric_properties: false,
            casci: false,
            casci_active_orbitals: Vec::new(),
            casci_electrons: None,
            casci_orbitals: None,
            casci_spin_sector: None,
            casci_integrals: CasciIntegralChoice::Exact,
            casci_auxiliary_basis: None,
            casci_solver: CasciSolverChoice::Davidson,
            casci_roots: 1,
            casci_davidson_tolerance: 1.0e-8,
            casci_davidson_max_iterations: 200,
            casci_davidson_verbose: false,
            casci_leading_determinants: 5,
            casci_print: true,
            apsg: false,
            rpa: false,
            tda: false,
            stda: false,
            stddft: false,
            exact_response: Default::default(),
            gw: Default::default(),
            casscf: Default::default(),
            qmmm: Default::default(),
            solvation: Default::default(),
            stda_roots: 5,
            stda_chemical_labels: false,
            stda_roots_explicit: false,
            stda_orbitals: StddftOrbitalSource::default(),
            stda_orbitals_explicit: false,
            xtb4stda_executable: None,
            stddft_damping: None,
            stddft_y_j: None,
            stddft_y_k: None,
            stddft_emax_ev: None,
            moldyn: None,
            timestep_fs: 0.5,
            maxstep: 500,
            md_scf_guess: behemoth::moldyn::scf_guess::Scheme::default(),
            md_scf_guess_target: behemoth::moldyn::scf_guess::GuessTarget::default(),
            md_tddft_guess: true,
            md_grid_freeze: true,
            md_print_interval: 10,
            trajectory_interval: 1,
            integrator: MdIntegrator::VelocityVerlet,
            xtb_md_initial_guess: None,
            xtb_md_scf_diagnostics: false,
            xtb_md_guess_linear_alpha: default_xtb_md_guess.linear_alpha,
            xtb_md_guess_quadratic_alpha1: default_xtb_md_guess.quadratic_alpha1,
            xtb_md_guess_quadratic_alpha2: default_xtb_md_guess.quadratic_alpha2,
            xtb_md_guess_max_charge_step: default_xtb_md_guess.max_charge_step,
            xtb_md_guess_slow_factor: default_xtb_md_guess.slow_iteration_factor,
            xtb_md_guess_slow_margin: default_xtb_md_guess.slow_iteration_margin,
            xtb_md_guess_min_slow_iterations: default_xtb_md_guess.min_slow_iterations,
            xtb_md_guess_aux_omega_dt: default_xtb_md_guess.auxiliary_omega_dt,
            xtb_md_guess_aux_damping: default_xtb_md_guess.auxiliary_damping,
            nvt_temp: 300.0,
            init_temp: None,
            nvt_thermostat: ThermostatChoice::Langevin,
            nvt_thermostat_parameter: 1.0,
            apsg_max_migration_sweeps: 60,
            apsg_max_subspace_size: 8,
            apsg_migration_threshold: 1.0e-10,
            apsg_localize: LocalizationChoice::Boys,
            rpa_active_energy_window_ev: 12.0,
            rpa_response_kernel_scale: f64::NAN,
            rpa_atomic_hardness_source: RpaAtomicHardnessSource::Specific,
            rpa_kernel_model: RpaKernelModel::LowdinJK,
            rpa_stability_threshold: 1.0e-10,
            rpa_multipole_kernel: false,
            rpa_multipole_lmax: 1,
            rpa_multipole_lambda_dipole: 1.0,
            rpa_multipole_lambda_quadrupole: 1.0,
            rpa_multipole_exchange_eta: 0.0,
            rpa_multipole_exchange_alpha: 2.0,
            finite_field_dipole: false,
            finite_field_polarizability: false,
            field: 0.002,
            electric_field: [0.0; 3],
            localize: None,
            ab_initio_scf: AbInitioScfOverrides::default(),
            kalman_diis: None,
            roks_solver: RoksSolver::default(),
            roks: LowspinRoksOverrides::default(),
        };

        // Keep the task independent of option order. Input-file settings
        // follow the todo list, whereas CLI settings can occur on either side.
        let mut numerical_hessian = false;
        let mut i = 0usize;
        while i < args.len() {
            match args[i].as_str() {
                "--xyz" => {
                    i += 1;
                    cli.xyz_path = PathBuf::from(value(&args, i, "--xyz")?);
                }
                "--xyz_reactant" => {
                    i += 1;
                    cli.xyz_reactant_path = Some(PathBuf::from(value(&args, i, "--xyz_reactant")?));
                }
                "--xyz_product" | "--xyz_products" => {
                    i += 1;
                    cli.xyz_product_path = Some(PathBuf::from(value(&args, i, "--xyz_product")?));
                }
                "--method" => {
                    i += 1;
                    let requested = value(&args, i, "--method")?;
                    cli.method = parse_method(requested)?;
                    cli.tasi_gaussian_basis = matches!(
                        requested
                            .chars()
                            .filter(|character| character.is_ascii_alphanumeric())
                            .flat_map(char::to_lowercase)
                            .collect::<String>()
                            .as_str(),
                        "gtasi" | "tasigaussian" | "tasisto3g" | "gtasi1"
                    );
                    cli.tasi1_shell_repulsion = matches!(
                        requested
                            .chars()
                            .filter(|character| character.is_ascii_alphanumeric())
                            .flat_map(char::to_lowercase)
                            .collect::<String>()
                            .as_str(),
                        "tasi1" | "gtasi1"
                    );
                    cli.hf3c = matches!(
                        requested
                            .chars()
                            .filter(|character| character.is_ascii_alphanumeric())
                            .flat_map(char::to_lowercase)
                            .collect::<String>()
                            .as_str(),
                        "hf3c"
                    );
                }
                "--gfn1-json-params" => {
                    i += 1;
                    cli.gfn1_json_params =
                        Some(PathBuf::from(value(&args, i, "--gfn1-json-params")?));
                }
                "--lattice" => {
                    i += 1;
                    cli.lattice = Some(value(&args, i, "--lattice")?.to_string());
                }
                "--lattice-units" => {
                    i += 1;
                    cli.lattice_units =
                        super::periodic::parse_lattice_units(value(&args, i, "--lattice-units")?)?;
                }
                "--kmesh" | "--kpoints" => {
                    i += 1;
                    cli.kmesh = Some(value(&args, i, "--kmesh")?.to_string());
                }
                "--periodic-overlap-cutoff" => {
                    i += 1;
                    cli.periodic_overlap_cutoff =
                        Some(value(&args, i, "--periodic-overlap-cutoff")?.parse()?);
                }
                "--periodic-repulsion-cutoff" => {
                    i += 1;
                    cli.periodic_repulsion_cutoff =
                        Some(value(&args, i, "--periodic-repulsion-cutoff")?.parse()?);
                }
                "--relax" => {
                    i += 1;
                    cli.relax = super::periodic::parse_relaxation(value(&args, i, "--relax")?)?;
                }
                "--pressure" => {
                    i += 1;
                    cli.pressure_gpa = value(&args, i, "--pressure")?.parse()?;
                }
                "--periodic-dispersion-cutoff" => {
                    i += 1;
                    cli.periodic_dispersion_cutoff =
                        Some(value(&args, i, "--periodic-dispersion-cutoff")?.parse()?);
                }
                "--tasi-params" => {
                    i += 1;
                    cli.tasi_params = Some(PathBuf::from(value(&args, i, "--tasi-params")?));
                }
                "--ecp-backend" => {
                    i += 1;
                    cli.ecp_backend = value(&args, i, "--ecp-backend")?.parse()?;
                    cli.ecp_backend.resolved()?;
                }
                "--basis" => {
                    i += 1;
                    cli.basis = Some(value(&args, i, "--basis")?.to_string());
                }
                "--nao-species-dir" | "--nao-radial" | "--nao-angular" | "--nao-batch" | "--nao-aux-cut" | "--nao-ri" | "--nao-aux-extra" | "--nao-aux-z" | "--nao-hartree" | "--nao-exchange" | "--nao-fft-spacing" | "--nao-fft-padding" | "--nao-fft-origin" | "--nao-fft-assignment" => {
                    let flag = args[i].clone();
                    i += 1;
                    cli.nao.set(&flag, value(&args, i, &flag)?)?;
                }
                "--functional" | "--func" | "--xc" => {
                    i += 1;
                    cli.functional = Some(value(&args, i, "--functional/--func/--xc")?.to_string());
                }
                "--dispersion" | "--disp" => {
                    i += 1;
                    cli.dispersion = Some(value(&args, i, "--dispersion/--disp")?.to_string());
                }
                "--d3-atm" | "--atm" => cli.d3_atm = true,
                "--gcp" => {
                    i += 1;
                    cli.gcp = Some(value(&args, i, "--gcp")?.to_string());
                }
                "--two-electron" => {
                    anyhow::ensure!(!cli.explicit_two_electron, "Choose just one reference backend. NoRIJK conflicts with a second two-electron selection");
                    cli.explicit_two_electron = true;
                    i += 1;
                    cli.two_electron = parse_two_electron(value(&args, i, "--two-electron")?)?;
                }
                key if key.eq_ignore_ascii_case("--norijk") || key.eq_ignore_ascii_case("--no-rijk") => {
                    anyhow::ensure!(!cli.explicit_two_electron, "Choose just one reference backend. NoRIJK conflicts with a second two-electron selection");
                    cli.explicit_two_electron = true;
                    cli.two_electron = TwoElectronChoice::Exact;
                }
                "--eri-engine" => {
                    i += 1;
                    cli.eri_engine = Some(EnergyEriEngine::parse(value(&args, i, "--eri-engine")?)?);
                }
                "--direct-scf" => {
                    i += 1;
                    let choice = value(&args, i, "--direct-scf")?;
                    cli.direct_scf_plain = choice.eq_ignore_ascii_case("plain");
                    cli.direct_scf = cli.direct_scf_plain
                        || super::input::parse_input_bool(choice).map_err(|_| {
                            anyhow::anyhow!("direct_scf expects true, false or plain")
                        })?;
                }
                "--jk-basis" => {
                    i += 1;
                    cli.jk_basis = value(&args, i, "--jk-basis")?.to_ascii_lowercase();
                }
                "--memory" => {
                    i += 1;
                    cli.max_memory_mb = Some(value(&args, i, "--memory")?.parse()?);
                }
                "--nproc" => {
                    i += 1;
                    cli.nproc = Some(value(&args, i, "--nproc")?.parse()?);
                }
                "--charge" => {
                    i += 1;
                    cli.charge = value(&args, i, "--charge")?.parse()?;
                }
                "--multi" => {
                    i += 1;
                    cli.multiplicity = value(&args, i, "--multi")?.parse()?;
                }
                "--electronic-levels" => {
                    i += 1;
                    cli.electronic_levels =
                        super::value_parsers::parse_electronic_levels(value(&args, i, "--electronic-levels")?)?;
                }
                "--spinpol" => {
                    i += 1;
                    cli.spin = parse_spin(value(&args, i, "--spinpol")?)?;
                    cli.spin_explicit = true;
                }
                "--scf-mixer" => {
                    i += 1;
                    let mixer = parse_scf_mixer(value(&args, i, "--scf-mixer")?)?;
                    cli.scf_mixer = mixer;
                    cli.ab_initio_scf.mixer = Some(mixer);
                }
                "--scf-kalman" => {
                    i += 1;
                    let specification = value(&args, i, "--scf-kalman")?;
                    cli.kalman_diis = if specification.eq_ignore_ascii_case("off") { None } else {
                        let mut settings = behemoth::solver::kalman_diis::KalmanDiisOptions::parse(specification)?;
                        settings.diagnostics = true;
                        Some(settings)
                    };
                }
                "--scf-maxiter" | "--scf-max-iterations" => {
                    i += 1;
                    cli.ab_initio_scf.max_iterations =
                        Some(value(&args, i, "--scf-maxiter")?.parse()?);
                }
                "--scf-ethresh" => {
                    i += 1;
                    let threshold = value(&args, i, "--scf-ethresh")?.parse()?;
                    cli.scf_energy_threshold = threshold;
                    cli.ab_initio_scf.energy_tolerance = Some(threshold);
                }
                "--scf-qconv" => {
                    i += 1;
                    let threshold = value(&args, i, "--scf-qconv")?.parse()?;
                    cli.scf_charge_threshold = threshold;
                    cli.ab_initio_scf.density_tolerance = Some(threshold);
                }
                "--scf-damping" => {
                    i += 1;
                    let damping = value(&args, i, "--scf-damping")?.parse()?;
                    cli.scf_damping = damping;
                    cli.ab_initio_scf.density_damping = Some(damping);
                }
                "--scf-emergency-damping" => {
                    i += 1;
                    cli.scf_emergency_damping =
                        value(&args, i, "--scf-emergency-damping")?.parse()?;
                }
                "--scf-level-shift" | "--level-shift" => {
                    i += 1;
                    let shift = value(&args, i, "--scf-level-shift")?.parse()?;
                    cli.scf_level_shift = shift;
                    cli.ab_initio_scf.level_shift = Some(shift);
                }
                "--scf-diis-max" => {
                    i += 1;
                    let subspace = value(&args, i, "--scf-diis-max")?.parse()?;
                    cli.scf_diis_max = subspace;
                    cli.ab_initio_scf.diis_subspace = Some(subspace);
                }
                "--scf-convergence" | "--scf-conv" | "--convergence" => {
                    i += 1;
                    cli.ab_initio_scf.convergence_tier = Some(ScfConvergenceTier::parse(value(
                        &args,
                        i,
                        "--scf-convergence",
                    )?)?);
                }
                bare if ScfConvergenceTier::parse(bare.trim_start_matches("--")).is_ok()
                    && bare.starts_with("--") =>
                {
                    cli.ab_initio_scf.convergence_tier =
                        Some(ScfConvergenceTier::parse(bare.trim_start_matches("--"))?);
                }
                "--scf-guess" | "--scf-initial-guess" => {
                    i += 1;
                    cli.ab_initio_scf.initial_guess =
                        Some(parse_initial_guess(value(&args, i, "--scf-guess")?)?);
                }
                "--scf-gconv" | "--scf-orbital-gradient" => {
                    i += 1;
                    cli.ab_initio_scf.orbital_gradient_tolerance =
                        Some(value(&args, i, "--scf-gconv")?.parse()?);
                }
                "--roks-solver" => {
                    i += 1;
                    cli.roks_solver = parse_roks_solver(value(&args, i, "--roks-solver")?)?;
                }
                "--roks-max-iterations" => {
                    i += 1;
                    cli.roks.max_iterations =
                        Some(value(&args, i, "--roks-max-iterations")?.parse()?);
                }
                "--roks-gradient-tolerance" => {
                    i += 1;
                    cli.roks.gradient_tolerance =
                        Some(value(&args, i, "--roks-gradient-tolerance")?.parse()?);
                }
                "--roks-square-gradient-tolerance" => {
                    i += 1;
                    cli.roks.square_gradient_tolerance =
                        Some(value(&args, i, "--roks-square-gradient-tolerance")?.parse()?);
                }
                "--roks-sgm-finite-difference-step" => {
                    i += 1;
                    cli.roks.sgm_finite_difference_step =
                        Some(value(&args, i, "--roks-sgm-finite-difference-step")?.parse()?);
                }
                "--roks-sgm-initial-trust-radius" => {
                    i += 1;
                    cli.roks.sgm_initial_trust_radius =
                        Some(value(&args, i, "--roks-sgm-initial-trust-radius")?.parse()?);
                }
                "--roks-sgm-max-trust-radius" => {
                    i += 1;
                    cli.roks.sgm_max_trust_radius =
                        Some(value(&args, i, "--roks-sgm-max-trust-radius")?.parse()?);
                }
                "--roks-sgm-min-trust-radius" => {
                    i += 1;
                    cli.roks.sgm_min_trust_radius =
                        Some(value(&args, i, "--roks-sgm-min-trust-radius")?.parse()?);
                }
                "--roks-gfdiis-diis-history" => {
                    i += 1;
                    cli.roks.gfdiis_diis_history =
                        Some(value(&args, i, "--roks-gfdiis-diis-history")?.parse()?);
                }
                "--roks-gfdiis-level-shift-closed-open" => {
                    i += 1;
                    cli.roks.gfdiis_level_shift_closed_open =
                        Some(value(&args, i, "--roks-gfdiis-level-shift-closed-open")?.parse()?);
                }
                "--roks-gfdiis-level-shift-open-virtual" => {
                    i += 1;
                    cli.roks.gfdiis_level_shift_open_virtual =
                        Some(value(&args, i, "--roks-gfdiis-level-shift-open-virtual")?.parse()?);
                }
                "--roks-gfdiis-level-shift-open-open" => {
                    i += 1;
                    cli.roks.gfdiis_level_shift_open_open =
                        Some(value(&args, i, "--roks-gfdiis-level-shift-open-open")?.parse()?);
                }
                "--roks-gfdiis-shift-removal-gradient-threshold" => {
                    i += 1;
                    cli.roks.gfdiis_shift_removal_gradient_threshold = Some(
                        value(&args, i, "--roks-gfdiis-shift-removal-gradient-threshold")?
                            .parse()?,
                    );
                }
                "--roks-gfdiis-state-tracking" => {
                    i += 1;
                    cli.roks.gfdiis_state_tracking = Some(parse_roks_state_tracking(value(
                        &args,
                        i,
                        "--roks-gfdiis-state-tracking",
                    )?)?);
                }
                "--roks-bfgs-initial-trust-radius" => {
                    i += 1;
                    cli.roks.bfgs_initial_trust_radius =
                        Some(value(&args, i, "--roks-bfgs-initial-trust-radius")?.parse()?);
                }
                "--roks-bfgs-max-trust-radius" => {
                    i += 1;
                    cli.roks.bfgs_max_trust_radius =
                        Some(value(&args, i, "--roks-bfgs-max-trust-radius")?.parse()?);
                }
                "--roks-bfgs-min-trust-radius" => {
                    i += 1;
                    cli.roks.bfgs_min_trust_radius =
                        Some(value(&args, i, "--roks-bfgs-min-trust-radius")?.parse()?);
                }
                "--roks-bfgs-sufficient-decrease" => {
                    i += 1;
                    cli.roks.bfgs_sufficient_decrease =
                        Some(value(&args, i, "--roks-bfgs-sufficient-decrease")?.parse()?);
                }
                "--roks-bfgs-curvature-floor" => {
                    i += 1;
                    cli.roks.bfgs_curvature_floor =
                        Some(value(&args, i, "--roks-bfgs-curvature-floor")?.parse()?);
                }
                "--roks-bfgs-minimum-occupied-subspace-overlap" => {
                    i += 1;
                    cli.roks.bfgs_minimum_occupied_subspace_overlap = Some(
                        value(&args, i, "--roks-bfgs-minimum-occupied-subspace-overlap")?
                            .parse()?,
                    );
                }
                "--elec-temp" | "--electronic-temperature" => {
                    i += 1;
                    cli.elec_temp = value(&args, i, "--elec-temp")?.parse()?;
                }
                "--verbosity" => {
                    i += 1;
                    cli.verbosity = value(&args, i, "--verbosity")?.parse()?;
                }
                "--no-scf-fallback" => cli.no_scf_fallback = true,
                "--hessian-method" => {
                    i += 1;
                    cli.hessian_method = HessianMethod::parse(value(&args, i, "--hessian-method")?)?;
                }
                "--hessian-cutoff" => {
                    i += 1;
                    let raw = value(&args, i, "--hessian-cutoff")?;
                    cli.hessian_cutoff_angstrom = raw.parse().ok().filter(|c: &f64| c.is_finite() && *c > 0.0)
                        .ok_or_else(|| anyhow::anyhow!("--hessian-cutoff expects a positive distance in Angstrom, got `{raw}`"))?;
                }
                "--no-scf-stall-detection" => cli.scf_stall.enabled = false,
                "--no-pccd-orbital-optimisation" | "--no-pccd-orbital-optimization" => {
                    cli.pccd.orbital_optimisation = false
                }
                "--mp2-frozen-core" => {
                    i += 1;
                    cli.mp2_frozen_core =
                        behemoth::correlation::frozen_core::FrozenCorePolicy::parse(value(
                            &args,
                            i,
                            "--mp2-frozen-core",
                        )?)?;
                }
                "--double-hybrid-aux" | "--double-hybrid-freeze-parent"
                | "--double-hybrid-amplitudes" | "--double-hybrid-direct-os"
                | "--double-hybrid-direct-ss" | "--double-hybrid-indirect-os"
                | "--double-hybrid-indirect-ss" => {
                    let flag = args[i].as_str();
                    i += 1;
                    cli.double_hybrid_response.set(flag, value(&args, i, flag)?)?;
                }
                "--double-hybrid-frozen-core" => {
                    i += 1;
                    cli.double_hybrid_frozen_core = Some(
                        behemoth::correlation::frozen_core::FrozenCorePolicy::parse(
                            value(&args, i, "--double-hybrid-frozen-core")?)?);
                }
                "--dft-density" => {
                    i += 1;
                    cli.dft_hf_density = match value(&args, i, "--dft-density")?.to_ascii_lowercase().as_str() {
                        "hf" => true,
                        "self_consistent" | "self-consistent" | "ks" => false,
                        other => bail!("unknown DFT density `{other}`; use hf or self_consistent"),
                    };
                }
                "--dft-temperature" => {
                    i += 1;
                    cli.dft_temperature = Some(value(&args, i, "--dft-temperature")?.parse()?);
                }
                "--dft-cholesky-threshold" => {
                    i += 1;
                    cli.dft_cholesky_threshold = Some(value(&args, i, "--dft-cholesky-threshold")?.parse()?);
                }
                "--dft-omega" | "--dft-tune" | "--dft-omega-min" | "--dft-omega-max"
                | "--dft-omega-tolerance" | "--dft-cation-multiplicity" => {
                    let flag = args[i].clone();
                    i += 1;
                    cli.dft_tuning.parse(&flag, value(&args, i, &flag)?)?;
                }
                "--pccd-aux" => {
                    i += 1;
                    cli.pccd_auxiliary_basis = Some(value(&args, i, "--pccd-aux")?.to_string());
                }
                "--pccd-all-electron" => {
                    cli.pccd.frozen_core_explicit = true;
                    cli.pccd.frozen_core =
                        behemoth::correlation::frozen_core::FrozenCorePolicy::AllElectron
                }
                "--unoslgpt-state" => {
                    i += 1;
                    cli.unoslgpt.state = Some(value(&args, i, "--unoslgpt-state")?.to_string());
                }
                "--unoslgpt-threshold" => {
                    i += 1;
                    let raw = value(&args, i, "--unoslgpt-threshold")?;
                    cli.unoslgpt.threshold = Some(raw.parse().map_err(|_| {
                        anyhow::anyhow!("--unoslgpt-threshold expects a number, got `{raw}`")
                    })?);
                }
                "--unoslgpt-orbitals" => {
                    i += 1;
                    cli.unoslgpt.orbitals = Some(value(&args, i, "--unoslgpt-orbitals")?.to_string());
                }
                "--unoslgpt-virtual" => {
                    i += 1;
                    cli.unoslgpt.virtual_partitioning = Some(value(&args, i, "--unoslgpt-virtual")?.to_string());
                }
                "--unoslgpt-frozen-core" => {
                    i += 1;
                    let raw = value(&args, i, "--unoslgpt-frozen-core")?;
                    cli.unoslgpt.frozen_core = Some(
                        behemoth::correlation::frozen_core::FrozenCorePolicy::parse(raw)?,
                    );
                }
                "--unoslgpt-integrals" => {
                    i += 1;
                    cli.unoslgpt.integrals = Some(value(&args, i, "--unoslgpt-integrals")?.to_string());
                }
                "--unoslgpt-aux" => {
                    i += 1;
                    cli.unoslgpt.auxiliary_basis = Some(value(&args, i, "--unoslgpt-aux")?.to_string());
                }
                "--unoslgpt-cholesky-threshold" => {
                    i += 1;
                    let raw = value(&args, i, "--unoslgpt-cholesky-threshold")?;
                    cli.unoslgpt.cholesky_threshold = Some(raw.parse().map_err(|_| {
                        anyhow::anyhow!("--unoslgpt-cholesky-threshold expects a number, got `{raw}`")
                    })?);
                }
                "--pccd-frozen-core" => {
                    cli.pccd.frozen_core_explicit = true;
                    i += 1;
                    let raw = value(&args, i, "--pccd-frozen-core")?;
                    cli.pccd.frozen_core =
                        behemoth::correlation::frozen_core::FrozenCorePolicy::parse(raw)?;
                }
                flag if flag.starts_with("--eom-") => {
                    i += 1;
                    cli.eom.set(flag, value(&args, i, flag)?)?;
                }
                flag if flag.starts_with("--adc2-") => {
                    i += 1;
                    cli.adc2.set(flag, value(&args, i, flag)?)?;
                }
                flag if flag.starts_with("--cc2-") => {
                    i += 1;
                    cli.cc2.set(flag, value(&args, i, flag)?)?;
                }
                "--ccsd-frozen-core" => {
                    i += 1;
                    cli.ccsd.frozen_core = behemoth::correlation::frozen_core::FrozenCorePolicy::parse(
                        value(&args, i, "--ccsd-frozen-core")?,
                    )?;
                }
                "--ccsd-integrals" => {
                    i += 1;
                    let raw = value(&args, i, "--ccsd-integrals")?;
                    cli.ccsd.integrals = Some(match raw.trim().to_ascii_lowercase().as_str() {
                        "exact" | "conventional" => super::options::CcsdIntegralChoice::Exact,
                        "cholesky" | "cd" => super::options::CcsdIntegralChoice::Cholesky,
                        "ri" | "df" => super::options::CcsdIntegralChoice::Ri,
                        _ => anyhow::bail!("--ccsd-integrals expects exact, cholesky or ri, got `{raw}`"),
                    });
                }
                "--ccsd-ladder" => {
                    i += 1;
                    let raw = value(&args, i, "--ccsd-ladder")?;
                    cli.ccsd.ladder = match raw.trim().to_ascii_lowercase().as_str() {
                        "auto" => behemoth::correlation::ccsd::CcsdLadder::Auto,
                        "stored" | "incore" | "in-core" => behemoth::correlation::ccsd::CcsdLadder::Stored,
                        "direct" => behemoth::correlation::ccsd::CcsdLadder::Direct,
                        _ => anyhow::bail!("--ccsd-ladder expects auto, stored or direct, got `{raw}`"),
                    };
                }
                "--uccsd-reference" => {
                    i += 1;
                    let raw = value(&args, i, "--uccsd-reference")?;
                    cli.ccsd.rohf_reference = match raw.trim().to_ascii_lowercase().as_str() {
                        "uhf" => false,
                        "rohf" => true,
                        _ => anyhow::bail!("--uccsd-reference expects uhf or rohf, got `{raw}`"),
                    };
                }
                "--ccsd-triples" => {
                    i += 1;
                    let raw = value(&args, i, "--ccsd-triples")?;
                    cli.ccsd.triples = match raw.trim().to_ascii_lowercase().as_str() {
                        "auto" => behemoth::correlation::ccsd::CcsdTriples::Auto,
                        "occupied" | "occ" => behemoth::correlation::ccsd::CcsdTriples::Occupied,
                        "virtual" | "virt" => behemoth::correlation::ccsd::CcsdTriples::Virtual,
                        _ => anyhow::bail!("--ccsd-triples expects auto, occupied or virtual, got `{raw}`"),
                    };
                }
                "--ccsd-aux" => {
                    i += 1;
                    cli.ccsd.auxiliary_basis = Some(value(&args, i, "--ccsd-aux")?.to_string());
                }
                "--ccsd-cholesky-threshold" | "--ccsd-max-iterations" | "--ccsd-energy-tolerance"
                | "--ccsd-amplitude-tolerance" => {
                    let flag = args[i].clone();
                    i += 1;
                    let raw = value(&args, i, &flag)?;
                    let number: f64 = raw
                        .parse()
                        .ok()
                        .filter(|x: &f64| x.is_finite() && *x > 0.0)
                        .ok_or_else(|| anyhow::anyhow!("{flag} expects a positive number, got `{raw}`"))?;
                    match flag.as_str() {
                        "--ccsd-cholesky-threshold" => cli.ccsd.cholesky_threshold = number,
                        "--ccsd-max-iterations" => cli.ccsd.max_iterations = Some(number as usize),
                        "--ccsd-energy-tolerance" => cli.ccsd.energy_tolerance = Some(number),
                        _ => cli.ccsd.amplitude_tolerance = Some(number),
                    }
                }
                "--pccd-frozen-virtual" => {
                    i += 1;
                    let raw = value(&args, i, "--pccd-frozen-virtual")?;
                    cli.pccd.frozen_virtual = raw.parse().map_err(|_| {
                        anyhow::anyhow!("--pccd-frozen-virtual expects an integer, got `{raw}`")
                    })?;
                }
                // One flag per stall-detector parameter, named `--scf-stall-`
                // plus the field it sets, so the input keyword, the flag and
                // the struct field are the same word throughout.
                "--scf-stall-rescue-after"
                | "--scf-stall-window"
                | "--scf-stall-endgame-window"
                | "--scf-stall-excursion-minimum"
                | "--scf-stall-divergence-count"
                | "--scf-stall-progress-ratio"
                | "--scf-stall-endgame-threshold"
                | "--scf-stall-plateau-energy-gain"
                | "--scf-stall-plateau-density-factor"
                | "--scf-stall-divergence-swing" => {
                    let flag = args[i].clone();
                    i += 1;
                    let raw = value(&args, i, &flag)?;
                    apply_scf_stall_override(&mut cli.scf_stall, &flag, raw)?;
                }
                "--minus-1electron-guess" => cli.minus_1electron_guess = true,
                "--minus-1electron-guess-basis" => {
                    i += 1;
                    cli.minus_1electron_guess_basis =
                        Some(value(&args, i, "--minus-1electron-guess-basis")?.to_string());
                }
                "--energy" => cli.energy = true,
                "--adiabatic" => { cli.adiabatic.get_or_insert_with(Default::default); }
                "--adiabatic-root" | "--adiabatic-roots" | "--adiabatic-ground"
                | "--adiabatic-follow" | "--adiabatic-max-cycles" | "--adiabatic-excited-guess" => {
                    let flag=args[i].clone();
                    i+=1;
                    cli.adiabatic.get_or_insert_with(Default::default).set(&flag,value(&args,i,&flag)?)?;
                }
                "--opt" => cli.opt = true,
                "--conformer-search" | "--conf-search" => cli.conformer_search = true,
                "--scan" => cli.scan = true,
                "--scan-coordinate" | "--scan-type" => {
                    i += 1;
                    cli.scan_coordinate = Some(parse_scan_coordinate(value(
                        &args,
                        i,
                        "--scan-coordinate",
                    )?)?);
                }
                "--counterpoise" | "--cp" => {
                    i += 1;
                    let fragments = behemoth::workflows::counterpoise::parse_fragments(value(&args, i, "--counterpoise")?)?;
                    counterpoise_request(&mut cli).fragments = fragments;
                }
                "--counterpoise-charges" => {
                    i += 1;
                    let charges = behemoth::workflows::counterpoise::parse_integer_list(value(&args, i, "--counterpoise-charges")?, "charges")?;
                    counterpoise_request(&mut cli).charges = Some(charges);
                }
                "--counterpoise-multiplicities" => {
                    i += 1;
                    let multiplicities = behemoth::workflows::counterpoise::parse_integer_list(
                        value(&args, i, "--counterpoise-multiplicities")?,
                        "multiplicities",
                    )?;
                    counterpoise_request(&mut cli).multiplicities = Some(multiplicities);
                }
                "--scan-atoms" => {
                    i += 1;
                    cli.scan_atoms = Some(value(&args, i, "--scan-atoms")?.to_string());
                }
                "--scan-start" => {
                    i += 1;
                    cli.scan_start = Some(value(&args, i, "--scan-start")?.parse()?);
                }
                "--scan-end" => {
                    i += 1;
                    cli.scan_end = Some(value(&args, i, "--scan-end")?.parse()?);
                }
                "--scan-points" => {
                    // A count (evenly spaced from start to end) or the list of the scan values.
                    i += 1;
                    let text = value(&args, i, "--scan-points")?;
                    match text.trim().parse::<usize>() {
                        Ok(count) => cli.scan_points = count,
                        Err(_) => {
                            let values = text
                                .split(|c: char| c == ',' || c.is_whitespace())
                                .filter(|item| !item.is_empty())
                                .map(|item| item.parse::<f64>().map_err(|_| anyhow::anyhow!("--scan-points: `{item}` is not a number")))
                                .collect::<Result<Vec<f64>>>()?;
                            cli.scan_points = values.len();
                            cli.scan_values = Some(values);
                        }
                    }
                }
                "--scan-mode" => {
                    i += 1;
                    cli.scan_mode = parse_scan_mode(value(&args, i, "--scan-mode")?)?;
                }
                "--scan-max-cycles" => {
                    i += 1; cli.scan_controls.max_cycles = value(&args, i, "--scan-max-cycles")?.parse()?;
                }
                "--scan-move-fragment" => {
                    i += 1; cli.scan_controls.move_fragment = super::scan_controls::parse_bool(value(&args, i, "--scan-move-fragment")?)?;
                }
                "--scan-bond-motion" => {
                    i += 1; cli.scan_controls.bond_motion = super::scan_controls::parse_bond_motion(value(&args, i, "--scan-bond-motion")?)?;
                }
                "--scan-stop-on-failure" => {
                    i += 1; cli.scan_controls.stop_on_failure = super::scan_controls::parse_bool(value(&args, i, "--scan-stop-on-failure")?)?;
                }
                "--scan-constraints" | "--scan-constraint" => {
                    i += 1; cli.scan_controls.fixed.extend(super::scan_controls::parse_fixed(value(&args, i, "--scan-constraints")?)?);
                }
                "--opt-coord" => {
                    i += 1;
                    cli.opt_coord = parse_optimization_coordinate(value(&args, i, "--opt-coord")?)?;
                }
                "--opt-ts" => cli.opt_ts = true,
                "--opt-irc" => cli.opt_irc = true,
                flag if flag.starts_with("--crossing-") => {
                    let flag=args[i].clone();
                    i+=1;
                    cli.bse_crossing.get_or_insert_with(Default::default).set(&flag,value(&args,i,&flag)?)?;
                }
                "--mecp" | "--opt-mecp" | "--opt-spincrossing" => cli.opt_spincrossing = true,
                "--emission" => cli.emission = true,
                "--emission-skip-zero-point" | "--emission-skip-frequencies" => cli.emission_skip_zero_point = true,
                "--emission-hessian-step" => {
                    i += 1;
                    cli.emission_hessian_step =
                        value(&args, i, "--emission-hessian-step")?.parse()?;
                }
                "--emission-resolution" => {
                    i += 1;
                    cli.emission_resolution_cm1 =
                        value(&args, i, "--emission-resolution")?.parse()?;
                }
                "--emission-quanta" => {
                    i += 1;
                    cli.emission_quanta = value(&args, i, "--emission-quanta")?.parse()?;
                }
                "--opt-meci" | "--meci" => cli.opt_meci = true,
                "--meci-lower" => {
                    i += 1;
                    cli.meci_lower = value(&args, i, "--meci-lower")?.parse()?;
                }
                "--meci-upper" => {
                    i += 1;
                    cli.meci_upper = value(&args, i, "--meci-upper")?.parse()?;
                }
                "--meci-gap" => {
                    i += 1;
                    cli.meci_gap_tolerance = value(&args, i, "--meci-gap")?.parse()?;
                }
                "--opt-poorsmans-neb" | "--opt-poormans-neb" => cli.opt_poormans_neb = true,
                "--rda" => cli.rda = true,
                "--opt-ts-with-rda" => cli.opt_ts_with_rda = true,
                "--neb-images" | "--opt-neb-images" | "--poormans-neb-images" => {
                    i += 1;
                    cli.opt_neb_images = value(&args, i, "--neb-images")?.parse()?;
                }
                "--neb-maxiter" | "--poormans-neb-maxiter" => {
                    i += 1;
                    cli.opt_neb_maxiter = value(&args, i, "--neb-maxiter")?.parse()?;
                }
                "--irc-steps" | "--opt-irc-steps" | "--irc-images" => {
                    i += 1;
                    cli.irc_steps = value(&args, i, "--irc-steps")?.parse()?;
                }
                "--index-base" => {
                    i += 1;
                    cli.index_base = value(&args, i, "--index-base")?.parse()?;
                }
                "--reaction-bond" => {
                    i += 1;
                    cli.reaction_bond_specs
                        .push(value(&args, i, "--reaction-bond")?.to_string());
                }
                "--reaction-angle" => {
                    i += 1;
                    cli.reaction_angle_specs
                        .push(value(&args, i, "--reaction-angle")?.to_string());
                }
                "--reaction-dihedral" => {
                    i += 1;
                    cli.reaction_dihedral_specs
                        .push(value(&args, i, "--reaction-dihedral")?.to_string());
                }
                "--reaction-coordinate" => {
                    i += 1;
                    cli.reaction_coordinate_specs
                        .push(value(&args, i, "--reaction-coordinate")?.to_string());
                }
                "--reaction-transfer" => {
                    i += 1;
                    cli.reaction_transfer_spec =
                        Some(value(&args, i, "--reaction-transfer")?.to_string());
                }
                "--extra-bond" => {
                    i += 1;
                    cli.extra_bond_specs
                        .push(value(&args, i, "--extra-bond")?.to_string());
                }
                "--extra-angle" => {
                    i += 1;
                    cli.extra_angle_specs
                        .push(value(&args, i, "--extra-angle")?.to_string());
                }
                "--extra-dihedral" => {
                    i += 1;
                    cli.extra_dihedral_specs
                        .push(value(&args, i, "--extra-dihedral")?.to_string());
                }
                "--opt-energy-tol" | "--opt-max-step" | "--opt-rms-step" | "--opt-max-gradient" | "--opt-rms-gradient" => {
                    let flag=args[i].clone();
                    i += 1;
                    cli.optimization_tolerances.set(&flag, value(&args, i, &flag)?)?;
                }
                "--ts-max-cycles" => {
                    i += 1;
                    cli.ts_max_cycles = value(&args, i, "--ts-max-cycles")?.parse()?;
                    anyhow::ensure!(cli.ts_max_cycles > 0, "--ts-max-cycles must be positive");
                }
                "--ts-initial-hessian" => {
                    i += 1;
                    cli.ts_initial_hessian =
                        parse_ts_initial_hessian(value(&args, i, "--ts-initial-hessian")?)?;
                }
                "--ts-mode-tracking" => {
                    i += 1;
                    cli.ts_mode_tracking =
                        parse_ts_mode_tracking(value(&args, i, "--ts-mode-tracking")?)?;
                }
                "--ts-model-negative-curvature" => {
                    i += 1;
                    cli.ts_model_negative_curvature =
                        value(&args, i, "--ts-model-negative-curvature")?.parse()?;
                }
                "--ts-hessian-recalc-interval" => {
                    i += 1;
                    cli.ts_hessian_recalc_interval =
                        value(&args, i, "--ts-hessian-recalc-interval")?.parse()?;
                }
                "--ts-trust-radius" => {
                    i += 1;
                    cli.ts_trust_radius = Some(value(&args, i, "--ts-trust-radius")?.parse()?);
                }
                "--ts-trust-radius-min" => {
                    i += 1;
                    cli.ts_trust_radius_min = value(&args, i, "--ts-trust-radius-min")?.parse()?;
                }
                "--ts-trust-radius-max" => {
                    i += 1;
                    cli.ts_trust_radius_max =
                        Some(value(&args, i, "--ts-trust-radius-max")?.parse()?);
                }
                "--ts-max-rejected-steps" => {
                    i += 1;
                    cli.ts_max_rejected_steps =
                        value(&args, i, "--ts-max-rejected-steps")?.parse()?;
                }
                "--ts-no-eckart" => cli.ts_project_eckart = false,
                "--ts-eckart" => cli.ts_project_eckart = true,
                "--gradient" => cli.gradient = true,
                "--point-charges" | "--pointcharges" | "--embedding-point-charges" => {
                    i += 1;
                    cli.point_charge_file =
                        Some(PathBuf::from(value(&args, i, "--point-charges")?));
                }
                "--pcgrad" | "--point-charge-gradient" => {
                    i += 1;
                    cli.point_charge_pcgrad = Some(PathBuf::from(value(&args, i, "--pcgrad")?));
                }
                "--engrad" => {
                    cli.engrad = true;
                    cli.gradient = true;
                }
                "--embedding" => cli.embedding_requested = true,
                "--hessian" => cli.hessian = true,
                "--numhessian" | "--num-hessian" => {
                    cli.hessian = true;
                    numerical_hessian = true;
                }
                "--freq" => cli.freq = true,
                "--save-modes" => {
                    i += 1;
                    cli.save_modes = Some(PathBuf::from(value(&args, i, "--save-modes")?));
                }
                "--numfreq" | "--num-freq" => {
                    // Frequencies need a Hessian internally. Matrix output
                    // is a separate job, just as it is for ordinary Freq.
                    cli.freq = true;
                    numerical_hessian = true;
                }
                "--population" => cli.population = true,
                "--natorb" => cli.natural_orbitals = true,
                "--wf2molden" => cli.wf2molden = true,
                "--electric_properties" => cli.electric_properties = true,
                "--casci" => cli.casci = true,
                "--casci-ri" => cli.casci_integrals = CasciIntegralChoice::Ri,
                "--casci-electrons" => {
                    i += 1;
                    cli.casci_electrons = Some(value(&args, i, "--casci-electrons")?.parse()?);
                }
                "--casci-orbitals" => {
                    i += 1;
                    cli.casci_orbitals = Some(value(&args, i, "--casci-orbitals")?.parse()?);
                }
                "--apsg" | "--xtb-apsg" => cli.apsg = true,
                "--rpa" | "--xtb-rpa" => cli.rpa = true,
                "--tda" | "--xtb-tda" => cli.tda = true,
                "--stda" => cli.stda = true,
                "--stddft" | "--std-dft" => cli.stddft = true,
                "--stda-chemical-labels" => cli.stda_chemical_labels = true,
                "--stda-roots" | "--stddft-roots" => {
                    i += 1;
                    cli.stda_roots = value(&args, i, "--stda-roots/--stddft-roots")?.parse()?;
                    cli.stda_roots_explicit = true;
                }
                "--stddft-damping" => {
                    i += 1;
                    cli.stddft_damping =
                        Some(parse_stddft_damping(value(&args, i, "--stddft-damping")?)?);
                }
                "--stddft-yj" => {
                    i += 1;
                    cli.stddft_y_j = Some(value(&args, i, "--stddft-yj")?.parse()?);
                }
                "--stddft-yk" => {
                    i += 1;
                    cli.stddft_y_k = Some(value(&args, i, "--stddft-yk")?.parse()?);
                }
                "--stddft-emax" => {
                    i += 1;
                    cli.stddft_emax_ev = Some(value(&args, i, "--stddft-emax")?.parse()?);
                }
                "--stda-orbitals" => {
                    i += 1;
                    cli.stda_orbitals =
                        parse_stda_orbital_source(value(&args, i, "--stda-orbitals")?)?;
                    cli.stda_orbitals_explicit = true;
                }
                "--xtb4stda-executable" => {
                    i += 1;
                    cli.xtb4stda_executable =
                        Some(PathBuf::from(value(&args, i, "--xtb4stda-executable")?));
                }
                "--moldyn" => {
                    if args.get(i + 1).is_some_and(|arg| !arg.starts_with("--")) {
                        i += 1;
                        cli.moldyn = Some(parse_md_ensemble(value(&args, i, "--moldyn")?)?);
                    } else {
                        cli.moldyn = Some(MdEnsemble::Nve);
                    }
                }
                "--timestep_fs" => {
                    i += 1;
                    cli.timestep_fs = value(&args, i, "--timestep_fs")?.parse()?;
                }
                "--md-print-interval" | "--md_print_interval" => {
                    i += 1;
                    cli.md_print_interval = value(&args, i, "--md-print-interval")?.parse()?;
                    if cli.md_print_interval == 0 {
                        bail!("--md-print-interval must be at least 1");
                    }
                }
                "--trajectory-interval" | "--trajectory_interval" | "--frame-interval" => {
                    i += 1;
                    cli.trajectory_interval = value(&args, i, "--trajectory-interval")?.parse()?;
                    if cli.trajectory_interval == 0 {
                        bail!("--trajectory-interval must be at least 1");
                    }
                }
                "--md-grid-freeze" => {
                    i += 1;
                    cli.md_grid_freeze = match value(&args, i, "--md-grid-freeze")?.trim().to_ascii_lowercase().as_str() {
                        "on" | "true" | "yes" => true,
                        "off" | "false" | "no" => false,
                        other => bail!("grid_freeze must be on or off, got `{other}`"),
                    };
                }
                "--md-tddft-guess" => {
                    i += 1;
                    cli.md_tddft_guess = match value(&args, i, "--md-tddft-guess")?.trim().to_ascii_lowercase().as_str() {
                        "qtr" | "extrapolate" | "extrapolated" | "on" | "true" => true,
                        "none" | "off" | "false" | "default" | "unit" => false,
                        other => bail!("tddft_guess must be qtr or none, got `{other}`"),
                    };
                }
                "--md-scf-guess" => {
                    i += 1;
                    let specification = value(&args, i, "--md-scf-guess")?;
                    (cli.md_scf_guess_target, cli.md_scf_guess) =
                        behemoth::moldyn::scf_guess::parse_specification(
                            &specification,
                            cli.md_scf_guess_target,
                        )?;
                }
                "--maxstep" => {
                    i += 1;
                    cli.maxstep = value(&args, i, "--maxstep")?.parse()?;
                }
                "--integrator" => {
                    i += 1;
                    cli.integrator = parse_md_integrator(value(&args, i, "--integrator")?)?;
                }
                "--xtb-md-initial-guess" => {
                    i += 1;
                    cli.xtb_md_initial_guess = Some(parse_xtb_md_initial_guess_strategy(value(
                        &args,
                        i,
                        "--xtb-md-initial-guess",
                    )?)?);
                }
                "--xtb-md-scf-diagnostics" => cli.xtb_md_scf_diagnostics = true,
                "--xtb-md-guess-linear-alpha" => {
                    i += 1;
                    cli.xtb_md_guess_linear_alpha =
                        value(&args, i, "--xtb-md-guess-linear-alpha")?.parse()?;
                }
                "--xtb-md-guess-quadratic-alpha1" => {
                    i += 1;
                    cli.xtb_md_guess_quadratic_alpha1 =
                        value(&args, i, "--xtb-md-guess-quadratic-alpha1")?.parse()?;
                }
                "--xtb-md-guess-quadratic-alpha2" => {
                    i += 1;
                    cli.xtb_md_guess_quadratic_alpha2 =
                        value(&args, i, "--xtb-md-guess-quadratic-alpha2")?.parse()?;
                }
                "--xtb-md-guess-max-charge-step" => {
                    i += 1;
                    cli.xtb_md_guess_max_charge_step =
                        value(&args, i, "--xtb-md-guess-max-charge-step")?.parse()?;
                }
                "--xtb-md-guess-slow-factor" => {
                    i += 1;
                    cli.xtb_md_guess_slow_factor =
                        value(&args, i, "--xtb-md-guess-slow-factor")?.parse()?;
                }
                "--xtb-md-guess-slow-margin" => {
                    i += 1;
                    cli.xtb_md_guess_slow_margin =
                        value(&args, i, "--xtb-md-guess-slow-margin")?.parse()?;
                }
                "--xtb-md-guess-min-slow-iterations" => {
                    i += 1;
                    cli.xtb_md_guess_min_slow_iterations =
                        value(&args, i, "--xtb-md-guess-min-slow-iterations")?.parse()?;
                }
                "--xtb-md-guess-aux-omega-dt" => {
                    i += 1;
                    cli.xtb_md_guess_aux_omega_dt =
                        value(&args, i, "--xtb-md-guess-aux-omega-dt")?.parse()?;
                }
                "--xtb-md-guess-aux-damping" => {
                    i += 1;
                    cli.xtb_md_guess_aux_damping =
                        value(&args, i, "--xtb-md-guess-aux-damping")?.parse()?;
                }
                "--NVT_temp" => {
                    i += 1;
                    cli.nvt_temp = value(&args, i, "--NVT_temp")?.parse()?;
                }
                "--init_temp" => {
                    i += 1;
                    cli.init_temp = Some(value(&args, i, "--init_temp")?.parse()?);
                }
                "--NVT_thermostat" => {
                    i += 1;
                    cli.nvt_thermostat = parse_md_thermostat(value(&args, i, "--NVT_thermostat")?)?;
                }
                "--NVT_termostat_parameter" => {
                    i += 1;
                    cli.nvt_thermostat_parameter =
                        value(&args, i, "--NVT_termostat_parameter")?.parse()?;
                }
                "--apsg_max_migration_sweeps" => {
                    i += 1;
                    cli.apsg_max_migration_sweeps =
                        value(&args, i, "--apsg_max_migration_sweeps")?.parse()?;
                }
                "--apsg_max_subspace_size" => {
                    i += 1;
                    cli.apsg_max_subspace_size =
                        value(&args, i, "--apsg_max_subspace_size")?.parse()?;
                }
                "--apsg_migration_threshold" => {
                    i += 1;
                    cli.apsg_migration_threshold =
                        value(&args, i, "--apsg_migration_threshold")?.parse()?;
                }
                "--apsg_localize" => {
                    i += 1;
                    cli.apsg_localize = parse_localization(value(&args, i, "--apsg_localize")?)?;
                }
                "--rpa_active_energy_window_ev" => {
                    i += 1;
                    cli.rpa_active_energy_window_ev =
                        value(&args, i, "--rpa_active_energy_window_ev")?.parse()?;
                }
                "--rpa-gscal" => {
                    i += 1;
                    cli.rpa_response_kernel_scale = value(&args, i, "--rpa-gscal")?.parse()?;
                }
                "--rpa-atomic-hardness" => {
                    i += 1;
                    cli.rpa_atomic_hardness_source = parse_rpa_atomic_hardness_source(value(
                        &args,
                        i,
                        "--rpa-atomic-hardness",
                    )?)?;
                }
                "--rpa-kernel" => {
                    i += 1;
                    cli.rpa_kernel_model =
                        parse_rpa_kernel_model(value(&args, i, "--rpa-kernel")?)?;
                }
                "--rpa-stability-threshold" => {
                    i += 1;
                    cli.rpa_stability_threshold =
                        value(&args, i, "--rpa-stability-threshold")?.parse()?;
                }
                "--rpa-multipole-kernel" => cli.rpa_multipole_kernel = true,
                "--rpa-multipole-lmax" => {
                    i += 1;
                    cli.rpa_multipole_lmax = value(&args, i, "--rpa-multipole-lmax")?.parse()?;
                }
                "--rpa-multipole-lambda-dipole" => {
                    i += 1;
                    cli.rpa_multipole_lambda_dipole =
                        value(&args, i, "--rpa-multipole-lambda-dipole")?.parse()?;
                }
                "--rpa-multipole-lambda-quadrupole" => {
                    i += 1;
                    cli.rpa_multipole_lambda_quadrupole =
                        value(&args, i, "--rpa-multipole-lambda-quadrupole")?.parse()?;
                }
                "--rpa-multipole-exchange-eta" => {
                    i += 1;
                    cli.rpa_multipole_exchange_eta =
                        value(&args, i, "--rpa-multipole-exchange-eta")?.parse()?;
                }
                "--rpa-multipole-exchange-alpha" => {
                    i += 1;
                    cli.rpa_multipole_exchange_alpha =
                        value(&args, i, "--rpa-multipole-exchange-alpha")?.parse()?;
                }
                "--localize" => {
                    i += 1;
                    cli.localize = Some(parse_localization(value(&args, i, "--localize")?)?);
                }
                "--field" => {
                    i += 1;
                    cli.field = value(&args, i, "--field")?.parse()?;
                }
                "--electric-field" => {
                    i += 1;
                    cli.electric_field = parse_electric_field(value(&args, i, "--electric-field")?)?;
                }
                "--finite-field-polarizability" => cli.finite_field_polarizability = true,
                "--finite-field-dipole" => cli.finite_field_dipole = true,
                other => {
                    if !cli.exact_response.parse_argument(&args, &mut i)?
                        && !cli.gw.parse_argument(&args, &mut i)?
                        && !cli.casscf.parse_argument(&args, &mut i)?
                        && !cli.qmmm.parse_argument(&args, &mut i)?
                        && !cli.solvation.parse_argument(&args, &mut i)?
                    {
                        bail!("unknown argument `{other}`; use --help for usage");
                    }
                }
            }
            i += 1;
        }
        // @eom has its own convergence and active-space settings. Do not
        // discard even an explicitly supplied default from another block.
        if matches!(cli.method, MethodChoice::EomCcsd | MethodChoice::RiEomCcsd | MethodChoice::EomCcsdStar) {
            if let Some(flag) = args.iter().find(|arg| {
                ["--ccsd-", "--uccsd-", "--mp2-", "--pccd-"]
                    .iter()
                    .any(|prefix| arg.starts_with(prefix))
            }) {
                bail!("setting {flag} does not apply to EOM-CCSD. Use @eom for this calculation");
            }
        }
        // Emission needs a selected TDDFT state even when the method
        // line names only the functional. The optical driver chooses the
        // Hessian on each surface after both optimizations.
        if cli.emission {
            cli.exact_response.enabled = true;
        }
        if cli.opt_meci && !cli.gw.bse { cli.exact_response.enabled = true; }
        super::gw_geometry::crossing::configure(&mut cli, &args)?;
        super::adiabatic::configure(&mut cli, &args)?;
        // NumHessian and NumFreq request differences of gradients. An explicit
        // coloured stencil is still numerical. Otherwise use every Cartesian
        // column, also when the input template specifies hessian_method=auto.
        if numerical_hessian && cli.hessian_method == HessianMethod::Auto {
            cli.hessian_method = HessianMethod::Full;
        }

        if !cli.spin_explicit {
            cli.spin = if cli.multiplicity == 1 {
                SpinPol::Rhf
            } else {
                SpinPol::Rohf
            };
        }

        let is_kohn_sham = matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks);
        let needs_functional = is_kohn_sham || matches!(cli.method, MethodChoice::Roks | MethodChoice::LowspinRoks);
        if needs_functional
            && cli
                .functional
                .as_deref()
                .is_none_or(|name| name.trim().is_empty())
        {
            bail!(
                "--method {} requires --functional <name>",
                cli.method.name()
            );
        }
        if !needs_functional && cli.functional.is_some() {
            bail!("--functional is only valid with --method rks, --method uks, --method roks, or --method lowspin-roks");
        }
        if !is_kohn_sham && (cli.dispersion.is_some() || cli.gcp.is_some() || cli.d3_atm) {
            bail!("--dispersion, --d3-atm, and --gcp are currently wired for RKS/UKS only");
        }
        if cli.d3_atm && cli.dispersion.is_none() {
            bail!("--d3-atm requires --dispersion with a D3 damping model");
        }
        if cli.method == MethodChoice::Rks && cli.multiplicity != 1 {
            bail!(
                "--method rks requires --multi 1; use --method uks --functional {} for an open-shell system",
                cli.functional.as_deref().unwrap_or("<name>")
            );
        }
        if matches!(
            cli.method,
            MethodChoice::LowspinRoks | MethodChoice::LowspinRohf
        ) {
            if cli.multiplicity != 3 {
                bail!(
                    "--method {} currently supports only the two-open-orbital singlet, whose \
                     reference is a triplet; pass --multi 3",
                    cli.method.name()
                );
            }
            validate_lowspin_roks_overrides(&cli.roks)?;
        }
        if cli.max_memory_mb == Some(0) {
            bail!("--memory must be at least 1 MiB");
        }
        if cli.nproc == Some(0) {
            bail!("--nproc must be at least 1");
        }

        if cli.uses_endpoint_geometries() {
            if cli.xyz_reactant_path.is_none() || cli.xyz_product_path.is_none() {
                bail!(
                    "{} requires --xyz_reactant reactant.xyz and --xyz_product product.xyz",
                    cli.optimizer_task_label()
                );
            }
            if !cli.xyz_path.as_os_str().is_empty() {
                bail!(
                    "{} uses --xyz_reactant/--xyz_product instead of --xyz",
                    cli.optimizer_task_label()
                );
            }
        } else if cli.xyz_path.as_os_str().is_empty() {
            bail!("missing XYZ file; pass --xyz file.xyz");
        }
        if cli.index_base != 0 && cli.index_base != 1 {
            bail!("--index-base must be 0 or 1");
        }
        if cli.opt_neb_images < 3 {
            bail!("--neb-images must be at least 3, including endpoint images");
        }
        if cli.opt_neb_maxiter == 0 {
            bail!("--neb-maxiter must be at least 1");
        }
        if cli.irc_steps == 0 {
            bail!("--irc-steps must be at least 1");
        }
        if cli.counterpoise.as_ref().is_some_and(|request| request.fragments.is_empty()) {
            bail!("--counterpoise-charges and --counterpoise-multiplicities need --counterpoise \"[1-3] [4-6]\"");
        }
        if cli.scan {
            let coordinate = cli.scan_coordinate.ok_or_else(|| {
                anyhow::anyhow!("--scan requires --scan-coordinate bond|angle|dihedral")
            })?;
            if cli.scan_atoms.as_deref().is_none_or(str::is_empty) {
                bail!("--scan requires --scan-atoms with comma-separated atom indices");
            }
            if let Some(values) = &cli.scan_values {
                if cli.scan_start.is_some() || cli.scan_end.is_some() {
                    bail!("`@scan points` as a list sets the scan values itself; drop `start` and `end`");
                }
                if values.len() < 2 {
                    bail!("`@scan points` as a list needs at least two values");
                }
                for &target in values {
                    coordinate.validate_value(target)?;
                }
                cli.scan_start = values.first().copied();
                cli.scan_end = values.last().copied();
            }
            let start = cli
                .scan_start
                .ok_or_else(|| anyhow::anyhow!("--scan requires --scan-start"))?;
            let end = cli
                .scan_end
                .ok_or_else(|| anyhow::anyhow!("--scan requires --scan-end"))?;
            if !start.is_finite() || !end.is_finite() {
                bail!("scan start/end values must be finite");
            }
            if cli.scan_points < 2 {
                bail!("--scan-points must be at least 2");
            }
            super::scan_controls::validate(&cli, coordinate)?;
        }
        if cli.scf_energy_threshold <= 0.0 {
            bail!("--scf-ethresh must be positive");
        }
        if cli.scf_charge_threshold <= 0.0 {
            bail!("--scf-qconv must be positive");
        }
        if !(0.0..=1.0).contains(&cli.scf_damping) {
            bail!("--scf-damping must be between 0 and 1");
        }
        if !(0.0..=1.0).contains(&cli.scf_emergency_damping) {
            bail!("--scf-emergency-damping must be between 0 and 1");
        }
        if !cli.scf_level_shift.is_finite() || cli.scf_level_shift < 0.0 {
            bail!("--scf-level-shift must be finite and non-negative");
        }
        if cli.scf_diis_max == 0 {
            bail!("--scf-diis-max must be at least 1");
        }
        if cli.ab_initio_scf.max_iterations == Some(0) {
            bail!("--scf-maxiter must be at least 1");
        }
        if !cli.elec_temp.is_finite() || cli.elec_temp < 0.0 {
            bail!("--elec-temp must be finite and non-negative");
        }
        if cli.stda && cli.method == MethodChoice::Tasi && !cli.stda_orbitals_explicit {
            cli.stda_orbitals = StddftOrbitalSource::Tasi;
        }
        embedding::validate(&cli)?;
        if cli.kalman_diis.is_some() {
            if cli.method != MethodChoice::Hf || cli.multiplicity != 1
                || cli.spin != SpinPol::Rhf || cli.nao.species_dir.is_some() {
                bail!("--scf-kalman currently supports Gaussian closed-shell RHF only");
            }
            if cli.ab_initio_scf.mixer == Some(ScfMixer::Broyden)
                || cli.ab_initio_scf.density_damping.unwrap_or(0.0) != 0.0
                || cli.ab_initio_scf.level_shift.unwrap_or(0.0) != 0.0 {
                bail!("--scf-kalman requires DIIS, zero density damping and zero level shift");
            }
        }
        // The spectra stage of the QM/MM workflow is a response calculation on
        // every selected frame; unless the user chose the coupled equations it
        // runs TDA with the Davidson solver, and on an RI-JK reference it takes
        // fitted integrals. Setting this before validation lets the ordinary
        // response checks apply to it unchanged.
        if cli.qmmm.task == Some(qmmm::QmmmTask::Spectra) {
            if !cli.exact_response.enabled {
                cli.exact_response.enabled = true;
                cli.exact_response.tda = true;
                cli.exact_response.options.solver = behemoth::hamiltonian::tddft::ExactResponseSolver::Davidson;
            }
            if cli.two_electron == TwoElectronChoice::Rijk {
                cli.exact_response.enable_fitted();
            }
        }
        Ok(cli)
    }

    /// Check the *complete* request with a concrete J/K and response model.
    /// In particular the RI and four-centre candidates use identical validators.
    pub(super) fn validate_backend(&self) -> Result<()> {
        let cli = self;
        reject_incompatible_requests(cli)?;
        eri_engine::validate(cli)?;
        direct_scf::validate(cli)?;
        nao::validate(cli)?;
        let request = cli.calculation_request();
        if cli.two_electron == TwoElectronChoice::Rijk
            && cli.ccsd.integrals == Some(super::CcsdIntegralChoice::Exact)
            && !cli.is_energy_only()
        {
            bail!("RI-JK with conventional CC integrals supports single-point energies only");
        }
        let resolved = cli.resolved_capabilities();
        if let Some(error) = resolved.backend_error.as_deref() {
            bail!(
                "--two-electron {} is incompatible with --method {}: {error}",
                cli.two_electron,
                cli.method
            );
        }
        if cli.needs_analytic_gradient() && !resolved.capabilities.analytic_gradient {
            bail!(
                "--method {} with --two-electron {} has no analytic nuclear gradient, so it cannot run the requested gradient-dependent task",
                cli.method,
                cli.two_electron
            );
        }
        if cli.two_electron == TwoElectronChoice::Rijk
            && !resolved.unsupported_tasks(&request).is_empty() {
            bail!("RI-JK supports gradients and Hessians/frequencies for eligible HF and KS references. See --help hf or --help dft for supported workflows.");
        }
        Ok(())
    }

    /// Energy-only fitted references must never dispatch a derivative,
    /// response or property driver that assumes an exact SCF Hamiltonian.
    pub(crate) fn is_energy_only(&self) -> bool {
        self.calculation_request().tasks.iter().all(|&task| task == CalculationTask::Energy)
    }

    /// Translate frontend flags into the CLI-independent scientific request.
    pub(crate) fn calculation_request(&self) -> CalculationRequest {
        let mut request = CalculationRequest::new(self.method);
        request.two_electron = self.two_electron;
        request.charge = self.charge;
        request.multiplicity = self.multiplicity;
        request.functional = self.functional.clone();

        for (enabled, task) in [
            (self.energy, CalculationTask::Energy),
            (self.gradient, CalculationTask::Gradient),
            (self.hessian, CalculationTask::Hessian),
            (self.freq, CalculationTask::Frequencies),
            (self.opt, CalculationTask::MinimumOptimization),
            (self.conformer_search, CalculationTask::ConformerSearch),
            (self.scan, CalculationTask::Scan),
            (self.opt_ts, CalculationTask::TransitionState),
            (self.opt_irc, CalculationTask::Irc),
            (self.opt_spincrossing, CalculationTask::SpinCrossing),
            (
                self.opt_poormans_neb || self.rda || self.opt_ts_with_rda,
                CalculationTask::ReactionPath,
            ),
            (self.moldyn.is_some(), CalculationTask::MolecularDynamics),
            (self.population, CalculationTask::PopulationAnalysis),
            (self.localize.is_some(), CalculationTask::Localization),
            (self.natural_orbitals, CalculationTask::NaturalOrbitals),
            (self.wf2molden, CalculationTask::WriteMolden),
            (
                self.electric_properties,
                CalculationTask::ElectricProperties,
            ),
            (self.finite_field_dipole, CalculationTask::FiniteFieldDipole),
            (
                self.finite_field_polarizability,
                CalculationTask::FiniteFieldPolarizability,
            ),
            (self.apsg, CalculationTask::Apsg),
            (self.rpa, CalculationTask::Rpa),
            (self.tda, CalculationTask::Tda),
        ] {
            if enabled {
                request.add_task(task);
            }
        }
        request
    }

    /// Whether a task of this request needs the analytic nuclear gradient. A
    /// rigid scan needs energies only: without an analytic surface the scan
    /// driver runs the single-point calculation at every point.
    pub(crate) fn needs_analytic_gradient(&self) -> bool {
        let mut request = self.calculation_request();
        if self.scan_mode == ScanModeChoice::Rigid {
            request.tasks.retain(|&task| task != CalculationTask::Scan);
        }
        request.requires_analytic_gradient()
    }

    pub(crate) fn resolved_capabilities(&self) -> behemoth::driver::ResolvedCapabilities {
        resolve_capabilities(&self.calculation_request())
    }
    pub(crate) fn has_new_optimizer_task(&self) -> bool {
        self.opt_ts
            || self.opt_irc
            || self.opt_spincrossing
            || self.opt_poormans_neb
            || self.rda
            || self.opt_ts_with_rda
    }

    pub(crate) fn uses_endpoint_geometries(&self) -> bool {
        self.opt_poormans_neb || self.rda || self.opt_ts_with_rda
    }

    pub(crate) fn optimizer_task_label(&self) -> &'static str {
        if self.rda {
            "--rda"
        } else if self.conformer_search {
            "--conformer-search"
        } else if self.opt_ts_with_rda {
            "--opt-ts-with-rda"
        } else if self.opt_poormans_neb {
            "--opt-poormans-neb"
        } else if self.opt_ts {
            "--opt-ts"
        } else if self.opt_irc {
            "--opt-irc"
        } else if self.opt_spincrossing {
            "--opt-spincrossing"
        } else {
            "--opt"
        }
    }
}

/// `Fx, Fy, Fz` in atomic units, with or without brackets.
fn parse_electric_field(text: &str) -> Result<[f64; 3]> {
    let components: Vec<f64> = text
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|token| !token.is_empty())
        .map(|token| token.parse::<f64>().map_err(|_| anyhow::anyhow!("invalid electric_field component `{token}`")))
        .collect::<Result<_>>()?;
    match components[..] {
        [x, y, z] if components.iter().all(|f| f.is_finite()) => Ok([x, y, z]),
        _ => bail!("electric_field needs three finite components Fx, Fy, Fz in atomic units, got `{text}`"),
    }
}

/// The counterpoise request being filled by `--counterpoise*` flags.
fn counterpoise_request(cli: &mut Cli) -> &mut behemoth::workflows::counterpoise::CounterpoiseRequest {
    cli.counterpoise.get_or_insert_with(|| behemoth::workflows::counterpoise::CounterpoiseRequest {
        fragments: Vec::new(),
        charges: None,
        multiplicities: None,
    })
}

#[cfg(test)]
mod ts_control_tests {
    use super::*;
    #[test]
    fn ts_step_limit_is_parsed_and_zero_is_rejected() {
        let args = |n: &str| ["--xyz", "guess.xyz", "--method", "xtb", "--opt-ts", "--ts-max-cycles", n].into_iter().map(str::to_owned).collect();
        assert_eq!(Cli::parse(args("17")).unwrap().ts_max_cycles, 17);
        assert!(Cli::parse(args("0")).is_err());
    }
    #[test]
    fn ts_step_limit_is_available_in_input_files() {
        let path=std::env::temp_dir().join(format!("behemoth-ts-step-limit-{}.inp",std::process::id()));
        std::fs::write(&path,"method = XTB
todo = TS-opt
xyz = [
H 0 0 0
H 0 0 0.74
]
@opt
ts_max_cycles = 19
end
").unwrap();
        assert_eq!(Cli::from_input_file(path.to_str().unwrap()).unwrap().ts_max_cycles,19);
    }
}
