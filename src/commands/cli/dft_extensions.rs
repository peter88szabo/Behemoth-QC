//! Input boundaries and dispatch for staged DFT extensions.
use super::{Cli, MethodChoice, TwoElectronChoice};
use anyhow::{ensure, Result};

/// Input values remain optional so misplaced tuning settings are detected.
#[derive(Clone, Debug, Default)]
pub(crate) struct TuningSettings {
    pub omega: Option<f64>,
    pub ip: bool,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub tolerance: Option<f64>,
    pub cation_multiplicity: Option<usize>,
}
impl TuningSettings {
    /// True only when a calculation was requested, not merely a bound set.
    pub fn active(&self) -> bool {
        self.ip || self.omega.is_some()
    }

    /// Parse the same values used by @dft; omega units are inverse Bohr.
    pub fn parse(&mut self, flag: &str, value: &str) -> Result<()> {
        match flag {
            "--dft-omega" => self.omega = Some(value.parse()?),
            "--dft-tune" => {
                ensure!(
                    value.eq_ignore_ascii_case("ip"),
                    "DFT tuning supports tune = ip"
                );
                self.ip = true;
            }
            "--dft-omega-min" => self.min = Some(value.parse()?),
            "--dft-omega-max" => self.max = Some(value.parse()?),
            "--dft-omega-tolerance" => self.tolerance = Some(value.parse()?),
            "--dft-cation-multiplicity" => self.cation_multiplicity = Some(value.parse()?),
            _ => anyhow::bail!("unknown tuning option {flag}"),
        }
        Ok(())
    }
}

/// Resolve ordinary named methods using the existing central map. LDA names
/// normally go through native SCF, so spell their LibXC counterparts explicitly.
pub(crate) fn specification(name: &str) -> &str {
    match name.to_ascii_lowercase().as_str() {
        "lda" | "svwn" | "svwn5" => "lda_x+lda_c_vwn",
        "pw92" => "lda_x+lda_c_pw",
        _ => crate::advanced::named_libxc_method(name)
            .unwrap_or_else(|| name.strip_prefix("libxc:").unwrap_or(name)),
    }
}

/// Reject requests that would otherwise bypass the fixed-HF-density driver.
/// The energy is not a stationary DFA solution, and no response, gradients,
/// PT2, or solvent/embedding density relaxation is implied by this option.
pub(crate) fn validate(cli: &Cli) -> Result<()> {
    validate_cholesky(cli)?;
    #[cfg(feature = "libxc")]
    ensure!(
        !(cli.direct_scf && cli.functional.is_some() && uses_range_separated_exchange(cli)),
        "range-separated exchange needs stored or fitted integrals. Omit `direct_scf` in @scf"
    );
    let t = &cli.dft_tuning;
    if let Some(temperature) = cli.dft_temperature {
        ensure!(
            temperature.is_finite() && temperature > 0.0,
            "DFT temperature must be positive Kelvin"
        );
        ensure!(
            !cli.dft_hf_density && !t.active(),
            "thermal KS, HF-density and omega tuning are separate calculations"
        );
    }
    ensure!(
        t.ip || (t.min.is_none()
            && t.max.is_none()
            && t.tolerance.is_none()
            && t.cation_multiplicity.is_none()),
        "DFT tuning bounds/spin settings require @dft tune = ip"
    );
    ensure!(
        !(t.ip && t.omega.is_some()),
        "choose fixed omega or tune = ip, not both"
    );
    ensure!(
        !(cli.dft_hf_density && t.active()),
        "HF-density evaluation and KS omega tuning are separate calculations"
    );
    if !cli.dft_hf_density && !t.active() && cli.dft_temperature.is_none() {
        return Ok(());
    }
    ensure!(
        matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks),
        "@dft density/omega/tuning requires method = RKS or UKS with a functional"
    );
    ensure!(
        cli.two_electron == TwoElectronChoice::Exact
            && cli.eri_engine.is_none()
            && cli.nao.species_dir.is_none(),
        "DFT density/omega extensions currently require default exact Gaussian integrals"
    );
    ensure!(
        !cli.gradient
            && !cli.hessian
            && !cli.freq
            && !cli.opt
            && !cli.scan
            && !cli.conformer_search
            && !cli.has_new_optimizer_task()
            && cli.moldyn.is_none(),
        "DFT density/omega extensions currently support fixed-geometry single-point energies only"
    );
    ensure!(!cli.exact_response.enabled && !cli.stda && !cli.stddft
        && !cli.gw.any_requested() && !cli.casci && !cli.casscf.enabled
        && !cli.rpa && !cli.tda && !cli.apsg && cli.negf.is_none()
        && cli.lattice.is_none() && cli.counterpoise.is_none(),
        "DFT density/omega extensions are not connected to response, correlation, transport or composite workflows");
    ensure!(
        !cli.solvation.enabled
            && !cli.embedding_requested
            && cli.qmmm.task.is_none()
            && cli.point_charge_file.is_none(),
        "DFT density/omega extensions currently require an isolated molecule"
    );
    ensure!(
        cli.dispersion.is_none() && cli.gcp.is_none() && !cli.d3_atm,
        "HF-density DFT molecular corrections are not connected yet"
    );
    ensure!(
        !cli.electric_properties,
        "DFT density/omega extensions do not yet provide electric-response properties"
    );
    ensure!(
        cli.double_hybrid_frozen_core.is_none(),
        "HF-density DFT does not supply double-hybrid PT2"
    );
    if let Some(name) = cli.functional.as_deref() {
        ensure!(
            behemoth::correlation::double_hybrid::DoubleHybridMethod::resolve(name).is_none(),
            "HF-density DFT does not supply double-hybrid PT2"
        );
        if cli.dft_hf_density || cli.dft_temperature.is_some() {
            #[cfg(feature = "libxc")]
            behemoth::correlation::dft::hf_density::validate_functional(specification(name))?;
            if cli.dft_temperature.is_some() {
                ensure!(cli.localize.is_none() && !cli.population && !cli.natural_orbitals && !cli.wf2molden,
                    "thermal KS currently reports thermodynamics, occupations and spectra; other properties are not connected");
            }
        } else {
            ensure!(
                specification(name).eq_ignore_ascii_case("hyb_gga_xc_lc_wpbe"),
                "explicit omega/IP tuning currently supports LC-wPBE only"
            );
            ensure!(cli.localize.is_none() && !cli.population && !cli.natural_orbitals && !cli.wf2molden,
                "LC-wPBE tuning currently reports energies and frontier levels; reference properties are not connected");
            if t.ip {
                ensure!(
                    cli.multiplicity == 1 || t.cation_multiplicity.is_some(),
                    "open-shell IP tuning requires explicit cation_multiplicity in @dft"
                );
                let min = t.min.unwrap_or(0.05);
                let max = t.max.unwrap_or(0.8);
                let tol = t.tolerance.unwrap_or(1e-3);
                ensure!(
                    min.is_finite()
                        && min > 0.0
                        && max.is_finite()
                        && max > min
                        && tol.is_finite()
                        && tol > 0.0
                        && tol < max - min,
                    "invalid omega interval/tolerance in @dft (units bohr^-1)"
                );
                ensure!(
                    t.cation_multiplicity.unwrap_or(2) > 0,
                    "cation_multiplicity must be positive"
                );
            }
            if let Some(omega) = t.omega {
                ensure!(
                    omega.is_finite() && omega > 0.0,
                    "omega must be positive and finite"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
fn uses_range_separated_exchange(cli: &Cli) -> bool {
    use behemoth::correlation::dft::functionals::{LibxcHybridGga, LibxcHybridMgga};
    let spec = specification(cli.functional.as_deref().unwrap_or(""));
    LibxcHybridGga::new_for_scf(spec).is_ok_and(|f| f.range_separation().is_some())
        || LibxcHybridMgga::new_for_scf(spec).is_ok_and(|f| f.range_separation().is_some())
}

/// Keep the initial Cholesky path explicit and prevent consumers requiring
/// retained exact ERIs or factor derivatives from treating its result as exact.
fn validate_cholesky(cli: &Cli) -> Result<()> {
    let Some(t) = cli.dft_cholesky_threshold else {
        return Ok(());
    };
    ensure!(
        t.is_finite() && t > 0.0,
        "DFT Cholesky threshold must be finite and positive"
    );
    ensure!(
        matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks)
            && cli.two_electron == TwoElectronChoice::Exact,
        "DFT Cholesky requires RKS/UKS; choose Cholesky or RI-JK, not both"
    );
    ensure!(
        !cli.dft_hf_density
            && !cli.dft_tuning.active()
            && cli.dft_temperature.is_none()
            && cli.cdft.is_none()
,
        "DFT Cholesky is currently connected to ordinary range-separated SCF only"
    );
    ensure!(
        !cli.gradient
            && !cli.hessian
            && !cli.freq
            && !cli.opt
            && !cli.scan
            && !cli.conformer_search
            && !cli.has_new_optimizer_task()
            && cli.moldyn.is_none(),
        "Cholesky range-separated gradients are not connected"
    );
    ensure!(
        !cli.exact_response.enabled
            && !cli.stda
            && !cli.stddft
            && !cli.gw.any_requested()

            && !cli.casci
            && !cli.casscf.enabled
            && !cli.rpa
            && !cli.tda
            && !cli.apsg
            && cli.negf.is_none(),
        "Cholesky range-separated response/correlation/transport are not connected"
    );
    #[cfg(feature = "libxc")]
    {
        ensure!(
            uses_range_separated_exchange(cli),
            "DFT Cholesky currently requires a range-separated hybrid functional"
        );
        Ok(())
    }
    #[cfg(not(feature = "libxc"))]
    anyhow::bail!("range-separated Cholesky DFT requires LibXC");
}

/// Run a fixed-spin canonical electronic ensemble and label E, TS and F
/// separately. The ledger records F, the variational thermodynamic potential.
/// No determinant-based properties or response calculations are dispatched.
#[cfg(feature = "libxc")]
pub(crate) fn run_thermal(
    m: &mut behemoth::molecule::Molecule,
    cli: &Cli,
    unrestricted: bool,
) -> Result<()> {
    validate(cli)?;
    let options = super::optimization::dft_options_for_cli(cli);
    let name = cli.functional.as_deref().expect("validated functional");
    let temperature = cli.dft_temperature.expect("requested thermal KS");
    let r = behemoth::correlation::dft::finite_temperature::run(
        m,
        &options,
        specification(name),
        temperature,
        !unrestricted,
    )?;
    println!("Thermal KS at {temperature:.6} K, fixed alpha/beta populations");
    println!(
        "  Internal energy E:       {:.12} Hartree",
        r.internal_energy
    );
    println!("  Electronic entropy TS:   {:.12} Hartree", r.entropy_term);
    println!("  Helmholtz free energy F: {:.12} Hartree", r.free_energy);
    for (spin, occupations) in ["alpha", "beta"].into_iter().zip(&r.occupations) {
        println!(
            "  {spin} chemical potential: {:?} Hartree; occupations: {:?}",
            occupations.chemical_potential, occupations.occupations
        );
    }
    let stem = cli
        .input_source
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("behemoth");
    let path = std::env::current_dir()?.join(format!("{stem}_thermal_ks.json"));
    let output = serde_json::json!({"functional":name,"basis":cli.basis,"temperature_kelvin":temperature,
        "charge":m.charge,"multiplicity":m.multi,"fixed_spin_populations":true,
        "internal_energy":r.internal_energy,"entropy_term":r.entropy_term,"free_energy":r.free_energy,
        "occupations":r.occupations,"orbital_energies":r.orbital_energies,
        "iterations":r.iterations,"occupation_residual":r.occupation_residual});
    std::fs::write(&path, serde_json::to_string_pretty(&output)?)?;
    crate::advanced::records::collect(|out| {
        out.insert("thermal_ks".into(), output);
    });
    println!("Thermal result: {}", path.display());
    super::energy_ledger::record("Thermal KS Helmholtz free energy", r.free_energy);
    Ok(())
}

#[cfg(not(feature = "libxc"))]
pub(crate) fn run_thermal(
    _m: &mut behemoth::molecule::Molecule,
    _cli: &Cli,
    _unrestricted: bool,
) -> Result<()> {
    anyhow::bail!("thermal KS requires the libxc feature")
}

/// Execute fixed-omega LC-wPBE or the bounded IP scan/search, serially. Save
/// every objective term beside the run output for reproducibility. The search
/// does not silently treat an evaluation limit or boundary minimum as success.
#[cfg(feature = "libxc")]
pub(crate) fn run_tuning(
    m: &mut behemoth::molecule::Molecule,
    cli: &Cli,
    unrestricted: bool,
) -> Result<()> {
    use behemoth::correlation::dft::{range_tuning, RksOptions};
    validate(cli)?;
    let hf = crate::advanced::rhf_options_from_cli(cli);
    let mut o = RksOptions {
        max_memory_mb: hf.max_memory_mb,
        grid: cli.dft_grid.clone(),
        basis_representation: hf.basis_representation,
        eri_algorithm: hf.eri_algorithm,
        max_iterations: hf.max_iterations,
        energy_tolerance: hf.energy_tolerance,
        density_tolerance: hf.density_tolerance,
        orbital_gradient_tolerance: hf.orbital_gradient_tolerance,
        initial_guess: hf.initial_guess,
        density_damping: hf.density_damping,
        level_shift: hf.level_shift,
        diis_subspace: hf.diis_subspace,
        scf_accelerator: hf.scf_accelerator,
        scf_direct_minimisation_fallback: hf.scf_direct_minimisation_fallback,
        scf_stall: hf.scf_stall,
        minus_one_electron_guess: hf.minus_one_electron_guess,
        minus_one_electron_guess_basis: hf.minus_one_electron_guess_basis,
        verbosity: cli.verbosity.max(1),
        ..Default::default()
    };
    // Trial-state output stays concise; the driver prints each full objective.
    if let Some(omega) = cli.dft_tuning.omega {
        let r = range_tuning::state(m, &o, omega, unrestricted)?;
        println!(
            "LC-wPBE omega={omega:.10} bohr^-1: energy={:.12} Hartree; HOMO={:.10} Hartree",
            r.energy, r.homo
        );
        super::energy_ledger::record("LC-wPBE (explicit omega)", r.energy);
        return Ok(());
    }
    o.verbosity = 1;
    let t = &cli.dft_tuning;
    let settings = range_tuning::TuningOptions {
        omega_min: t.min.unwrap_or(0.05),
        omega_max: t.max.unwrap_or(0.8),
        omega_tolerance: t.tolerance.unwrap_or(1e-3),
        cation_multiplicity: t.cation_multiplicity.unwrap_or(2),
        unrestricted,
        ..Default::default()
    };
    let r = range_tuning::tune(m, &o, &settings)?;
    let stem = cli
        .input_source
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("behemoth");
    let path = std::env::current_dir()?.join(format!("{stem}_omega_tuning.json"));
    let trace = serde_json::json!({"functional":"LC-wPBE", "input":cli.input_source,
        "basis":cli.basis, "charge":m.charge, "multiplicity":m.multi,
        "cation_multiplicity":settings.cation_multiplicity,
        "omega_interval_bohr_inverse":[settings.omega_min,settings.omega_max],
        "omega_tolerance_bohr_inverse":settings.omega_tolerance,
        "grid":{"radial_points":o.grid.radial_points,"angular_points":o.grid.angular_points,
                "pruning":format!("{:?}",o.grid.pruning)},
        "scf":{"energy_tolerance":o.energy_tolerance,"density_tolerance":o.density_tolerance,
                "orbital_gradient_tolerance":o.orbital_gradient_tolerance}, "result":r});
    std::fs::write(&path, serde_json::to_string_pretty(&trace)?)?;
    println!(
        "Best sampled LC-wPBE omega={:.10} bohr^-1, J²={:.6e} Hartree², {} evaluations",
        r.best.omega,
        r.best.objective,
        r.trials.len()
    );
    println!("Tuning trace saved to {}", path.display());
    println!(
        "Search status {:?}, boundary minimum {}",
        r.status, r.boundary_minimum
    );
    if let Err(error) = r.ensure_converged() {
        anyhow::bail!(
            "{error}. Inspect the saved tuning trace at {}",
            path.display()
        );
    }
    crate::advanced::records::collect(|out| {
        out.insert("omega_tuning".into(), trace);
    });
    super::energy_ledger::record("IP-tuned LC-wPBE", r.best.neutral.energy);
    Ok(())
}

#[cfg(not(feature = "libxc"))]
pub(crate) fn run_tuning(
    _m: &mut behemoth::molecule::Molecule,
    _cli: &Cli,
    _unrestricted: bool,
) -> Result<()> {
    anyhow::bail!("LC-wPBE tuning requires libxc")
}

/// Converge HF and print a separately labeled final DFA energy. Population
/// analyses and Molden output use the HF reference; its orbital energies must
/// never be described as self-consistent KS eigenvalues.
#[cfg(feature = "libxc")]
pub(crate) fn run_hf_density(
    m: &mut behemoth::molecule::Molecule,
    cli: &Cli,
    unrestricted: bool,
) -> Result<()> {
    use behemoth::correlation::dft::hf_density;
    use behemoth::reference::OrbitalReferenceAdapter;
    validate(cli)?;
    let name = cli.functional.as_deref().expect("validated functional");
    let options = crate::advanced::rhf_options_from_cli(cli);
    println!(
        "HF-density DFT: {name} evaluated on a frozen {} density",
        if unrestricted { "UHF" } else { "RHF" }
    );
    let e = if unrestricted {
        let (r, e) = hf_density::unrestricted(m, &options, specification(name), &cli.dft_grid)?;
        println!("HF reference <S^2>: {:.10}", r.spin_squared);
        crate::advanced::run_reference_population_and_localization(m, cli, &r.to_orbital_reference(m)?)?;
        e
    } else {
        let (r, e) = hf_density::restricted(m, &options, specification(name), &cli.dft_grid)?;
        crate::advanced::run_reference_population_and_localization(m, cli, &r.to_orbital_reference(m)?)?;
        e
    };
    println!("HF-density DFT energy components (Hartree):");
    println!("  HF reference                 {:.12}", e.hf_reference);
    println!("  One-electron                 {:.12}", e.one_electron);
    println!("  Coulomb                      {:.12}", e.coulomb);
    println!("  Full HF exchange             {:.12}", e.hf_exchange);
    println!(
        "  Exact-exchange fraction      {:.12}",
        e.exact_exchange_fraction
    );
    println!("  Semilocal XC                 {:.12}", e.semilocal_xc);
    println!("  Nuclear repulsion            {:.12}", e.nuclear_repulsion);
    println!(
        "  Integrated electrons         {:.10}",
        e.integrated_electrons
    );
    println!("HF-density DFT total energy: {:.12} Hartree", e.total);
    println!("Orbitals, eigenvalues and density properties above belong to the HF reference.");
    super::energy_ledger::record(&format!("{name}@HF"), e.total);
    Ok(())
}

#[cfg(not(feature = "libxc"))]
pub(crate) fn run_hf_density(
    _m: &mut behemoth::molecule::Molecule,
    _cli: &Cli,
    _unrestricted: bool,
) -> Result<()> {
    anyhow::bail!("HF-density DFT requires the libxc feature")
}
