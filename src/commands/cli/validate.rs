//! Consistency checks across options that are individually well formed.
//!
//! Separate from parsing because these are questions about *combinations* --
//! a method that cannot supply what a task needs, two mutually exclusive
//! requests -- which cannot be decided while reading arguments one at a time.

use super::*;

pub(crate) fn reject_incompatible_requests(cli: &Cli) -> Result<()> {
    if let Some(path) = &cli.save_modes {
        anyhow::ensure!(cli.freq && cli.method.requires_ao_basis() && !cli.scan && !cli.emission
            && !cli.opt_ts && !cli.opt_irc && !cli.opt_spincrossing && !cli.uses_endpoint_geometries(),
            "save_modes requires a molecular Freq or NumFreq job, optionally following Opt");
        anyhow::ensure!(!path.as_os_str().is_empty() && !path.try_exists()?,
            "choose a new normal mode output path, cannot create {}",path.display());
    }
    super::cc2::validate(cli)?;
    super::eom::validate(cli)?;
    super::double_hybrid::validate(cli)?;
    super::dft_extensions::validate(cli)?;
    super::constrained_dft::validate(cli)?;
    if cli.ecp_backend != behemoth::integrals::ecp::EcpBackend::Auto && !cli.method.requires_ao_basis() {
        bail!("ecp_backend selects a Gaussian ECP engine and is not supported by method {}", cli.method.name());
    }

    cli.exact_response.validate(cli)?;
    cli.gw.validate()?;
    if cli.gw.qp_counts.is_some() {
        anyhow::ensure!((cli.gw.bse || cli.gw.evgw) && !cli.gw.qsgw && !cli.gw.contour &&
            cli.needs_analytic_gradient(),
            "explicit GW frontier counts require a BSE or evGW geometry derivative");
    }
    if cli.method == MethodChoice::Roks {
        anyhow::ensure!(cli.multiplicity > 1, "ROKS is the high-spin open-shell method; use RKS for a singlet");
        anyhow::ensure!(cli.is_energy_only(), "ROKS supports single-point energies only");
        anyhow::ensure!(!cli.gw.any_requested(), "ROKS energy only. Choose a restricted or unrestricted reference for GW.");
    }
    // Check here, before SCF or any geometry work. A derivative on the
    // canonical RHF determinant would miss the fitted potential response.
    if cli.gw.mp2_reference && (cli.method != MethodChoice::Hf || cli.functional.is_some()
        || cli.multiplicity != 1 || cli.two_electron == TwoElectronChoice::Rijk
        || !cli.is_energy_only() || cli.needs_analytic_gradient() || cli.emission
        || cli.solvation.enabled || cli.embedding_requested
        || cli.point_charge_file.is_some() || cli.qmmm.task.is_some() || cli.gw.dipole.requested())
    {
        bail!("BSE@GW@MP2 supports closed-shell vertical excitation energies with a conventional RHF target and no DFT functional");
    }
    cli.gw.dipole.validate(cli)?;
    if cli.gw.cbse {
        anyhow::ensure!(cfg!(feature = "libxc"), "cBSE requires the libxc feature");
        let xc = super::dft_extensions::specification(cli.functional.as_deref().unwrap_or(""))
            .to_ascii_lowercase();
        let native = matches!(xc.as_str(), "gga_x_pbe+gga_c_pbe" | "hyb_gga_xc_pbeh");
        anyhow::ensure!(cli.multiplicity == 1 && cli.method == MethodChoice::Rks && native,
            "cBSE requires restricted PBE or PBE0");
        anyhow::ensure!(!cli.emission && !cli.opt_meci, "select a cBSE spectrum or a supported nuclear derivative");
    }
    if cli.needs_analytic_gradient() || cli.emission || cli.opt_meci {
            super::gw_geometry::validate_surface(cli)?;
    }
    if cli.gw.cholesky && !(cli.gradient || cli.opt || cli.scan || cli.moldyn.is_some()
        || (cli.gw.bse && (cli.freq || cli.hessian))) {
        bail!(
            "`gw_integrals = cholesky` is implemented for GW/BSE/dRPA gradients and geometry jobs \
             (todo = gradient, opt, scan, md); single-point GW uses exact or fitted integrals"
        );
    }
    if cli.electric_field != [0.0; 3] {
        anyhow::ensure!(
            matches!(cli.method, MethodChoice::Hf | MethodChoice::Uhf | MethodChoice::Rks | MethodChoice::Ccsd | MethodChoice::CcsdT
                | MethodChoice::Uccsd | MethodChoice::UccsdT)
                && cli.is_energy_only(),
            "`electric_field` supports single-point energies of HF, UHF, RKS, CCSD, CCSD(T), UCCSD and UCCSD(T)"
        );
        // These SCF drivers would ignore the field.
        anyhow::ensure!(!cli.ccsd.rohf_reference && cli.nao.species_dir.is_none(), "`electric_field` needs an RHF, UHF or RKS reference in a Gaussian basis");
    }
    cli.qmmm.validate(cli)?;
    cli.solvation.validate(cli)?;
    if cli.conformer_search
        && !matches!(
            cli.method,
            MethodChoice::Xtb | MethodChoice::Tasi | MethodChoice::Rks | MethodChoice::Uks
        )
    {
        bail!("conformer search is available only with xTB, TASI, RKS, or UKS; HF and MP2-family references are intentionally not supported");
    }
    if cli.casci
        && !matches!(
            cli.method,
            MethodChoice::Hf
                | MethodChoice::Uhf
                | MethodChoice::Rohf
                | MethodChoice::Rks
                | MethodChoice::Uks
        )
    {
        bail!(
            "CASCI requires an RHF, common-orbital ROHF, RKS, or UKS reference; method {} is not supported",
            cli.method.name()
        );
    }
    if cli.casci && cli.method == MethodChoice::Uhf {
        bail!("UHF-CASCI is not yet connected to the reusable spin-resolved adapter used by UKS-CASCI; use ROHF-CASCI for common orbitals or UKS-CASCI for distinct alpha/beta orbitals");
    }
    let simplified_response = cli.stda || cli.stddft;
    if cli.stda && cli.stddft {
        bail!("choose either --stda (B'=0) or --stddft (coupled A'/B'), not both");
    }
    if cli.stda
        && !matches!(
            cli.method,
            MethodChoice::Xtb | MethodChoice::Tasi | MethodChoice::Rks | MethodChoice::Uks
        )
    {
        bail!(
            "--stda currently requires --method xtb, --method tasi, --method rks, or --method uks"
        );
    }
    if cli.stddft && !matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks) {
        bail!("--stddft currently requires a global-hybrid --method rks or --method uks reference");
    }
    if cli.stda && cli.method == MethodChoice::Xtb && cli.stda_orbitals == StddftOrbitalSource::Tasi
    {
        bail!("--stda-orbitals tasi requires --method tasi");
    }
    if cli.stda
        && cli.method == MethodChoice::Tasi
        && cli.stda_orbitals != StddftOrbitalSource::Tasi
    {
        bail!("--method tasi --stda uses TASI orbitals; omit --stda-orbitals or select tasi");
    }
    if simplified_response && cli.multiplicity != 1 && cli.method != MethodChoice::Uks {
        bail!(
            "open-shell sTDA/sTDDFT currently requires --method uks; the selected orbital source remains closed-shell"
        );
    }
    if cli.stda_roots == 0 {
        bail!("--stda-roots must be at least 1");
    }
    if !simplified_response
        && (cli.stda_roots_explicit
            || cli.stda_orbitals_explicit
            || cli.xtb4stda_executable.is_some()
            || cli.stddft_damping.is_some()
            || cli.stddft_y_j.is_some()
            || cli.stddft_y_k.is_some()
            || cli.stddft_emax_ev.is_some())
    {
        bail!("sTDA/sTDDFT root, damping, and orbital settings require --stda or --stddft");
    }
    if matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks)
        && (cli.stda_orbitals_explicit || cli.xtb4stda_executable.is_some())
    {
        bail!("RKS/UKS sTDA/sTDDFT uses the converged DFT orbitals; xTB orbital-generator settings do not apply");
    }
    if (cli.stddft_damping.is_some() || cli.stddft_y_j.is_some() || cli.stddft_y_k.is_some())
        && !matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks)
    {
        bail!("--stddft-damping, --stddft-yj, and --stddft-yk currently apply to the RKS/UKS adapters only");
    }
    match (cli.stddft_y_j, cli.stddft_y_k) {
        (Some(y_j), Some(y_k)) => {
            if !y_j.is_finite() || y_j <= 0.0 || !y_k.is_finite() || y_k <= 0.0 {
                bail!("custom sTDDFT yJ and yK exponents must be finite and positive");
            }
            if cli
                .stddft_damping
                .is_some_and(|choice| choice != StddftKernelParameterization::Custom)
            {
                bail!("explicit --stddft-yj/--stddft-yk require --stddft-damping custom (or omit the damping selector)");
            }
        }
        (None, None) => {
            if cli.stddft_damping == Some(StddftKernelParameterization::Custom) {
                bail!("--stddft-damping custom requires both --stddft-yj and --stddft-yk");
            }
        }
        _ => bail!("custom damping requires both --stddft-yj and --stddft-yk"),
    }
    if cli
        .stddft_emax_ev
        .is_some_and(|value| !value.is_finite() || value <= 0.0)
    {
        bail!("--stddft-emax must be finite and positive");
    }
    if cli.stda_orbitals != StddftOrbitalSource::OriginalStdaXtb
        && cli.xtb4stda_executable.is_some()
    {
        bail!("--xtb4stda-executable applies only to --stda-orbitals original");
    }
    if simplified_response
        && (cli.gradient
            || cli.hessian
            || cli.freq
            || cli.opt
            || cli.conformer_search
            || cli.scan
            || cli.has_new_optimizer_task()
            || cli.moldyn.is_some())
    {
        bail!("sTDA/sTDDFT currently supports a single-point excitation spectrum only");
    }
    if simplified_response && (cli.apsg || cli.rpa || cli.tda) {
        bail!("sTDA/sTDDFT cannot be combined with --apsg, --rpa, or --tda in one invocation");
    }
    if cli.casci
        && (cli.gradient
            || cli.hessian
            || cli.freq
            || cli.opt
            || cli.conformer_search
            || cli.scan
            || cli.has_new_optimizer_task()
            || cli.moldyn.is_some())
    {
        bail!("CASCI currently supports single-point energies and states only; gradients, geometry workflows, Hessians, frequencies, and molecular dynamics are not implemented");
    }
    if cli.method == MethodChoice::Tasi {
        if cli.gfn1_json_params.is_some() {
            bail!("--method tasi uses --tasi-params; xTB parameter flags are not applicable");
        }
        let unsupported = [
            (cli.opt_ts, "--opt-ts"),
            (cli.opt_irc, "--opt-irc"),
            (cli.opt_spincrossing, "--opt-spincrossing"),
            (cli.opt_poormans_neb, "--opt-poormans-neb"),
            (cli.opt_ts_with_rda, "--opt-ts-with-rda"),
            (cli.population, "--population"),
            (cli.natural_orbitals, "--natorb"),
            (cli.wf2molden, "--wf2molden"),
            (cli.electric_properties, "--electric_properties"),
            (cli.apsg, "--apsg"),
            (cli.rpa, "--rpa"),
            (cli.tda, "--tda"),
            (cli.gw.enabled, "--gw"),
            (cli.localize.is_some(), "--localize"),
            (cli.finite_field_dipole, "--finite-field-dipole"),
            (
                cli.finite_field_polarizability,
                "--finite-field-polarizability",
            ),
        ];
        if let Some((_, flag)) = unsupported.iter().find(|(enabled, _)| *enabled) {
            bail!("--method tasi supports --energy, --gradient, --opt, --hessian, --freq and --moldyn for closed-shell systems; {flag} is not wired for TASI in the top-level CLI");
        }
    }

    if cli.method.requires_ao_basis() {
        let ao = cli.resolved_capabilities().capabilities.analytic_gradient;
        let unsupported = [
            (cli.opt_ts && !ao, "transition-state optimization"),
            (cli.opt_irc && !ao, "IRC"),
            (cli.opt_spincrossing && cli.bse_crossing.is_none(), "spin-crossing optimization"),
            (cli.opt_ts_with_rda && !ao, "TS-with-RDA"),
            (cli.electric_properties, "electric-property analysis"),
            (cli.apsg, "APSG"),
            (cli.rpa, "RPA"),
            (cli.tda, "TDA"),
            (cli.finite_field_dipole, "finite-field dipole"),
            (
                cli.finite_field_polarizability,
                "finite-field polarizability",
            ),
        ];
        if let Some((_, task)) = unsupported.iter().find(|(enabled, _)| *enabled) {
            bail!(
                "{task} is not wired for method {}; the HF/DFT/MP2 executable frontend supports energy, analytical gradients, minimum optimization, scans, RDA, poor-man's NEB, population analysis, orbital localization, and (for gradient-capable methods) molecular dynamics",
                cli.method.name()
            );
        }
        if (cli.population || cli.localize.is_some() || cli.natural_orbitals || cli.wf2molden)
            && matches!(
                cli.method,
                MethodChoice::Roks | MethodChoice::LowspinRoks | MethodChoice::LowspinRohf
            )
        {
            bail!(
                "--population/--localize/--natorb/--wf2molden are not wired for method {} yet \
                 (its common-orbital, multi-microstate ansatz is not a single Slater \
                 determinant, so the usual Mulliken/Löwdin/localization/natural-orbital \
                 machinery does not directly apply)",
                cli.method.name()
            );
        }
        if cli.moldyn.is_some()
            && matches!(
                cli.method,
                MethodChoice::Roks
                    | MethodChoice::LowspinRoks
                    | MethodChoice::LowspinRohf
                    | MethodChoice::Unoslgpt2
            )
        {
            bail!(
                "--method {} has no analytic nuclear gradient yet, so it cannot drive molecular dynamics",
                cli.method.name()
            );
        }
    }

    if cli.wf2molden && !cli.method.requires_ao_basis() {
        bail!("--wf2molden currently requires a Gaussian AO reference (HF, MP2/RI-MP2, RKS, or UKS); xTB and TASI do not expose a compatible Gaussian [GTO] basis");
    }

    let n_optimizer_tasks = [
        cli.opt,
        cli.conformer_search,
        cli.scan,
        cli.opt_ts,
        cli.opt_irc,
        cli.opt_spincrossing,
        cli.opt_poormans_neb,
        cli.rda,
        cli.opt_ts_with_rda,
    ]
    .iter()
    .filter(|&&enabled| enabled)
    .count();
    if n_optimizer_tasks > 1 {
        bail!("choose only one geometry task among --opt, --conformer-search, --scan, --rda, --opt-poormans-neb, --opt-ts, --opt-irc, --opt-spincrossing, and --opt-ts-with-rda");
    }
    // Ab initio minimum searches take every coordinate choice. The xTB, TASI and
    // continuum-solvent drivers have their own internal-coordinate search.
    let internal_only = !cli.calculation_request().method.requires_ao_basis()
        || (cli.solvation.enabled && !cli.exact_response.enabled);
    if cli.opt && internal_only && cli.opt_coord != OptimizationCoordinateChoice::Internal {
        bail!("this method optimises in internal coordinates only; remove --opt-coord or `@opt coordinates`");
    }
    if cli.moldyn.is_some() && (cli.gradient || cli.hessian || cli.freq) {
        bail!("run MD separately from --gradient/--hessian/--freq; --opt --moldyn is supported");
    }
    if cli.has_new_optimizer_task() && (cli.apsg || cli.rpa || cli.tda || cli.moldyn.is_some()) {
        bail!(
            "{} cannot be combined with APSG/RPA/TDA/MD tasks",
            cli.optimizer_task_label()
        );
    }
    if cli.moldyn.is_some() && (cli.apsg || cli.rpa || cli.tda) {
        let mut correlation = Vec::new();
        if cli.apsg {
            correlation.push("--apsg");
        }
        if cli.rpa {
            correlation.push("--rpa");
        }
        if cli.tda {
            correlation.push("--tda");
        }
        eprintln!(
            "Warning: --moldyn cannot be combined with {}. APSG/RPA/TDA molecular dynamics is not implemented.",
            correlation.join(" and ")
        );
        bail!("stopping before calculation because incompatible CLI tasks were requested");
    }

    if !(cli.apsg || cli.rpa || cli.tda) || !(cli.gradient || cli.hessian || cli.freq) {
        return Ok(());
    }

    let mut correlation = Vec::new();
    if cli.apsg {
        correlation.push("--apsg");
    }
    if cli.rpa {
        correlation.push("--rpa");
    }
    if cli.tda {
        correlation.push("--tda");
    }

    let mut derivatives = Vec::new();
    if cli.gradient {
        derivatives.push("--gradient");
    }
    if cli.hessian {
        derivatives.push("--hessian");
    }
    if cli.freq {
        derivatives.push("--freq");
    }

    eprintln!(
        "Warning: {} cannot be combined with {}. APSG/RPA/TDA gradients, Hessians, and frequencies are not implemented.",
        correlation.join(" and "),
        derivatives.join(" and ")
    );
    bail!("stopping before calculation because incompatible CLI tasks were requested")
}
