use super::*;
use crate::advanced::auxiliary_basis_for;
use anyhow::{ensure, Context};
use behemoth::input_file::BehemothInput;

pub(super) fn push_cli_value(arguments: &mut Vec<String>, flag: &str, value: &str) {
    arguments.push(flag.to_string());
    arguments.push(value.trim().to_string());
}

pub(super) fn parse_input_bool(value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        _ => bail!("expected a boolean value (true/false, yes/no, on/off), got `{value}`"),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct InputMethodDeclaration {
    method: MethodChoice,
    cli_method: String,
    functional: Option<String>,
    reference_two_electron: Option<String>,
    /// CLI flags of the correlation/response methods after the reference.
    method_arguments: Vec<String>,
}

fn scoped_method_backend_token(value: &str) -> Option<&'static str> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "norijk" => Some("exact"),
        "rijk" => Some("rijk"),
        _ => None,
    }
}

fn split_method_backend(value: &str) -> (&str, Option<&'static str>) {
    let lower = value.to_ascii_lowercase();
    for (suffix, backend) in [
        ("-norijk", "exact"),
        ("_norijk", "exact"),
        ("-ri-jk", "rijk"),
        ("_ri_jk", "rijk"),
        ("-rijk", "rijk"),
        ("_rijk", "rijk"),
    ] {
        if lower.ends_with(suffix) {
            return (&value[..value.len() - suffix.len()], Some(backend));
        }
    }
    (value, None)
}

#[cfg(test)]
fn parse_input_method_declaration(
    method_text: &str,
    explicit_functional: Option<&str>,
    fit: Option<bool>,
) -> Result<InputMethodDeclaration> {
    parse_fitted_method_declaration(method_text, explicit_functional, fit, None)
}

/// Resolve the reference and the correlated Hamiltonian independently before
/// the driver checks which combinations it can differentiate.
fn parse_fitted_method_declaration(
    method_text: &str,
    explicit_functional: Option<&str>,
    fit: Option<bool>,
    pair_fit: Option<(&str, bool)>,
) -> Result<InputMethodDeclaration> {
    let scf_backend = fit.map(|enabled| if enabled { "rijk" } else { "exact" });
    let fields = super::method_tasks::split_task_list(method_text, "method")?;
    ensure!(!fields.is_empty(), "`method` cannot be empty");
    // The @MP2 and @HF labels specify the complete vertical calculation.
    // The SCF stage is RHF, irrespective of which GW protocol follows.
    // Both HF GW BSE and BSE@G0W0@HF select the coupled problem.
    let name = fields[0].to_ascii_lowercase().replace('₀', "0");
    let mp2 = name.ends_with("@mp2");
    if let Some(spec) = name.strip_suffix("@mp2")
        .or_else(|| name.strip_suffix("@hf").filter(|s| s.starts_with("bse")))
    {
        ensure!(fields.len() == 1 && explicit_functional.is_none(),
            "Use the @HF or @MP2 method alone, without a DFT functional");
        let (spectrum, gw) = spec.split_once('@')
            .context("Use BSE@evGW@MP2 or BSE@qsGW@HF with G0W0, evGW or qsGW")?;
        // Only an explicit -TDA drops the de-excitation block.
        let (family, solver) = match spectrum.strip_suffix("-tda") {
            Some(family) => (family, "tda"),
            None => (spectrum.strip_suffix("-full").unwrap_or(spectrum), "full"),
        };
        ensure!(family == "bse",
            "Use BSE with an optional -TDA suffix for a vertical @HF or @MP2 spectrum");
        let gw = match gw {
            "g0w0" => "--gw",
            "evgw" => "--evgw",
            "qsgw" => "--qsgw",
            _ => bail!("Select G0W0, evGW or qsGW for an @HF or @MP2 spectrum"),
        };
        let mut method_arguments = vec![gw.to_string(), format!("--{family}-{solver}")];
        if mp2 {
            method_arguments.push("--bse-mp2-reference".into());
        }
        ensure!(pair_fit.is_none(), "a correlation ri_aux setting requires the corresponding method on the method line");
        return Ok(InputMethodDeclaration {
            method: MethodChoice::Hf,
            cli_method: "hf".into(),
            functional: None,
            reference_two_electron: scf_backend.map(str::to_string),
            method_arguments,
        });
    }
    let (base_token, mut reference_two_electron) = split_method_backend(&fields[0]);
    if let Some(form) = super::driver_correlation::driver_correlation_as_reference(base_token, reference_two_electron) {
        bail!(
            "`method = {method_text}` names the correlation method in place of its reference; write \
             `method = {form}` (open shell: UHF or ROHF first), with its settings in @mp2, @cc2, @adc2, @eom, @ccsd or @pccd and an RI \
             fitting basis in `auxbasis`"
        );
    }
    let method = parse_method(base_token)?;
    let mut positional = Vec::new();
    let mut method_arguments = Vec::new();
    let mut driver_correlation = None;
    for field in &fields[1..] {
        if let Some(correlation) = super::driver_correlation::driver_correlation(field) {
            ensure!(
                driver_correlation.replace(correlation).is_none(),
                "`method = {method_text}` names two of MP2 / CC2 / ADC(2) / EOM-CCSD / CCSD / CCSD(T)"
            );
        } else if let Some(flags) = super::method_tasks::method_task_arguments(field)? {
            method_arguments.extend(flags);
        } else if let Some(backend) = scoped_method_backend_token(field) {
            if let Some(previous) = reference_two_electron {
                ensure!(
                    previous == backend,
                    "reference backend `{backend}` conflicts with `{previous}` in method declaration `{method_text}`"
                );
                bail!(
                    "reference backend `{backend}` is specified twice in `method = {method_text}`"
                );
            }
            reference_two_electron = Some(backend);
        } else {
            positional.push(field.as_str());
        }
    }
    // Resolve @scf before choosing a correlated driver. Its integral
    // requirements also depend on whether the reference was fitted.
    if let Some(backend) = scf_backend {
        ensure!(
            reference_two_electron.is_none_or(|on_method| on_method == backend),
            "the reference fit in @scf conflicts with `method = {method_text}`"
        );
        reference_two_electron = Some(backend);
    }
    let unknown_method = |field: &str| {
        anyhow::anyhow!(
            "`{field}` in `method = {method_text}` is not a known method; the method line is \
             REFERENCE[-BACKEND] [FUNCTIONAL] [METHOD ...], e.g. `method = HF G0W0 BSE`, \
             `method = RKS PBE dRPA-ACFD` or `method = HF CASSCF[4e,4o] NEVPT2 AC0`"
        )
    };
    if !method.requires_functional() {
        if let Some(field) = positional.first() {
            return Err(unknown_method(field));
        }
        ensure!(
            explicit_functional.is_none(),
            "method {} does not accept an exchange-correlation functional",
            method.name()
        );
    }
    if let Some(field) = positional.get(1) {
        return Err(unknown_method(field));
    }

    let method_functional = positional.first().copied();
    if let (Some(left), Some(right)) = (method_functional, explicit_functional) {
        ensure!(
            left.eq_ignore_ascii_case(right),
            "functional `{left}` in `method` conflicts with `functional = {right}`"
        );
    }
    let functional = method_functional
        .or(explicit_functional)
        .map(str::to_string);
    let mut cli_method = if base_token.eq_ignore_ascii_case("rhf") {
        "hf".to_string()
    } else {
        base_token.to_ascii_lowercase()
    };
    // MP2 and coupled cluster are driver methods of their own: `HF RI-MP2`
    // runs RI-MP2, `UHF`/`ROHF CCSD(T)` UCCSD(T) on that determinant.
    let mut method = method;
    if let Some((block, enabled)) = pair_fit {
        let task = driver_correlation.as_mut()
            .with_context(|| format!("@{block} ri_aux requires that correlation method"))?;
        task.select_ri(block, enabled)?;
    }
    if let Some(correlation) = driver_correlation {
        ensure!(
            method_arguments.is_empty(),
            "{} runs alone on the method line; `method = {method_text}` names other methods too",
            correlation.name()
        );
        let (driver, name, flags) = super::driver_correlation::driver_correlation_method(
            base_token,
            reference_two_electron == Some("rijk"),
            correlation,
            pair_fit == Some(("ccsd", false)),
        )?;
        method = driver;
        cli_method = name.to_string();
        method_arguments.extend(flags);
    }
    Ok(InputMethodDeclaration {
        method,
        cli_method,
        functional,
        reference_two_electron: reference_two_electron.map(str::to_string),
        method_arguments,
    })
}

/// Every top-level input keyword (method settings live in their blocks and
/// are expanded into these names by `super::method_blocks`).
pub(super) const GLOBAL_KEYWORDS: &[&str] = &[
    "method",
    "functional",
    "dispersion",
    "disp",
    "d3_atm",
    "gcp",
    "todo",
    "lattice",
    "kmesh",
    "kpoints",
    "cell",
    "lattice_units",
    "periodic_overlap_cutoff",
    "periodic_repulsion_cutoff",
    "periodic_dispersion_cutoff",
    "relax",
    "pressure",
    "wf2molden",
    "memory",
    "max_memory",
    "nproc",
    "charge",
    "multi",
    "multiplicity",
    "electronic_levels",
    "verbosity",
    "spinpol",
    "point_charges",
    "pcgrad",
    "electric_field",
    "stda_roots",
    "stddft_roots",
    "tddft_roots",
    "tddft_root",
    "tddft_follow_root",
    "tddft_follow_read",
    "tddft_follow_write",
    "hessian_method",
    "save_modes",
    "hessian_cutoff",
    "pccd_orbital_optimisation",
    "pccd_orbital_optimization",
    "pccd_frozen_core",
    "unoslgpt_state",
    "unoslgpt_threshold",
    "unoslgpt_orbitals",
    "unoslgpt_virtual",
    "unoslgpt_frozen_core",
    "unoslgpt_integrals",
    "unoslgpt_aux",
    "unoslgpt_cholesky_threshold",
    "mp2_frozen_core",
    "double_hybrid_frozen_core",
    "double_hybrid_amplitudes",
    "double_hybrid_aux",
    "double_hybrid_freeze_parent",
    "double_hybrid_direct_os",
    "double_hybrid_direct_ss",
    "double_hybrid_indirect_os",
    "double_hybrid_indirect_ss",
    "dft_density",
    "dft_temperature",
    "dft_cholesky_threshold",
    "dft_omega", "dft_tune", "dft_omega_min", "dft_omega_max",
    "dft_omega_tolerance", "dft_cation_multiplicity",
    "pccd_frozen_virtual",
    "pccd_aux",
    "cc2_roots",
    "cc2_root",
    "cc2_spin",
    "cc2_tolerance",
    "cc2_pole_tolerance",
    "cc2_max_iterations",
    "cc2_frozen_core",
    "adc2_roots",
    "adc2_root",
    "adc2_spin",
    "adc2_tolerance",
    "adc2_pole_tolerance",
    "adc2_max_iterations",
    "adc2_frozen_core",
    "eom_roots",
    "eom_root",
    "eom_spin",
    "eom_algorithm",
    "eom_tolerance",
    "eom_max_iterations",
    "eom_frozen_core",
    "ccsd_frozen_core",
    "ccsd_cholesky_threshold",
    "ccsd_max_iterations",
    "ccsd_energy_tolerance",
    "ccsd_amplitude_tolerance",
    "ccsd_ladder",
    "ccsd_triples",
    "gw_frozen_core",
    "gw_frozen_virtual",
    "bse_spin",
    "bse_roots",
    "bse_mp2_fit_lambda",
    "bse_polarizability",
    "bse_imaginary_frequencies",
    "bse_c6",
    "bse_chemical_labels",
    "stda_chemical_labels",
    "bse_dynamical",
    "bse_dynamic",
    "frontier_orbitals",
    "orbital_window",
    "bse_nroots",
    "gw_screening_frozen_core",
    "gw_screening_frozen_virtual",
    "gw_ncoreg",
    "gw_nvirtualg",
    "gw_ncorew",
    "gw_nvirtualw",
    "gw_virtual_cutoff",
    "gw_screening_virtual_cutoff",
    "gw_eta",
    "gw_broadening",
    "gw_solver",
    "gw_screening",
    "gw_scan_window",
    "gw_scan_step",
    "gw_weight_warning",
    "gw_aux",
    "gw_sc_iterations",
    "gw_sc_threshold",
    "gw_sc_diis",
    "gw_sc_damping",
    "gw_qs_regularization",
    "gw_srg_flow",
    "gw_sc_satellite_weight",
    "rpa_spin",
    "acfd_kernel",
    "acfd_nodes",
    "gw_integrals",
    "gw_state",
    "gw_qp_window",
    "gw_qp_min_weight",
    "gw_regularization",
    "gw_orbital",
    "gw_ground",
    "gw_cholesky_threshold",
    "bse_root",
    "bse_follow",
    "gw_self_energy",
    "gw_quadrature_points",
    "gw_quadrature_scale",
    "ring_orders",
    "ring_frequency_points",
    "ring_frequency_scale",
    "ring_grid_check",
    "ring_map_order",
    "ring_dense_max",
    "ring_recursion_max",
    "ring_recursion_order",
    "ring_cycle_order",
    "emission_skip_zero_point",
    "emission_skip_frequencies",
    "emission_hessian_step",
    "emission_resolution",
    "emission_quanta",
    "meci_lower",
    "meci_upper",
    "meci_gap",
    "tddft_solver",
    "tddft_hessian_solver",
    "tddft_degenerate_roots",
    "tddft_spin",
    "tddft_tolerance",
    "tddft_grad_tolerance",
    "tddft_zvector_tolerance",
    "tddft_maxiter",
    "tddft_integrals",
    "tddft_aux",
    "stda_orbitals",
    "xtb4stda_executable",
    "stddft_damping",
    "stddft_yj",
    "stddft_yk",
    "stddft_emax",
    "xyzfile",
    "xyz_reactant",
    "xyzreactant",
    "xyz_product",
    "xyzproduct",
];

fn validate_input_keywords(input: &BehemothInput) -> Result<()> {
    for key in input.values.keys() {
        if !GLOBAL_KEYWORDS.contains(&key.as_str()) && !super::casscf::is_input_keyword(key) {
            bail!("unknown top-level input keyword `{key}`");
        }
    }
    if input.value("multi").is_some() && input.value("multiplicity").is_some() {
        bail!("use either `multi` or its alias `multiplicity`, not both");
    }
    if input.value("stda_roots").is_some() && input.value("stddft_roots").is_some() {
        bail!("use either `stddft_roots` or the compatibility alias `stda_roots`, not both");
    }
    for name in input.sections.keys() {
        if !matches!(
            name.as_str(),
            "grid" | "nlc_grid" | "scf" | "scan" | "opt" | "mdrun" | "casci" | "conformer_search" | "qmmm"
            | "cpcm" | "solvation" | "counterpoise" | "negf" | "cdft" | "unoslgpt" | "adiabatic" | "crossing"
        ) {
            bail!("unknown input section `@{name}`");
        }
    }
    Ok(())
}

pub(super) fn append_todo_arguments(todo: &str, arguments: &mut Vec<String>) -> Result<()> {
    for task in super::method_tasks::split_task_list(todo, "todo")? {
        if task.is_empty() {
            continue;
        }
        let normalized = task.to_ascii_lowercase().replace(['-', '_'], "");
        if super::method_tasks::method_task_arguments(&task)?.is_some() {
            bail!(
                "`{task}` is a method, not a job: name it on the method line after the reference, e.g. \
                 `method = HF {task}` or `method = RKS PBE {task}`, with its settings in the method's `@` block; \
                 `todo` takes jobs only (energy -- the default --, gradient, opt, hessian, numhessian, freq, numfreq, scan, md, ...)"
            );
        }
        match normalized.as_str() {
            "energy" | "sp" | "singlepoint" => arguments.push("--energy".to_string()),
            "gradient" | "grad" | "force" => arguments.push("--gradient".to_string()),
            "engrad" => arguments.push("--engrad".to_string()),
            "adiabatic" => arguments.push("--adiabatic".to_string()),
            "embedding" => arguments.push("--embedding".to_string()),
            "opt" | "optimize" | "optimization" => arguments.push("--opt".to_string()),
            "conformersearch" | "confsearch" | "conformers" => {
                arguments.push("--conformer-search".to_string())
            }
            "scan" => arguments.push("--scan".to_string()),
            // Its fragments come from `@counterpoise` (append_counterpoise_section).
            "counterpoise" | "cp" | "bsse" => {}
            // Transition-state search and the IRC from it; settings in @opt.
            "tsopt" | "optts" | "ts" => arguments.push("--opt-ts".to_string()),
            "tsoptwithrda" | "opttswithrda" | "tswithrda" => {
                arguments.push("--opt-ts-with-rda".to_string())
            }
            "irc" | "optirc" => arguments.push("--opt-irc".to_string()),
            "rda" => arguments.push("--rda".to_string()),
            "poormansneb" | "neb" => arguments.push("--opt-poormans-neb".to_string()),
            "hessian" | "hess" => arguments.push("--hessian".to_string()),
            "numhessian" | "numhess" => arguments.push("--numhessian".to_string()),
            "freq" | "frequency" | "frequencies" => arguments.push("--freq".to_string()),
            "numfreq" | "numfrequency" | "numfrequencies" => arguments.push("--numfreq".to_string()),
            "population" | "pop" => arguments.push("--population".to_string()),
            "naturalorbitals" | "natorb" | "nos" => arguments.push("--natorb".to_string()),
            "wf2molden" => arguments.push("--wf2molden".to_string()),
            "electricproperties" => arguments.push("--electric_properties".to_string()),
            "emission" | "fluorescence" | "emissionspectrum" => {
                arguments.push("--emission".to_string())
            }
            "mecp" | "spincrossing" => arguments.push("--mecp".to_string()),
            "meci" | "conicalintersection" | "ci" | "optmeci" => {
                arguments.push("--opt-meci".to_string())
            }
            "md" | "mdrun" | "moldyn" => arguments.push("--moldyn".to_string()),
            "qmmmrelax" | "qmmm-relax" => arguments.push("--qmmm-relax".to_string()),
            // The `mm-` spellings are the same stages with no quantum region:
            // pure classical solvent, same force fields, same box, same
            // barostat and checkpoints.
            "mmrelax" | "mm-relax" => arguments.push("--mm-relax".to_string()),
            "mmrelaxvolume" | "mm-relax-volume" | "mmbarostat" | "mm-barostat" | "mmnpt" | "mm-npt" => {
                arguments.push("--mm-relax-volume".to_string());
                if !arguments.iter().any(|a| a == "--moldyn") {
                    arguments.push("--moldyn".to_string());
                }
            }
            "mmequilibrate" | "mm-equilibrate" | "mmeq" | "mm-eq" => {
                arguments.push("--mm-equilibrate".to_string());
                if !arguments.iter().any(|a| a == "--moldyn") {
                    arguments.push("--moldyn".to_string());
                }
            }
            "mmproduction" | "mm-production" | "mmprod" | "mm-prod" => {
                arguments.push("--mm-production".to_string());
                if !arguments.iter().any(|a| a == "--moldyn") {
                    arguments.push("--moldyn".to_string());
                }
            }
            "qmmmrelaxvolume" | "qmmm-relax-volume" | "qmmmbarostat" | "qmmm-barostat" | "qmmmnpt" | "qmmm-npt" => {
                arguments.push("--qmmm-relax-volume".to_string());
                if !arguments.iter().any(|a| a == "--moldyn") {
                    arguments.push("--moldyn".to_string());
                }
            }
            "qmmmequilibrate" | "qmmm-equilibrate" | "qmmmeq" | "qmmm-eq" => {
                arguments.push("--qmmm-equilibrate".to_string());
                if !arguments.iter().any(|a| a == "--moldyn") {
                    arguments.push("--moldyn".to_string());
                }
            }
            "qmmmproduction" | "qmmm-production" | "qmmmprod" | "qmmm-prod" => {
                arguments.push("--qmmm-production".to_string());
                if !arguments.iter().any(|a| a == "--moldyn") {
                    arguments.push("--moldyn".to_string());
                }
            }
            "qmmmspectra" | "qmmm-spectra" | "qmmmspectrum" => arguments.push("--qmmm-spectra".to_string()),
            "qmmmproperties" | "qmmm-properties" | "qmmmprops" | "qmmm-props" => {
                arguments.push("--qmmm-properties".to_string())
            }
            "locboys" => {
                arguments.push("--localize".to_string());
                arguments.push("boys".to_string());
            }
            "locpipekmezey" | "locpm" => {
                arguments.push("--localize".to_string());
                arguments.push("pipekmezey".to_string());
            }
            _ => bail!("unsupported task `{task}` in `todo`"),
        }
    }
    Ok(())
}

fn append_scf_section(input: &BehemothInput, arguments: &mut Vec<String>) -> Result<()> {
    let Some(section) = input.section("scf") else {
        return Ok(());
    };
    for (key, value) in &section.entries {
        if matches!(key.as_str(), "max_iterations" | "maxiter") {
            value.parse::<usize>()?;
            continue;
        }
        // Read by `ab_initio_scf_from_input` into the SCF overrides, which
        // reach RHF, UHF and ROHF; there is no flag to translate them into.
        if matches!(key.as_str(), "guess" | "initial_guess") {
            super::parse_initial_guess(value)?;
            continue;
        }
        if matches!(key.as_str(), "convergence" | "convergence_tier" | "tier" | "shift") {
            continue;
        }
        if matches!(key.as_str(), "uhf_stability" | "stability" | "guess_mix" | "mix") {
            parse_on_off(value).with_context(|| format!("`@scf {key}`"))?;
            continue;
        }
        let flag = match key.as_str() {
            // The reference fit has already been resolved with the method.
            "two_electron" | "twoelectron" | "rijk" | "norijk" | "ri_aux" | "jk_basis" | "jkfit" => continue,
            "direct_scf" => "--direct-scf",
            "eri_engine" => "--eri-engine",
            "ecp_backend" => "--ecp-backend",
            "minus_1electron_guess_basis" => "--minus-1electron-guess-basis",
            "minus_1electron_guess" | "scf_fallback" | "scf_stall_detection" => {
                let enabled = parse_input_bool(value).with_context(|| format!("`@scf {key}`"))?;
                match (key.as_str(), enabled) {
                    ("minus_1electron_guess", true) => {
                        arguments.push("--minus-1electron-guess".into())
                    }
                    ("scf_fallback", false) => arguments.push("--no-scf-fallback".into()),
                    ("scf_stall_detection", false) => {
                        arguments.push("--no-scf-stall-detection".into())
                    }
                    _ => {}
                }
                continue;
            }
            // Let the same parser check the name and range as for a CLI flag.
            setting if setting.starts_with("scf_stall_") => {
                let option = format!("--{}", setting.replace('_', "-"));
                push_cli_value(arguments, &option, value);
                continue;
            }
            "mixer" => "--scf-mixer",
            "kalman" => "--scf-kalman",
            "energy_threshold" | "ethresh" => "--scf-ethresh",
            "density_threshold" | "charge_threshold" | "qconv" => "--scf-qconv",
            "gradient_threshold" | "gconv" => "--scf-gconv",
            "damping" => "--scf-damping",
            "emergency_damping" => "--scf-emergency-damping",
            "level_shift" => "--scf-level-shift",
            "diis_max" | "diis_subspace" => "--scf-diis-max",
            "electronic_temperature" | "elec_temp" => "--elec-temp",
            _ => bail!("unknown `@scf` keyword `{key}`"),
        };
        push_cli_value(arguments, flag, value);
    }
    Ok(())
}

fn ab_initio_scf_from_input(input: &BehemothInput) -> Result<AbInitioScfOverrides> {
    let Some(section) = input.section("scf") else {
        return Ok(AbInitioScfOverrides::default());
    };
    let parse_f64 = |names: &[&str]| -> Result<Option<f64>> {
        names
            .iter()
            .find_map(|name| section.entries.get(*name))
            .map(|value| value.parse::<f64>().map_err(Into::into))
            .transpose()
    };
    let parse_usize = |names: &[&str]| -> Result<Option<usize>> {
        names
            .iter()
            .find_map(|name| section.entries.get(*name))
            .map(|value| value.parse::<usize>().map_err(Into::into))
            .transpose()
    };
    Ok(AbInitioScfOverrides {
        mixer: section
            .entries
            .get("mixer")
            .map(|value| parse_scf_mixer(value))
            .transpose()?,
        max_iterations: parse_usize(&["max_iterations", "maxiter"])?,
        energy_tolerance: parse_f64(&["energy_threshold", "ethresh"])?,
        density_tolerance: parse_f64(&["density_threshold", "charge_threshold", "qconv"])?,
        density_damping: parse_f64(&["damping"])?,
        diis_subspace: parse_usize(&["diis_max", "diis_subspace"])?,
        convergence_tier: section
            .entries
            .get("convergence")
            .or_else(|| section.entries.get("convergence_tier"))
            .or_else(|| section.entries.get("tier"))
            .map(|value| behemoth::solver::scf_convergence_tier::ScfConvergenceTier::parse(value))
            .transpose()?,
        initial_guess: section
            .entries
            .get("guess")
            .or_else(|| section.entries.get("initial_guess"))
            .map(|value| super::parse_initial_guess(value))
            .transpose()?,
        level_shift: parse_f64(&["level_shift", "shift"])?,
        orbital_gradient_tolerance: parse_f64(&["gradient_threshold", "gconv"])?,
        uhf_stability: ["uhf_stability", "stability"]
            .iter()
            .find_map(|name| section.entries.get(*name))
            .map(|value| parse_on_off(value))
            .transpose()?,
        uhf_guess_mix: ["guess_mix", "mix"]
            .iter()
            .find_map(|name| section.entries.get(*name))
            .map(|value| parse_on_off(value))
            .transpose()?,
    })
}

/// Forward optimizer settings to the same parser as the command line.
/// Atom specifications use `index_base`. Trust radii and convergence
/// tolerances stay in the native optimizer units (bohr, Eh and radians).
fn append_opt_section(input: &BehemothInput, arguments: &mut Vec<String>) -> Result<()> {
    let Some(section) = input.section("opt") else {
        return Ok(());
    };
    for (key, value) in &section.entries {
        match key.as_str() {
            "coordinates" | "coordinate" | "coord" => {
                push_cli_value(arguments, "--opt-coord", value)
            }
            "opt_energy_tol" | "opt_max_step" | "opt_rms_step" | "opt_max_gradient" | "opt_rms_gradient" => {
                push_cli_value(arguments, &format!("--{}", key.replace('_', "-")), value)
            }
            // `todo = TS-opt` / `todo = IRC`, spelled as their flags.
            "ts_max_cycles" | "ts_initial_hessian" | "ts_mode_tracking" | "ts_model_negative_curvature"
            | "ts_hessian_recalc_interval" | "ts_trust_radius" | "ts_trust_radius_min"
            | "ts_trust_radius_max" | "ts_max_rejected_steps" | "irc_steps"
            | "index_base" | "reaction_bond" | "reaction_angle" | "reaction_dihedral"
            | "reaction_coordinate" | "reaction_transfer" | "extra_bond" | "extra_angle"
            | "extra_dihedral" | "neb_images" | "neb_maxiter" => {
                push_cli_value(arguments, &format!("--{}", key.replace('_', "-")), value)
            }
            "ts_eckart" => arguments.push(
                if parse_input_bool(value)? { "--ts-eckart" } else { "--ts-no-eckart" }.to_string(),
            ),
            _ => bail!("unknown `@opt` keyword `{key}`"),
        }
    }
    Ok(())
}

/// `todo = counterpoise` with `@counterpoise fragments = [1-3] [4-6] end`;
/// each needs the other.
fn append_counterpoise_section(input: &BehemothInput, arguments: &mut Vec<String>) -> Result<()> {
    let requested = match input.value("todo") {
        Some(todo) => super::method_tasks::split_task_list(todo, "todo")?
            .iter()
            .any(|task| matches!(task.to_ascii_lowercase().replace(['-', '_'], "").as_str(), "counterpoise" | "cp" | "bsse")),
        None => false,
    };
    let Some(section) = input.section("counterpoise") else {
        if requested {
            bail!("`todo = counterpoise` needs its fragments: `@counterpoise fragments = [1-3] [4-6] end` (1-based atom indices)");
        }
        return Ok(());
    };
    if !requested {
        bail!("`@counterpoise` sets up the counterpoise job; add `todo = counterpoise`");
    }
    if !section.entries.contains_key("fragments") {
        bail!("`@counterpoise` needs `fragments = [1-3] [4-6]` (1-based atom indices, every atom in one fragment)");
    }
    for (key, value) in &section.entries {
        let flag = match key.as_str() {
            "fragments" => "--counterpoise",
            "charges" => "--counterpoise-charges",
            "multiplicities" => "--counterpoise-multiplicities",
            _ => bail!("unknown `@counterpoise` keyword `{key}` (fragments, charges, multiplicities)"),
        };
        push_cli_value(arguments, flag, value);
    }
    Ok(())
}

fn append_scan_section(input: &BehemothInput, arguments: &mut Vec<String>) -> Result<()> {
    let Some(section) = input.section("scan") else {
        return Ok(());
    };
    for (key, value) in &section.entries {
        let flag = match key.as_str() {
            "coordinate" | "type" => "--scan-coordinate",
            "atoms" => "--scan-atoms",
            "start" => "--scan-start",
            "end" => "--scan-end",
            "points" | "npoints" => "--scan-points",
            "mode" => "--scan-mode",
            "max_cycles" | "max_steps" => "--scan-max-cycles",
            "move_fragment" => "--scan-move-fragment",
            "bond_motion" => "--scan-bond-motion",
            "coordinates" => "--opt-coord",
            "stop_on_failure" => "--scan-stop-on-failure",
            "constraints" | "fixed_coordinates" => "--scan-constraints",
            _ => bail!("unknown `@scan` keyword `{key}`"),
        };
        push_cli_value(arguments, flag, value);
    }
    Ok(())
}

fn append_md_section(input: &BehemothInput, arguments: &mut Vec<String>) -> Result<()> {
    let Some(section) = input.section("mdrun") else {
        return Ok(());
    };
    let ensemble = section
        .entries
        .get("ensemble")
        .map(String::as_str)
        .unwrap_or("NVE");
    push_cli_value(arguments, "--moldyn", ensemble);
    let timestep = section
        .entries
        .get("timestep")
        .or_else(|| section.entries.get("timestep_fs"))
        .map(|value| parse_fs_quantity(value, "MD timestep"))
        .transpose()?
        .unwrap_or(0.5);
    push_cli_value(arguments, "--timestep_fs", &timestep.to_string());

    let explicit_steps = section
        .entries
        .get("steps")
        .or_else(|| section.entries.get("maxstep"));
    let duration = section.entries.get("time");
    if explicit_steps.is_some() && duration.is_some() {
        bail!("use either `steps` or `time` in `@mdrun`, not both");
    }
    if let Some(steps) = explicit_steps {
        push_cli_value(arguments, "--maxstep", steps);
    } else if let Some(duration) = duration {
        let duration = parse_fs_quantity(duration, "MD time")?;
        if duration <= 0.0 || timestep <= 0.0 {
            bail!("MD time and timestep must be positive");
        }
        let steps = (duration / timestep).round() as usize;
        if steps == 0 || ((steps as f64 * timestep - duration) / timestep).abs() > 1.0e-8 {
            bail!("MD time {duration} fs is not an integer multiple of timestep {timestep} fs");
        }
        push_cli_value(arguments, "--maxstep", &steps.to_string());
    }

    for (key, flag) in [
        ("integrator", "--integrator"),
        ("initial_temperature", "--init_temp"),
        ("init_temp", "--init_temp"),
        ("temperature", "--NVT_temp"),
        ("target_temperature", "--NVT_temp"),
        ("thermostat", "--NVT_thermostat"),
        ("thermostat_parameter", "--NVT_termostat_parameter"),
        ("trajectory_interval", "--trajectory-interval"),
        ("md_scf_guess", "--md-scf-guess"),
        ("tddft_guess", "--md-tddft-guess"),
        ("grid_freeze", "--md-grid-freeze"),
        ("frame_interval", "--trajectory-interval"),
        ("print_interval", "--md-print-interval"),
        ("print_every", "--md-print-interval"),
    ] {
        if let Some(value) = section.entries.get(key) {
            push_cli_value(arguments, flag, value);
        }
    }
    const KNOWN: &[&str] = &[
        "ensemble",
        "timestep",
        "timestep_fs",
        "steps",
        "maxstep",
        "time",
        "integrator",
        "initial_temperature",
        "init_temp",
        "temperature",
        "target_temperature",
        "thermostat",
        "thermostat_parameter",
        "trajectory_interval",
        "frame_interval",
        "md_scf_guess",
        "tddft_guess",
        "grid_freeze",
        "print_interval",
        "print_every",
    ];
    for key in section.entries.keys() {
        if !KNOWN.contains(&key.as_str()) {
            bail!("unknown `@mdrun` keyword `{key}`");
        }
    }
    Ok(())
}

fn parse_fs_quantity(value: &str, label: &str) -> Result<f64> {
    let normalized = value.trim().to_ascii_lowercase();
    let number = normalized.strip_suffix("fs").unwrap_or(&normalized).trim();
    number
        .parse::<f64>()
        .with_context(|| format!("invalid {label} `{value}`; values are in fs"))
}

fn grid_from_input(input: &BehemothInput) -> Result<(MolecularGridOptions, Option<behemoth::correlation::dft::CorrectedGrid>)> {
    use behemoth::correlation::dft::CorrectedGrid;
    let Some(section) = input.section("grid") else {
        return Ok((MolecularGridOptions::default(), None));
    };
    let mut grid = if let Some(level) = section.entries.get("level") {
        let level = match level.trim().to_ascii_lowercase().as_str() {
            "1" | "coarse" => GridLevel::Coarse,
            "2" | "economy" => GridLevel::Economy,
            "3" | "standard" => GridLevel::Standard,
            "4" | "fine" => GridLevel::Fine,
            _ => bail!("unknown DFT grid level `{level}`; use coarse/economy/standard/fine"),
        };
        MolecularGridOptions::from_level(level)
    } else {
        MolecularGridOptions::default()
    };
    if let Some(value) = section.entries.get("radial_points") {
        grid.radial_points = value.parse()?;
    }
    if let Some(value) = section.entries.get("angular_points") {
        grid.angular_points = value.parse()?;
    }
    if let Some(value) = section.entries.get("weight_cutoff") {
        grid.weight_cutoff = value.parse()?;
    }
    let pruning = section
        .entries
        .get("pruning")
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "amg".to_string());
    grid.pruning = match pruning.as_str() {
        "none" | "unpruned" => GridPruning::None,
        "tight_adaptive" | "core_pruned" | "multizone" | "multizone_light"
        | "multizone_loose" => {
            for key in [
                "pruning_tolerance",
                "minimum_angular_points",
                "inner_threshold",
                "outer_threshold",
            ] {
                ensure!(
                    !section.entries.contains_key(key),
                    "`{key}` does not apply to `pruning = {pruning}`; it uses a fixed shell schedule"
                );
            }
            match pruning.as_str() {
                "core_pruned" => GridPruning::CorePruned,
                "multizone" => GridPruning::Multizone,
                "multizone_light" => GridPruning::MultizoneLight,
                "multizone_loose" => GridPruning::MultizoneLoose,
                _ => GridPruning::TightAdaptive,
            }
        }
        "adaptive" => GridPruning::Adaptive {
            tolerance: section
                .entries
                .get("pruning_tolerance")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(1.0e-6),
            minimum_angular_points: section
                .entries
                .get("minimum_angular_points")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(50),
        },
        "amg" | "molpro" | "adaptive_molpro" => {
            for key in ["inner_threshold", "outer_threshold"] {
                ensure!(
                    !section.entries.contains_key(key),
                    "`{key}` does not apply to `pruning = {pruning}`; it selects orders from a model integrand, not a radius window"
                );
            }
            // `pruning_tolerance` is Molpro's T_grid here; the per-shell
            // angular threshold is one tenth of it, as in Molpro. The default
            // is tighter than Molpro's 1e-6 for the reasons given at
            // `GridPruning::amg_default`.
            GridPruning::Amg {
                threshold: section
                    .entries
                    .get("pruning_tolerance")
                    .map(|value| value.parse())
                    .transpose()?
                    .unwrap_or(1.0e-10),
                minimum_angular_points: section
                    .entries
                    .get("minimum_angular_points")
                    .map(|value| value.parse())
                    .transpose()?
                    .unwrap_or(26),
                valence_floor: match section.entries.get("amg_valence_floor") {
                    None => None,
                    Some(value) if matches!(value.trim().to_ascii_lowercase().as_str(), "none" | "off" | "false") => None,
                    Some(value) => Some(value.parse::<f64>().map_err(|_| {
                        anyhow::anyhow!("`amg_valence_floor` must be a radius factor in Bragg-Slater units or `none`, not `{value}`")
                    })?),
                },
                valence_floor_hydrogen: match section.entries.get("amg_valence_floor_h") {
                    None => None,
                    Some(value) if matches!(value.trim().to_ascii_lowercase().as_str(), "none" | "off" | "false") => None,
                    Some(value) => Some(value.parse::<f64>().map_err(|_| {
                        anyhow::anyhow!("`amg_valence_floor_h` must be a radius factor in Bragg-Slater units or `none`, not `{value}`")
                    })?),
                },
                freeze: section
                    .entries
                    .get("amg_freeze")
                    .map(|value| parse_bool_keyword("amg_freeze", value))
                    .transpose()?
                    .unwrap_or(true),
            }
        }
        "static" | "static_threshold" => GridPruning::StaticThreshold {
            inner_threshold: section
                .entries
                .get("inner_threshold")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(0.3),
            outer_threshold: section
                .entries
                .get("outer_threshold")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(4.0),
            minimum_angular_points: section
                .entries
                .get("minimum_angular_points")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(86),
        },
        _ => bail!("unknown grid pruning mode `{pruning}`"),
    };
    if !matches!(grid.pruning, GridPruning::Amg { .. }) {
        for key in ["amg_valence_floor", "amg_valence_floor_h", "amg_freeze"] {
            ensure!(
                !section.entries.contains_key(key),
                "`{key}` applies only to `pruning = amg`, not to `pruning = {pruning}`"
            );
        }
    }
    const KNOWN: &[&str] = &[
        "level",
        "corrected",
        "compact_radial_points",
        "compact_angular_points",
        "radial_points",
        "angular_points",
        "weight_cutoff",
        "pruning",
        "pruning_tolerance",
        "minimum_angular_points",
        "inner_threshold",
        "outer_threshold",
        "amg_valence_floor",
        "amg_valence_floor_h",
        "amg_freeze",
    ];
    for key in section.entries.keys() {
        if !KNOWN.contains(&key.as_str()) {
            bail!("unknown `@grid` keyword `{key}`");
        }
    }
    grid.validate()?;
    // Keep this separate from the parent rule. Explicit small orders never
    // turn the algorithm on implicitly or replace a requested parent level.
    let enabled = section.entries.get("corrected")
        .map(|s| parse_bool_keyword("corrected", s)).transpose()?.unwrap_or(false);
    let correction = match (
        enabled,
        section.entries.get("compact_radial_points"),
        section.entries.get("compact_angular_points"),
    ) {
        (false, None, None) => None,
        (false, _, _) => bail!("compact grid orders require `@grid corrected = true`"),
        (true, None, None) => Some(CorrectedGrid::Auto),
        (true, Some(r), Some(a)) => Some(CorrectedGrid::Fixed {
            radial_points: r.parse().context("invalid compact_radial_points")?,
            angular_points: a.parse().context("invalid compact_angular_points")?,
        }),
        _ => bail!("provide both compact_radial_points and compact_angular_points or omit both"),
    };
    if let Some(policy) = correction {
        policy.compact_rule(&grid, input.geometry.elements.len())?;
    }
    Ok((grid, correction))
}

/// Reject requests that would run a different SCF driver or silently ignore
/// the corrected ground-state solver. Evaluated after all input sections.
fn validate_corrected_grid(cli: &Cli) -> Result<()> {
    use behemoth::correlation::double_hybrid::DoubleHybridMethod;
    if cli.corrected_grid.is_none() {
        return Ok(());
    }
    ensure!(cli.method == MethodChoice::Rks && cli.multiplicity == 1
        && cli.nao.species_dir.is_none() && cli.lattice.is_none(),
        "@grid corrected requires a closed-shell molecular Gaussian RKS calculation");
    ensure!(!cli.exact_response.enabled && !cli.stda && !cli.stddft && !cli.tda && !cli.rpa
        && !cli.gw.any_requested()
        && !cli.casci && !cli.casscf.enabled && !cli.apsg
        && cli.functional.as_deref().and_then(DoubleHybridMethod::resolve).is_none(),
        "@grid corrected is for ground-state Kohn-Sham DFT without post-SCF or excited-state methods");
    ensure!(!cli.dft_hf_density && !cli.dft_tuning.active() && cli.dft_temperature.is_none()
        && cli.cdft.is_none() && cli.negf.is_none() && !cli.solvation.enabled
        && cli.qmmm.task.is_none() && cli.moldyn.is_none(),
        "@grid corrected requires an ordinary ground-state RKS workflow");
    Ok(())
}

fn parse_bool_keyword(key: &str, value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        other => bail!("`{key}` must be true or false, not `{other}`"),
    }
}

fn encode_atomwise_basis(names: &[String]) -> String {
    if names
        .windows(2)
        .all(|pair| pair[0].eq_ignore_ascii_case(&pair[1]))
    {
        names.first().cloned().unwrap_or_default()
    } else {
        format!("atomwise:{}", names.join("|"))
    }
}

fn apply_casci_section(
    input: &BehemothInput,
    basis_by_atom: Option<&[String]>,
    method: MethodChoice,
    cli: &mut Cli,
) -> Result<()> {
    let Some(section) = input.section("casci") else {
        if cli.casci {
            if cli.casci_electrons.is_none() || cli.casci_orbitals.is_none() {
                bail!("`method = HF CASCI` requires an `@casci` section");
            }
            ensure!(
                input.auxbasis.is_empty(),
                "top-level `auxbasis` requires `@casci integrals = ri|rijk`; it is never a CASCI solver-block keyword"
            );
        }
        return Ok(());
    };
    if !matches!(
        method,
        MethodChoice::Hf
            | MethodChoice::Uhf
            | MethodChoice::Rohf
            | MethodChoice::Rks
            | MethodChoice::Uks
    ) {
        bail!("`@casci` supports method = HF, RHF, ROHF, UHF, RKS, or UKS (UHF remains rejected until its driver uses the spin-resolved adapter)");
    }
    cli.casci = true;
    let active = section.entries.get("active_orbitals");
    let electron_count = section
        .entries
        .get("electron")
        .or_else(|| section.entries.get("electrons"))
        .map(|value| value.parse::<usize>())
        .transpose()?;
    let orbital_count = section
        .entries
        .get("orbital")
        .or_else(|| section.entries.get("orbitals"))
        .map(|value| value.parse::<usize>())
        .transpose()?;
    ensure!(
        electron_count.is_some() == orbital_count.is_some(),
        "`@casci electron` and `orbital` must be supplied together"
    );
    if let (Some(section_electrons), Some(todo_electrons)) = (electron_count, cli.casci_electrons) {
        ensure!(
            section_electrons == todo_electrons,
            "CASCI electron count in `todo` conflicts with `@casci electron`"
        );
    }
    if let (Some(section_orbitals), Some(todo_orbitals)) = (orbital_count, cli.casci_orbitals) {
        ensure!(
            section_orbitals == todo_orbitals,
            "CASCI orbital count in `todo` conflicts with `@casci orbital`"
        );
    }
    cli.casci_electrons = electron_count.or(cli.casci_electrons);
    cli.casci_orbitals = orbital_count.or(cli.casci_orbitals);
    if let (Some(electrons), Some(orbitals)) = (cli.casci_electrons, cli.casci_orbitals) {
        ensure!(electrons > 0, "`@casci electron` must be positive");
        ensure!(orbitals > 0, "`@casci orbital` must be positive");
        ensure!(
            electrons <= 2 * orbitals,
            "CAS({electrons}e,{orbitals}o) contains more electrons than spin orbitals"
        );
    }
    cli.casci_active_orbitals = active
        .map(|value| parse_one_based_orbital_list(value))
        .transpose()?
        .unwrap_or_default();
    validate_casci_active_space_declaration(
        cli.casci_electrons,
        cli.casci_orbitals,
        &cli.casci_active_orbitals,
    )?;

    let spin_sector = section
        .entries
        .get("spin_sector")
        .map(|value| {
            let values = value
                .split(|character: char| character == ',' || character.is_whitespace())
                .filter(|part| !part.is_empty())
                .map(str::parse::<usize>)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            ensure!(
                values.len() == 2,
                "`@casci spin_sector` requires `n_alpha,n_beta`"
            );
            Ok::<_, anyhow::Error>((values[0], values[1]))
        })
        .transpose()?;
    let n_alpha = section
        .entries
        .get("n_alpha")
        .map(|value| value.parse())
        .transpose()?;
    let n_beta = section
        .entries
        .get("n_beta")
        .map(|value| value.parse())
        .transpose()?;
    ensure!(
        spin_sector.is_none() || (n_alpha.is_none() && n_beta.is_none()),
        "use either `spin_sector` or `n_alpha`/`n_beta` in `@casci`, not both"
    );
    ensure!(
        n_alpha.is_some() == n_beta.is_some(),
        "`@casci n_alpha` and `n_beta` must be supplied together"
    );
    cli.casci_spin_sector = spin_sector.or_else(|| n_alpha.zip(n_beta));

    let integral_text = section
        .entries
        .get("integrals")
        .or_else(|| section.entries.get("integral_provider"))
        .map(String::as_str)
        .unwrap_or("exact")
        .trim()
        .to_ascii_lowercase()
        .replace(['-', '_'], "");
    cli.casci_integrals = match integral_text.as_str() {
        "exact" | "fourcenter" => CasciIntegralChoice::Exact,
        "ri" | "df" | "rifit" => CasciIntegralChoice::Ri,
        "rijk" | "jkfit" => CasciIntegralChoice::RiJk,
        _ => bail!("unknown `@casci integrals` value `{integral_text}`; use exact, ri, or rijk"),
    };
    ensure!(
        !section.entries.contains_key("auxiliary_basis")
            && !section.entries.contains_key("auxbasis"),
        "the RI fitting basis cannot be defined inside `@casci`; use the top-level `auxbasis = ...` specification"
    );
    let requested_auxiliary = if input.auxbasis.is_empty() {
        None
    } else {
        Some(
            input
                .auxbasis
                .resolve(&input.geometry.elements, "auxbasis")?,
        )
    };
    cli.casci_auxiliary_basis = match cli.casci_integrals {
        CasciIntegralChoice::Exact => {
            ensure!(
                requested_auxiliary.is_none(),
                "top-level `auxbasis` is only valid when `@casci integrals = ri|rijk`"
            );
            None
        }
        CasciIntegralChoice::Ri => {
            let orbital_bases = basis_by_atom
                .ok_or_else(|| anyhow::anyhow!("RI-CASCI fitting requires an orbital basis"))?;
            let requested = requested_auxiliary
                .unwrap_or_else(|| vec!["auto".to_string(); orbital_bases.len()]);
            let resolved = requested
                .iter()
                .zip(orbital_bases.iter())
                .map(|(auxiliary, orbital)| {
                    if auxiliary.eq_ignore_ascii_case("auto") {
                        auxiliary_basis_for(orbital)
                    } else {
                        Ok(auxiliary.to_ascii_lowercase())
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            Some(encode_atomwise_basis(&resolved))
        }
        CasciIntegralChoice::RiJk => {
            if let Some(requested) = requested_auxiliary {
                let resolved = requested
                    .iter()
                    .map(|auxiliary| {
                        if auxiliary.eq_ignore_ascii_case("auto") {
                            cli.jk_basis.clone()
                        } else {
                            auxiliary.to_ascii_lowercase()
                        }
                    })
                    .collect::<Vec<_>>();
                Some(encode_atomwise_basis(&resolved))
            } else {
                Some(cli.jk_basis.clone())
            }
        }
    };

    cli.casci_solver = match section
        .entries
        .get("solver")
        .map(|value| value.trim().to_ascii_lowercase())
        .as_deref()
        .unwrap_or("davidson")
    {
        "davidson" => CasciSolverChoice::Davidson,
        "dense" | "full" => CasciSolverChoice::Dense,
        other => bail!("unknown `@casci solver` value `{other}`; use davidson or dense"),
    };
    if let Some(value) = section
        .entries
        .get("roots")
        .or_else(|| section.entries.get("n_roots"))
    {
        cli.casci_roots = value.parse()?;
    }
    if let Some(value) = section.entries.get("davidson_tolerance") {
        cli.casci_davidson_tolerance = value.parse()?;
    }
    if let Some(value) = section.entries.get("davidson_max_iterations") {
        cli.casci_davidson_max_iterations = value.parse()?;
    }
    if let Some(value) = section.entries.get("davidson_verbose") {
        cli.casci_davidson_verbose = parse_input_bool(value)?;
    }
    if let Some(value) = section.entries.get("leading_determinants") {
        cli.casci_leading_determinants = value.parse()?;
    }
    if let Some(value) = section.entries.get("print") {
        cli.casci_print = parse_input_bool(value)?;
    }
    ensure!(cli.casci_roots > 0, "`@casci roots` must be positive");
    ensure!(
        cli.casci_davidson_tolerance.is_finite() && cli.casci_davidson_tolerance > 0.0,
        "`@casci davidson_tolerance` must be finite and positive"
    );
    ensure!(
        cli.casci_davidson_max_iterations > 0,
        "`@casci davidson_max_iterations` must be positive"
    );

    const KNOWN: &[&str] = &[
        "active_orbitals",
        "electron",
        "electrons",
        "orbital",
        "orbitals",
        "spin_sector",
        "n_alpha",
        "n_beta",
        "integrals",
        "integral_provider",
        "solver",
        "roots",
        "n_roots",
        "davidson_tolerance",
        "davidson_max_iterations",
        "davidson_verbose",
        "leading_determinants",
        "print",
    ];
    for key in section.entries.keys() {
        if !KNOWN.contains(&key.as_str()) {
            bail!("unknown `@casci` keyword `{key}`");
        }
    }
    Ok(())
}

fn parse_one_based_orbital_list(value: &str) -> Result<Vec<usize>> {
    let mut orbitals = Vec::new();
    let trimmed = value.trim();
    let list = if trimmed.starts_with('[') || trimmed.ends_with(']') {
        ensure!(
            trimmed.starts_with('[') && trimmed.ends_with(']'),
            "CASCI active-orbital list has unmatched brackets"
        );
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };
    // `10-12`, `10 - 12` and `10:12` are the same range.
    let list = list.split('-').map(str::trim).collect::<Vec<_>>().join("-");
    for token in list
        .split(|character: char| character == ',' || character.is_whitespace())
        .filter(|token| !token.is_empty())
    {
        if let Some((start, end)) = token.split_once(':').or_else(|| token.split_once('-')) {
            let start = start.parse::<usize>()?;
            let end = end.parse::<usize>()?;
            ensure!(
                start > 0 && end >= start,
                "invalid 1-based CASCI orbital range `{token}`"
            );
            orbitals.extend((start..=end).map(|orbital| orbital - 1));
        } else {
            let orbital = token.parse::<usize>()?;
            ensure!(
                orbital > 0,
                "CASCI input orbital indices are 1-based; zero is invalid"
            );
            orbitals.push(orbital - 1);
        }
    }
    ensure!(!orbitals.is_empty(), "CASCI active-orbital list is empty");
    let mut sorted = orbitals.clone();
    sorted.sort_unstable();
    ensure!(
        !sorted.windows(2).any(|pair| pair[0] == pair[1]),
        "CASCI active-orbital list contains a duplicate"
    );
    Ok(orbitals)
}

fn validate_casci_active_space_declaration(
    electrons: Option<usize>,
    orbitals: Option<usize>,
    active_orbitals: &[usize],
) -> Result<()> {
    ensure!(
        electrons.is_some() && orbitals.is_some(),
        "CASCI always requires its active-space size: use `method = HF CASCI[Ne,Mo]`, or use `method = HF CASCI` with `electron(s) = N` and `orbital(s) = M` in `@casci`; `active_orbitals` only overrides which M orbitals are selected"
    );
    if !active_orbitals.is_empty() {
        let requested_orbitals = orbitals.expect("CASCI orbital count was required above");
        ensure!(
            active_orbitals.len() == requested_orbitals,
            "`@casci active_orbitals` contains {} MOs, but CASCI requests {requested_orbitals} active orbitals",
            active_orbitals.len()
        );
    }
    Ok(())
}

impl Cli {
    pub(crate) fn from_input_file(path: &str) -> Result<Self> {
        Self::from_native_input(path, BehemothInput::parse_file(path)?)
    }

    /// The ordinary input schema also accepts a response on the todo line.
    /// After that schema resolves the spin channel and TDA flag, move just
    /// the response tokens to the method declaration in memory. Keep the
    /// original path, basis selectors, relative files and all method blocks.
    pub(crate) fn from_response_file(path: &str, tda: bool) -> Result<Self> {
        let mut input = BehemothInput::parse_file(path)?;
        for key in ["method", "todo"] {
            if let Some(value) = input.values.get_mut(key) {
                let kept: Vec<_> = value.split(|c: char| c.is_whitespace() || c == ',')
                    .filter(|s| !s.is_empty())
                    .filter(|word| !matches!(
                        word.to_ascii_lowercase().replace(['-', '_'], "").as_str(),
                        "tdhf" | "tda" | "cis" | "tddft" | "tdhftda" | "tddfttda"
                    ))
                    .collect();
                *value = kept.join(" ");
            }
        }
        if input.value("todo") == Some("") {
            input.values.remove("todo");
        }
        let method = input.values.get_mut("method").context("missing response reference")?;
        method.push_str(if tda { " TDDFT-TDA" } else { " TDDFT" });
        Self::from_native_input(path, input)
    }

    /// Apply the regular file parser and the method-specific checks once.
    fn from_native_input(path: &str, mut input: BehemothInput) -> Result<Self> {
        let pair_fit = input.correlation_fitting()?;
        if let Some((block, _)) = pair_fit {
            // The typed driver selector consumes this one block setting.
            input.sections.get_mut(block).expect("checked correlation block").entries.remove("ri_aux");
        }
        super::method_blocks::expand_method_blocks(&mut input)?;
        validate_input_keywords(&input)?;

        // A purely classical run has no electronic method to name. `method`
        // stays required everywhere else, because omitting it anywhere else is
        // a mistake rather than a statement. `MM` is accepted as an explicit
        // spelling for people who prefer to say it outright.
        let classical = input.geometry.elements.is_empty();
        let method_text = match input.value("method") {
            Some(text) if text.trim().eq_ignore_ascii_case("mm") || text.trim().eq_ignore_ascii_case("none") => {
                ensure!(classical, "`method = MM` is for a classical solvent run; this input has a QM solute");
                "XTB"
            }
            Some(text) => text,
            None if classical => "XTB",
            None => bail!("Behemoth input requires `method = ...`"),
        };
        let explicit_functional = input.value("functional");
        let (fit, jk_basis) = input.scf_fitting()?;
        let method_declaration = parse_fitted_method_declaration(
            method_text,
            explicit_functional,
            fit.or(jk_basis.map(|_| true)),
            pair_fit,
        )?;
        let method = method_declaration.method;
        let functional = method_declaration.functional.as_deref();

        let endpoint_reactant = input
            .value("xyz_reactant")
            .or_else(|| input.value("xyzreactant"));
        let endpoint_product = input
            .value("xyz_product")
            .or_else(|| input.value("xyzproduct"));
        let mut arguments = vec![
            "--method".to_string(),
            method_declaration.cli_method.clone(),
        ];
        arguments.extend(method_declaration.method_arguments.iter().cloned());
        if let (Some(reactant), Some(product)) = (endpoint_reactant, endpoint_product) {
            let resolve = |value: &str| {
                let requested = PathBuf::from(value);
                if requested.is_absolute() {
                    requested
                } else {
                    input
                        .source_path
                        .parent()
                        .unwrap_or_else(|| std::path::Path::new("."))
                        .join(requested)
                }
            };
            push_cli_value(
                &mut arguments,
                "--xyz_reactant",
                &resolve(reactant).to_string_lossy(),
            );
            push_cli_value(
                &mut arguments,
                "--xyz_product",
                &resolve(product).to_string_lossy(),
            );
        } else {
            push_cli_value(&mut arguments, "--xyz", path);
        }
        if let Some(functional) = functional {
            push_cli_value(&mut arguments, "--functional", functional);
        }
        if let Some(dispersion) = input.value("dispersion").or_else(|| input.value("disp")) {
            push_cli_value(&mut arguments, "--dispersion", dispersion);
        }
        if input
            .value("d3_atm")
            .map(parse_input_bool)
            .transpose()?
            .unwrap_or(false)
        {
            arguments.push("--d3-atm".to_string());
        }
        if let Some(gcp) = input.value("gcp") {
            push_cli_value(&mut arguments, "--gcp", gcp);
        }
        for (keyword, flag) in [
            ("memory", "--memory"),
            ("max_memory", "--memory"),
            ("nproc", "--nproc"),
            ("charge", "--charge"),
            ("multi", "--multi"),
            ("multiplicity", "--multi"),
            ("electronic_levels", "--electronic-levels"),
            ("verbosity", "--verbosity"),
            ("spinpol", "--spinpol"),
            ("electric_field", "--electric-field"),
        ] {
            if let Some(value) = input.value(keyword) {
                push_cli_value(&mut arguments, flag, value);
            }
        }

        for (keyword, flag) in [("point_charges", "--point-charges"), ("pcgrad", "--pcgrad")] {
            if let Some(value) = input.value(keyword) {
                let requested = PathBuf::from(value);
                let resolved = if requested.is_absolute() {
                    requested
                } else {
                    input
                        .source_path
                        .parent()
                        .unwrap_or_else(|| std::path::Path::new("."))
                        .join(requested)
                };
                push_cli_value(&mut arguments, flag, &resolved.to_string_lossy());
            }
        }

        if let Some(reference) = &method_declaration.reference_two_electron {
            push_cli_value(&mut arguments, "--two-electron", reference);
        }
        if let Some(name) = jk_basis {
            push_cli_value(&mut arguments, "--jk-basis", name);
        }
        if let Some(source) = input.value("stda_orbitals") {
            push_cli_value(&mut arguments, "--stda-orbitals", source);
        }
        if let Some(roots) = input
            .value("stddft_roots")
            .or_else(|| input.value("stda_roots"))
        {
            push_cli_value(&mut arguments, "--stddft-roots", roots);
        }
        if let Some(damping) = input.value("stddft_damping") {
            push_cli_value(&mut arguments, "--stddft-damping", damping);
        }
        if let Some(y_j) = input.value("stddft_yj") {
            push_cli_value(&mut arguments, "--stddft-yj", y_j);
        }
        if let Some(y_k) = input.value("stddft_yk") {
            push_cli_value(&mut arguments, "--stddft-yk", y_k);
        }
        if let Some(emax) = input.value("stddft_emax") {
            push_cli_value(&mut arguments, "--stddft-emax", emax);
        }
        if let Some(executable) = input.value("xtb4stda_executable") {
            let requested = PathBuf::from(executable);
            let resolved = if requested.is_absolute() {
                requested
            } else {
                input
                    .source_path
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."))
                    .join(requested)
            };
            push_cli_value(
                &mut arguments,
                "--xtb4stda-executable",
                &resolved.to_string_lossy(),
            );
        }

        // A lattice is what makes a calculation periodic; there is no separate
        // `periodic = true`, because a cell with nothing to do and a periodic
        // request with no cell are both states worth making unrepresentable.
        // `cell` is accepted as the orthorhombic spelling of the same thing.
        if let Some(lattice) = input.value("lattice").or_else(|| input.value("cell")) {
            push_cli_value(&mut arguments, "--lattice", lattice);
        }
        if let Some(mesh) = input.value("kmesh").or_else(|| input.value("kpoints")) {
            push_cli_value(&mut arguments, "--kmesh", mesh);
        }
        if let Some(units) = input.value("lattice_units") {
            push_cli_value(&mut arguments, "--lattice-units", units);
        }
        if let Some(cutoff) = input.value("periodic_overlap_cutoff") {
            push_cli_value(&mut arguments, "--periodic-overlap-cutoff", cutoff);
        }
        if let Some(cutoff) = input.value("periodic_repulsion_cutoff") {
            push_cli_value(&mut arguments, "--periodic-repulsion-cutoff", cutoff);
        }
        if let Some(cutoff) = input.value("periodic_dispersion_cutoff") {
            push_cli_value(&mut arguments, "--periodic-dispersion-cutoff", cutoff);
        }
        if let Some(target) = input.value("relax") {
            push_cli_value(&mut arguments, "--relax", target);
        }
        if let Some(pressure) = input.value("pressure") {
            push_cli_value(&mut arguments, "--pressure", pressure);
        }
        if let Some(todo) = input.value("todo") {
            append_todo_arguments(todo, &mut arguments)?;
        }
        // `@tddft roots`: the exact-response root count. Routed AFTER the
        // method and `todo` flags exist (emission and MECI switch the
        // response on too), and refused rather than dropped without one: it
        // used to be checked before they existed and fell back to 5 roots.
        if let Some(value) = input.value("tddft_roots") {
            let wants_tddft = arguments.iter().any(|argument| {
                argument.starts_with("--tddft")
                    || matches!(argument.as_str(), "--stddft" | "--spin-flip" | "--emission" | "--opt-meci")
            });
            ensure!(
                wants_tddft,
                "`@tddft roots` needs an excited-state method on the method line (TDDFT, TDDFT-TDA, \
                 spin-flip) or `todo = emission` / `MECI`; BSE takes `roots` in @bse"
            );
            push_cli_value(&mut arguments, "--tddft-roots", value);
        }
        super::qmmm::append_section_arguments(&input, &mut arguments)?;
        // `emission_skip_frequencies` is a switch rather than a setting, so it
        // emits its flag only when true instead of passing a value through.
        if let Some(value) = input
            .value("emission_skip_zero_point")
            .or_else(|| input.value("emission_skip_frequencies"))
        {
            if parse_input_bool(value)? {
                arguments.push("--emission-skip-zero-point".to_string());
            }
        }
        // pCCD is orbital-optimised and frozen-core by default, matching
        // PyBEST; both keywords exist to opt out of those, not into them.
        if let Some(value) = input
            .value("pccd_orbital_optimisation")
            .or_else(|| input.value("pccd_orbital_optimization"))
        {
            if !parse_input_bool(value)? {
                arguments.push("--no-pccd-orbital-optimisation".to_string());
            }
        }
        for (key, flag) in [
            ("unoslgpt_state", "--unoslgpt-state"),
            ("unoslgpt_threshold", "--unoslgpt-threshold"),
            ("unoslgpt_orbitals", "--unoslgpt-orbitals"),
            ("unoslgpt_virtual", "--unoslgpt-virtual"),
            ("unoslgpt_frozen_core", "--unoslgpt-frozen-core"),
            ("unoslgpt_integrals", "--unoslgpt-integrals"),
            ("unoslgpt_aux", "--unoslgpt-aux"),
            ("unoslgpt_cholesky_threshold", "--unoslgpt-cholesky-threshold"),
        ] {
            // `@unoslgpt state = triplet` or top-level `unoslgpt_state = triplet`.
            let in_section = input
                .section("unoslgpt")
                .and_then(|section| section.entries.get(key.trim_start_matches("unoslgpt_")));
            if let Some(value) = in_section.map(String::as_str).or_else(|| input.value(key)) {
                push_cli_value(&mut arguments, flag, value);
            }
        }
        if let Some(section) = input.section("unoslgpt") {
            for name in section.entries.keys() {
                if !matches!(
                    name.as_str(),
                    "state" | "threshold" | "orbitals" | "virtual" | "frozen_core" | "integrals" | "aux"
                        | "cholesky_threshold"
                ) {
                    bail!("unknown `@unoslgpt` keyword `{name}`");
                }
            }
        }
        if let Some(section) = input.section("crossing") {
            ensure!(arguments.iter().any(|a| a=="--mecp"),"@crossing requires todo = MECP");
            for (key,value) in &section.entries {
                push_cli_value(&mut arguments, &format!("--crossing-{}", key.replace('_', "-")), value);
            }
        }
        if let Some(section) = input.section("adiabatic") {
        ensure!(arguments.iter().any(|a| a=="--adiabatic"),"@adiabatic requires todo = Adiabatic");
        for (key,value) in &section.entries {
            match key.as_str() {
                "root" | "roots" | "ground" | "follow" | "max_cycles" | "excited_guess" =>
                    push_cli_value(&mut arguments, &format!("--adiabatic-{}", key.replace('_', "-")), value),
                _ => bail!("unknown electronic @adiabatic keyword {key}. Use root, roots, ground, follow, max_cycles or excited_guess"),
            }
        }
    }
    if let Some(value) = input.value("pccd_frozen_core") {
            let trimmed = value.trim().to_ascii_lowercase();
            match trimmed.as_str() {
                "auto" | "automatic" | "true" | "yes" | "on" => {}
                "none" | "all-electron" | "all_electron" | "false" | "no" | "off" => {
                    arguments.push("--pccd-all-electron".to_string());
                }
                _ => push_cli_value(&mut arguments, "--pccd-frozen-core", value),
            }
        }
        if let Some(value) = input.value("mp2_frozen_core") {
            push_cli_value(&mut arguments, "--mp2-frozen-core", value);
        }
        if let Some(value) = input.value("double_hybrid_frozen_core") {
            push_cli_value(&mut arguments, "--double-hybrid-frozen-core", value);
        }
        for key in ["aux", "freeze_parent", "amplitudes", "direct_os", "direct_ss", "indirect_os", "indirect_ss"] {
            if let Some(value) = input.value(&format!("double_hybrid_{key}")) {
                push_cli_value(&mut arguments, &format!("--double-hybrid-{}",key.replace('_', "-")), value);
            }
        }
        if let Some(value) = input.value("dft_density") {
            push_cli_value(&mut arguments, "--dft-density", value);
        }
        for key in ["dft_omega", "dft_tune", "dft_omega_min", "dft_omega_max",
            "dft_omega_tolerance", "dft_cation_multiplicity", "dft_temperature", "dft_cholesky_threshold"] {
            if let Some(value) = input.value(key) {
                push_cli_value(&mut arguments, &format!("--{}", key.replace('_', "-")), value);
            }
        }
        if let Some(value) = input.value("pccd_frozen_virtual") {
            push_cli_value(&mut arguments, "--pccd-frozen-virtual", value);
        }
        if let Some(value) = input.value("pccd_aux") {
            push_cli_value(&mut arguments, "--pccd-aux", value);
        }
        // CCSD is frozen-core by default; `@ccsd frozen_core = none` opts out.
        // The integrals come from the method name (RI-/CD-), the RI basis
        // from `auxbasis`.
        for keyword in [
            "cc2_roots",
            "cc2_root",
            "cc2_spin",
            "cc2_tolerance",
            "cc2_pole_tolerance",
            "cc2_max_iterations",
            "cc2_frozen_core",
            "adc2_roots",
            "adc2_root",
            "adc2_spin",
            "adc2_tolerance",
            "adc2_pole_tolerance",
            "adc2_max_iterations",
            "adc2_frozen_core",
            "eom_roots",
            "eom_root",
            "eom_spin",
            "eom_algorithm",
            "eom_tolerance",
            "eom_max_iterations",
            "eom_frozen_core",
            "ccsd_frozen_core",
            "ccsd_cholesky_threshold",
            "ccsd_max_iterations",
            "ccsd_energy_tolerance",
            "ccsd_amplitude_tolerance",
            "ccsd_ladder",
            "ccsd_triples",
        ] {
            if let Some(value) = input.value(keyword) {
                push_cli_value(&mut arguments, &format!("--{}", keyword.replace('_', "-")), value);
            }
        }
        if let Some(value) = input.value("hessian_method") {
            push_cli_value(&mut arguments, "--hessian-method", value);
        }
        if let Some(path) = input.value("save_modes") {
            push_cli_value(&mut arguments, "--save-modes", path);
        }
        if let Some(value) = input.value("hessian_cutoff") {
            push_cli_value(&mut arguments, "--hessian-cutoff", value);
        }
        // These are static-kernel BSE properties at the input geometry.
        for (key, flag) in [("bse_polarizability", "--bse-polarizability"), ("bse_c6", "--bse-c6")] {
            if let Some(value) = input.value(key) {
                if parse_input_bool(value)? {
                    arguments.push(flag.to_string());
                }
            }
        }
        // Off by default: the Pipek-Mezey localization behind the chemical
        // labels costs several seconds, often more than the BSE itself.
        if let Some(value) = input
            .value("bse_chemical_labels")
        {
            if parse_input_bool(value)? {
                arguments.push("--bse-chemical-labels".to_string());
            }
        }
        // The same labels for sTDA / sTD-DFT: 6.6 of 6.6 s on propanal and
        // about 1000 s on dHPALD, against milliseconds for the response.
        if let Some(value) = input
            .value("stda_chemical_labels")
        {
            if parse_input_bool(value)? {
                arguments.push("--stda-chemical-labels".to_string());
            }
        }
        if let Some(value) = input
            .value("bse_dynamical")
            .or_else(|| input.value("bse_dynamic"))
        {
            if parse_input_bool(value)? {
                arguments.push("--bse-dynamical".to_string());
            }
        }
        for (keyword, flag) in [
            ("tddft_root", "--tddft-root"),
            ("tddft_follow_root", "--tddft-follow-root"),
            ("tddft_follow_read", "--tddft-follow-read"),
            ("tddft_follow_write", "--tddft-follow-write"),
            ("emission_hessian_step", "--emission-hessian-step"),
            ("emission_resolution", "--emission-resolution"),
            ("emission_quanta", "--emission-quanta"),
            ("meci_lower", "--meci-lower"),
            ("meci_upper", "--meci-upper"),
            ("meci_gap", "--meci-gap"),
            ("tddft_solver", "--tddft-solver"),
            ("tddft_hessian_solver", "--tddft-hessian-solver"),
            ("tddft_degenerate_roots", "--tddft-degenerate-roots"),
            ("tddft_spin", "--tddft-spin"),
            ("tddft_tolerance", "--tddft-tolerance"),
            ("tddft_grad_tolerance", "--tddft-grad-tolerance"),
            ("tddft_zvector_tolerance", "--tddft-zvector-tolerance"),
            ("tddft_maxiter", "--tddft-maxiter"),
            ("tddft_aux", "--tddft-aux"),
            ("gw_frozen_core", "--gw-frozen-core"),
            ("gw_frozen_virtual", "--gw-frozen-virtual"),
            // MolGW spells the same four knobs ncoreg/nvirtualg for the
            // Green's function and ncorew/nvirtualw for the screening; both
            // spellings are accepted so a MolGW input can be transcribed.
            ("gw_ncoreg", "--gw-frozen-core"),
            ("gw_nvirtualg", "--gw-frozen-virtual"),
            ("bse_spin", "--bse-spin"),
            ("bse_roots", "--bse-roots"),
            ("bse_mp2_fit_lambda", "--bse-mp2-fit-lambda"),
            ("bse_imaginary_frequencies", "--bse-imaginary-frequencies"),
            ("frontier_orbitals", "--frontier-orbitals"),
            ("orbital_window", "--frontier-orbitals"),
            ("bse_nroots", "--bse-roots"),

            ("gw_screening_frozen_core", "--gw-screening-frozen-core"),
            ("gw_screening_frozen_virtual", "--gw-screening-frozen-virtual"),
            ("gw_ncorew", "--gw-screening-frozen-core"),
            ("gw_nvirtualw", "--gw-screening-frozen-virtual"),
            ("gw_virtual_cutoff", "--gw-virtual-cutoff"),
            ("gw_screening_virtual_cutoff", "--gw-screening-virtual-cutoff"),
            ("gw_eta", "--gw-eta"),
            ("gw_broadening", "--gw-eta"),
            ("gw_solver", "--gw-solver"),
            ("gw_scan_window", "--gw-scan-window"),
            ("gw_scan_step", "--gw-scan-step"),
            ("gw_weight_warning", "--gw-weight-warning"),
            ("gw_aux", "--gw-aux"),
            ("gw_state", "--gw-state"),
            ("gw_qp_window", "--gw-qp-window"),
            ("gw_qp_min_weight", "--gw-qp-min-weight"),
            ("gw_regularization", "--gw-regularization"),
            ("gw_orbital", "--gw-orbital"),
            ("gw_ground", "--gw-ground"),
            ("gw_cholesky_threshold", "--gw-cholesky-threshold"),
            ("bse_root", "--bse-root"),
            ("bse_follow", "--bse-follow"),
            ("gw_quadrature_points", "--gw-quadrature-points"),
            ("gw_quadrature_scale", "--gw-quadrature-scale"),
            ("acfd_kernel", "--acfd-kernel"),
            ("acfd_nodes", "--acfd-nodes"),
            ("ring_orders", "--ring-orders"),
            ("ring_frequency_points", "--ring-frequency-points"),
            ("ring_frequency_scale", "--ring-frequency-scale"),
            ("ring_grid_check", "--ring-grid-check"),
            ("ring_map_order", "--ring-map-order"),
            ("ring_dense_max", "--ring-dense-max"),
            ("ring_recursion_max", "--ring-recursion-max"),
            ("ring_recursion_order", "--ring-recursion-order"),
            ("ring_cycle_order", "--ring-cycle-order"),
        ] {
            if let Some(value) = input.value(keyword) {
                push_cli_value(&mut arguments, flag, value);
            }
        }
        // `tddft_integrals` selects the source by name rather than by a bare
        // switch, so an input file states the choice explicitly and a reader
        // does not have to know which default applies.
        // `gw_screening` names the screening rather than toggling a switch,
        // so an input file states the choice and a reader need not know which
        // default applies.
        if let Some(value) = input.value("gw_self_energy") {
            match value.trim().to_ascii_lowercase().as_str() {
                "spectral" | "sum" | "poles" => {}
                "contour" | "cd" | "contour_deformation" => {
                    arguments.push("--gw-contour".to_string())
                }
                other => bail!(
                    "unknown `gw_self_energy` value `{other}`; use spectral (the default), \
                     or contour"
                ),
            }
        }
        for (keyword, flag) in super::casscf::INPUT_KEYWORDS.iter().chain(super::ac::INPUT_KEYWORDS.iter()) {
            if let Some(value) = input.value(keyword) {
                arguments.push(flag.to_string());
                arguments.push(value.trim().to_string());
            }
        }
        for (keyword, flag) in [
            ("gw_sc_iterations", "--gw-sc-iterations"),
            ("gw_sc_threshold", "--gw-sc-threshold"),
            ("gw_sc_diis", "--gw-sc-diis"),
            ("gw_sc_damping", "--gw-sc-damping"),
            ("gw_qs_regularization", "--gw-qs-regularization"),
            ("gw_srg_flow", "--gw-srg-flow"),
            ("gw_sc_satellite_weight", "--gw-sc-satellite-weight"),
        ] {
            if let Some(value) = input.value(keyword) {
                arguments.push(flag.to_string());
                arguments.push(value.trim().to_string());
            }
        }
        if let Some(value) = input.value("rpa_spin") {
            arguments.push("--rpa-spin".to_string());
            arguments.push(value.trim().to_string());
        }
        if let Some(value) = input.value("gw_integrals") {
            match value.trim().to_ascii_lowercase().as_str() {
                "fitted" | "ri" | "df" | "rifit" => arguments.push("--gw-ri".to_string()),
                "cholesky" | "cd" | "pivoted_cholesky" => arguments.push("--gw-cholesky".to_string()),
                "exact" | "conventional" => {}
                other => bail!(
                    "unknown `gw_integrals` value `{other}`; use exact (the default), fitted or cholesky"
                ),
            }
        }
        if let Some(value) = input.value("gw_screening") {
            match value.trim().to_ascii_lowercase().as_str() {
                "rpa" | "drpa" | "full" => {}
                "tda" | "tda_w" | "tdaw" => arguments.push("--gw-screening-tda".to_string()),
                other => bail!(
                    "unknown `gw_screening` value `{other}`; use rpa (the default) or tda"
                ),
            }
        }
        if let Some(value) = input.value("tddft_integrals") {
            match value.trim().to_ascii_lowercase().as_str() {
                "fitted" | "ri" | "rijk" => arguments.push("--tddft-ri".to_string()),
                "exact" => arguments.push("--tddft-exact".to_string()),
                other => bail!(
                    "unknown `tddft_integrals` value `{other}`; use exact or fitted"
                ),
            }
        }
        if input.section("conformer_search").is_some()
            && !arguments.iter().any(|value| value == "--conformer-search")
        {
            arguments.push("--conformer-search".to_string());
        }
        if input.section("casci").is_some() && !arguments.iter().any(|value| value == "--casci") {
            arguments.push("--casci".to_string());
            arguments.push("--energy".to_string());
        }
        if input
            .value("wf2molden")
            .map(parse_input_bool)
            .transpose()?
            .unwrap_or(false)
        {
            arguments.push("--wf2molden".to_string());
        }
        append_scf_section(&input, &mut arguments)?;
        append_opt_section(&input, &mut arguments)?;
        append_scan_section(&input, &mut arguments)?;
        append_md_section(&input, &mut arguments)?;
        append_counterpoise_section(&input, &mut arguments)?;

        let basis_by_atom = if method.requires_ao_basis() {
            if input.basis.is_empty() {
                // A composite functional that is only defined together with
                // one specific basis (B97-3c/def2-mTZVP) supplies it here
                // instead of forcing the user to restate it. HF-3c is a
                // *method*-level composite (there is no `--functional` at
                // all for plain HF), so it is recognized from the method
                // text itself rather than `functional`.
                let default_basis = functional
                    .and_then(super::composite_default_basis)
                    .or_else(|| super::composite_default_basis(&method_declaration.cli_method))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "method {} requires a `basis = ...` assignment",
                            method.name()
                        )
                    })?;
                push_cli_value(&mut arguments, "--basis", default_basis);
                Some(vec![
                    default_basis.to_string();
                    input.geometry.elements.len()
                ])
            } else {
                let resolved = input.basis.resolve(&input.geometry.elements, "basis")?;
                push_cli_value(&mut arguments, "--basis", &resolved[0]);
                Some(resolved)
            }
        } else {
            if !input.basis.is_empty() {
                bail!("`basis` is not used by method {}", method.name());
            }
            None
        };

        // Resolve automatic RI-JK only after the structured SCF overrides,
        // methods and all atom-specific basis choices are available.
        let mut cli = Self::parse_fields(arguments)?;
        ensure!(
            input.value("gw_integrals").is_none() || cli.gw.any_requested(),
            "a screening ri_aux setting requires GW, BSE or RPA"
        );
        // ACFD trace-log, ring moments and some self-energy algorithms
        // require three-index factors. Never silently undo an explicit opt-out.
        if let Some(request) = input.value("gw_integrals") {
            if matches!(request.trim().to_ascii_lowercase().as_str(), "exact" | "conventional") {
                ensure!(
                    !cli.gw.rpa_energy_fitted(),
                    "ri_aux = false cannot supply this GW/RPA route, which requires fitted integrals"
                );
            }
        }
        super::solvation::SolvationCli::apply_section(&input, &mut cli)?;
        cli.xyz_inline = endpoint_reactant
            .is_none()
            .then(|| input.geometry.xyz_angstrom.clone());
        cli.input_source = Some(input.source_path.clone());
        cli.negf = input.section("negf").map(|section| {
            behemoth::transport::calculation_input::NegfInput::from_entries(&section.entries, &input.source_path)
        }).transpose()?;
        if cli.negf.is_some() {
            anyhow::ensure!(matches!(method, MethodChoice::Hf | MethodChoice::Uhf | MethodChoice::Rohf | MethodChoice::Rks | MethodChoice::Uks), "@negf requires an HF or Kohn-Sham reference");
            anyhow::ensure!(cli.nao.species_dir.is_none() && cli.qmmm.task.is_none() && cli.counterpoise.is_none() && cli.lattice.is_none(), "@negf currently requires a molecular Gaussian reference; NAO, QM/MM, counterpoise and periodic drivers do not yet export the required transport reference");
            anyhow::ensure!(!cli.opt && !cli.scan && !cli.gradient && !cli.hessian && !cli.freq && !cli.conformer_search && !cli.emission && cli.moldyn.is_none(), "@negf currently requires a fixed-geometry single-point calculation");
            anyhow::ensure!(!cli.opt_ts && !cli.opt_irc && !cli.opt_spincrossing && !cli.uses_endpoint_geometries(), "@negf cannot accompany a geometry-path calculation; use a fixed junction geometry");
            cli.energy = true;
        }
        cli.basis_by_atom = basis_by_atom.clone();
        (cli.dft_grid, cli.corrected_grid) = grid_from_input(&input)?;
        if let Some(section) = input.section("nlc_grid") {
            ensure!(matches!(method,MethodChoice::Rks|MethodChoice::Uks), "@nlc_grid requires RKS or UKS");
            // Nonlocal pair integration uses an explicit unpruned quadrature.
            // Keep this separate from the denser, independently tunable XC grid.
            for (key,value) in &section.entries {
                match key.as_str() {
                    "radial_points" => cli.nlc_grid.radial_points=value.parse()?,
                    "angular_points" => cli.nlc_grid.angular_points=value.parse()?,
                    _ => bail!("unknown @nlc_grid keyword `{key}`; use radial_points or angular_points"),
                }
            }
            cli.nlc_grid.validate()?;
        }
        cli.grid_explicit = input.section("grid").is_some();
        // The default adaptive pruning picks each shell's angular order from
        // the Becke weights at the current geometry, so the grid itself jumps
        // between nearby geometries. Single points do not notice; finite-
        // difference Hessians and line searches do (OH, M06-2X/aug-cc-pVTZ,
        // fine grid: 3742-3823 cm-1 and an IR intensity of 4674 km/mol, against
        // 3768.6 cm-1 and 22 km/mol on any fixed grid and ORCA's 3769). Tasks
        // that compare geometries therefore default to the geometry-independent
        // `tight_adaptive` schedule unless `@grid pruning` is set.
        let pruning_explicit = input.section("grid").is_some_and(|section| section.entries.contains_key("pruning"));
        let compares_geometries = cli.opt
            || cli.opt_ts
            || cli.opt_irc
            || cli.opt_spincrossing
            || cli.opt_meci
            || cli.opt_poormans_neb
            || cli.opt_ts_with_rda
            || cli.rda
            || cli.scan
            || cli.hessian
            || cli.freq
            || cli.conformer_search;
        if compares_geometries && !pruning_explicit && matches!(cli.dft_grid.pruning, GridPruning::Adaptive { .. }) {
            cli.dft_grid.pruning = GridPruning::TightAdaptive;
        }
        cli.ab_initio_scf = ab_initio_scf_from_input(&input)?;
        cli.resolve_fitting_bases(&input.geometry.elements)?;
        apply_casci_section(&input, basis_by_atom.as_deref(), method, &mut cli)?;
        cli.casscf.validate(matches!(method, MethodChoice::Hf | MethodChoice::Rohf))?;
        super::conformer_search::apply_conformer_search_section(&input, &mut cli)?;
        if method.requires_ao_basis() {
            if let Some(section) = input.section("scf") {
                for unsupported in [
                    "emergency_damping",
                    "electronic_temperature",
                    "elec_temp",
                ] {
                    if section.entries.contains_key(unsupported) {
                        bail!(
                            "`@scf {unsupported}` is currently available to xTB but not to the HF/DFT driver"
                        );
                    }
                }
            }
        }

        // RI-MP2 and RI-CCSD/RI-CCSD(T) take their correlation fitting basis
        // from `auxbasis` (per element allowed; `auto`, the default, is each
        // atom's RIFIT set).
        let ri_coupled_cluster = matches!(
            method,
            MethodChoice::Ccsd | MethodChoice::CcsdT | MethodChoice::Uccsd | MethodChoice::UccsdT
        ) && cli.ccsd.integrals == Some(CcsdIntegralChoice::Ri);
        if matches!(method, MethodChoice::RiMp2 | MethodChoice::RiUmp2 | MethodChoice::RiCc2 | MethodChoice::RiEomCcsd | MethodChoice::Adc2 { ri: true, .. }) || ri_coupled_cluster {
            let orbital = basis_by_atom
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("RI correlation requires an orbital basis"))?;
            let requested = if input.auxbasis.is_empty() {
                vec!["auto".to_string(); orbital.len()]
            } else {
                input.auxbasis.resolve(&input.geometry.elements, "auxbasis")?
            };
            let resolved = requested
                .iter()
                .zip(orbital.iter())
                .map(|(auxiliary, orbital)| {
                    if auxiliary.eq_ignore_ascii_case("auto") {
                        auxiliary_basis_for(orbital)
                    } else {
                        Ok(auxiliary.clone())
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let encoded = encode_atomwise_basis(&resolved);
            if matches!(method, MethodChoice::Adc2 { ri: true, .. }) {
                cli.adc2.auxiliary_basis = Some(encoded);
            } else if method == MethodChoice::RiCc2 {
                cli.cc2.auxiliary_basis = Some(encoded);
            } else if method == MethodChoice::RiEomCcsd {
                cli.eom.auxiliary_basis = Some(encoded);
            } else if ri_coupled_cluster {
                cli.ccsd.auxiliary_basis = Some(encoded);
            } else {
                cli.ri_mp2_auxiliary_basis = Some(encoded);
            }
        } else if !input.auxbasis.is_empty() && !cli.casci {
            bail!(
                "`auxbasis` applies to RI-MP2, RI-UMP2, RI-CC2, fitted ADC(2), RI-EOM-CCSD, RI-CCSD and RI-CCSD(T) (`method = HF RI-MP2`, \
                 `method = HF RI-CCSD(T)`) or to CASCI with `@casci integrals = ri|rijk`"
            );
        }

        cli.cdft = input.section("cdft").map(super::constrained_dft::parse).transpose()?;
        cli.resolve_reference_fitting()?;
        super::constrained_dft::validate(&cli)?;
        cli.dft_grid.validate()?;
        validate_corrected_grid(&cli)?;
        // Some structured workflows (notably @negf) are attached after the
        // preliminary CLI parse. Recheck the DH boundary on the final input
        // so those drivers cannot bypass the complete-energy dispatcher.
        super::double_hybrid::validate(&cli)?;
        super::dft_extensions::validate(&cli)?;
        // Both continuum aliases are attached after parse(). Check the
        // complete job, including any late transport and method settings.
        cli.solvation.validate(&cli)?;
        super::cc2::validate(&cli)?;
        super::eom::validate(&cli)?;
        // Some electronic settings are attached after argument parsing.
        // Validate the completed FR request before an early-return driver
        // can take over, including TS and two-endpoint workflows.
        Ok(cli)
    }
}

#[cfg(test)]
mod grid_input_tests {
    use super::*;

    #[test]
    fn experimental_pruning_inputs_are_explicit_and_reject_irrelevant_tuning() {
        for (name, mode) in [("core_pruned", GridPruning::CorePruned),
            ("multizone", GridPruning::Multizone),
            ("multizone_light", GridPruning::MultizoneLight),
            ("multizone_loose", GridPruning::MultizoneLoose)] {
            let grid = parse_grid(&format!("level = fine
pruning = {name}")).unwrap();
            assert_eq!(grid.pruning, mode);
            assert_eq!((grid.radial_points, grid.angular_points), (99, 590));
            let grid = parse_grid(&format!("pruning = {}
radial_points = 75
angular_points = 302
weight_cutoff = 1e-15", name.to_uppercase())).unwrap();
            assert_eq!(grid.pruning, mode);
            assert_eq!((grid.radial_points, grid.angular_points), (75, 302));
            assert_eq!(grid.weight_cutoff, 1e-15);
            for setting in ["pruning_tolerance = 1e-8", "minimum_angular_points = 50",
                "inner_threshold = .3", "outer_threshold = 4"] {
                assert!(parse_grid(&format!("pruning = {name}
{setting}")).unwrap_err()
                    .to_string().contains("does not apply"));
            }
            for setting in ["radial_points = 0", "angular_points = 51"] {
                assert!(parse_grid(&format!("pruning = {name}
{setting}")).is_err());
            }
        }
    }

    fn parse_grid(section: &str) -> Result<MolecularGridOptions> {
        let input = BehemothInput::parse_str(
            &format!("xyz = [
H 0 0 0
]
@grid
{section}
end
"),
            "grid-test.inp",
        )?;
        grid_from_input(&input).map(|(grid, _)| grid)
    }

    #[test]
    fn tight_adaptive_input_preserves_explicit_resolution_and_cutoff() {
        let grid = parse_grid("level = fine
pruning = tight_adaptive").unwrap();
        assert_eq!(grid.pruning, GridPruning::TightAdaptive);
        assert_eq!((grid.radial_points, grid.angular_points), (99, 590));
        let grid = parse_grid(
            "pruning = TIGHT_ADAPTIVE
radial_points = 75
angular_points = 302
weight_cutoff = 1e-15",
        ).unwrap();
        assert_eq!(grid.pruning, GridPruning::TightAdaptive);
        assert_eq!((grid.radial_points, grid.angular_points), (75, 302));
        assert_eq!(grid.weight_cutoff, 1e-15);
    }

    #[test]
    fn tight_adaptive_rejects_inapplicable_tuning_parameters_and_invalid_grids() {
        for setting in [
            "pruning_tolerance = 1e-8", "minimum_angular_points = 50",
            "inner_threshold = 0.3", "outer_threshold = 4.0",
        ] {
            let error = parse_grid(&format!("pruning = tight_adaptive
{setting}"))
                .unwrap_err().to_string();
            assert!(error.contains("does not apply"), "{error}");
        }
        for setting in ["radial_points = 0", "angular_points = 51"] {
            assert!(parse_grid(&format!("pruning = tight_adaptive
{setting}")).is_err());
        }
    }

    #[test]
    fn amg_pruning_reads_molpro_threshold_and_rejects_radius_windows() {
        assert_eq!(parse_grid("pruning = amg").unwrap().pruning, GridPruning::amg_default());
        assert_eq!(parse_grid("pruning = MOLPRO").unwrap().pruning, GridPruning::amg_default());
        assert_eq!(
            parse_grid("level = fine
pruning = amg
pruning_tolerance = 1e-7
minimum_angular_points = 50")
                .unwrap()
                .pruning,
            GridPruning::Amg {
                threshold: 1e-7,
                minimum_angular_points: 50,
                valence_floor: None,
                valence_floor_hydrogen: None,
                freeze: true,
            },
        );
        assert_eq!(
            parse_grid("pruning = amg
amg_valence_floor = 1.5
amg_valence_floor_h = 3.1
amg_freeze = false")
                .unwrap()
                .pruning,
            GridPruning::Amg {
                threshold: 1e-10,
                minimum_angular_points: 26,
                valence_floor: Some(1.5),
                valence_floor_hydrogen: Some(3.1),
                freeze: false,
            },
        );
        assert_eq!(
            parse_grid("pruning = amg
amg_valence_floor = none").unwrap().pruning,
            GridPruning::amg_default(),
        );
        assert!(parse_grid("pruning = amg
amg_valence_floor = -1").is_err());
        assert!(parse_grid("pruning = amg
amg_freeze = maybe").is_err());
        let error = parse_grid("pruning = multizone
amg_freeze = false").unwrap_err().to_string();
        assert!(error.contains("applies only to `pruning = amg`"), "{error}");
        for setting in ["inner_threshold = 0.3", "outer_threshold = 4.0"] {
            let error = parse_grid(&format!("pruning = amg
{setting}")).unwrap_err().to_string();
            assert!(error.contains("does not apply to `pruning = amg`"), "{error}");
        }
        assert!(parse_grid("pruning = amg
pruning_tolerance = 0").is_err());
        assert!(parse_grid("pruning = amg
minimum_angular_points = 27").is_err());
        assert!(parse_grid("level = coarse
pruning = amg
minimum_angular_points = 146").is_err());
    }

    #[test]
    fn adding_tight_adaptive_keeps_legacy_pruning_and_defaults() {
        assert_eq!(parse_grid("").unwrap().pruning, GridPruning::amg_default());
        assert_eq!(parse_grid("pruning = adaptive").unwrap().pruning, GridPruning::adaptive_default());
        assert_eq!(parse_grid("pruning = none").unwrap().pruning, GridPruning::None);
        assert_eq!(parse_grid("pruning = static").unwrap().pruning, GridPruning::static_threshold_default());
        assert_eq!(
            parse_grid("pruning = adaptive
pruning_tolerance = 1e-8
minimum_angular_points = 86").unwrap().pruning,
            GridPruning::Adaptive { tolerance: 1e-8, minimum_angular_points: 86 },
        );
    }
}

/// Check full input files, including method-block expansion and final CLI
/// validation. The parser must preserve the AC threshold and the gradient
/// residual in Eh, the relative Z-vector tolerance, and the reference path.
/// Parsing alone should neither read nor write a transition-density file.
#[test]
fn method_blocks_preserve_order_tolerance_and_response_controls() -> Result<()> {
    use std::io::Write;

    let parse = |settings: &str| -> Result<Cli> {
        let path =
            std::env::temp_dir().join(format!("behemoth-controls-{}.inp", std::process::id()));
        let mut file = std::fs::File::create_new(&path)?;
        writeln!(
            file,
            "{settings}
basis = 6-31g
xyz = [
H 0 0 0
H 0 0 0.74
]"
        )?;
        drop(file);
        let parsed = Cli::from_input_file(path.to_str().unwrap());
        std::fs::remove_file(path)?;
        parsed
    };

    let ac = parse("method = HF CASSCF[2e,2o] ACn
@ac
 order = 7
 order_tolerance = 4e-9
end")?;
    let options = ac.casscf.ac.options(100, 0);
    assert_eq!(options.acn.unwrap().max_order, 7);
    assert_eq!(options.order_tolerance, 4e-9);

    #[cfg(feature = "libxc")]
    for key in ["follow_read", "follow_write"] {
        use behemoth::hamiltonian::tddft::ExactResponseSolver;

        let job = parse(&format!(
            "method = RKS PBE0 TDDFT-TDA
todo = gradient
@tddft
roots = 3
 root = 2
 integrals = fitted
 solver = lowmem
maxiter = 41
 grad_tolerance = 7e-8
 zvector_tolerance = 8e-9
follow_root = on
 {key} = initial.state
end"
        ))?;
        let response = &job.exact_response;
        assert!(response.follow_root && response.tda && response.root == 2);
        assert_eq!(
            response.follow_read.as_deref(),
            (key == "follow_read").then_some("initial.state")
        );
        assert_eq!(
            response.follow_write.as_deref(),
            (key == "follow_write").then_some("initial.state")
        );
        let options = response.resolved_options(&job);
        assert_eq!(options.solver, ExactResponseSolver::DavidsonLowMemory);
        assert_eq!(options.davidson_max_iterations, 41);
        assert_eq!(options.gradient_response_tolerance, 7e-8);
        assert_eq!(options.zvector_tolerance, 8e-9);
        assert!(options.root_following.is_some());
    }
    Ok(())
}

#[cfg(test)]
mod casci_input_tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn bracketed_casci_method_keeps_the_internal_comma() {
        let arguments = parse_input_method_declaration("HF, CASCI[4e, 6o]", None, None)
            .unwrap()
            .method_arguments;
        assert!(arguments.iter().any(|argument| argument == "--casci"));
        assert_eq!(
            arguments
                .windows(2)
                .find(|pair| pair[0] == "--casci-electrons")
                .map(|pair| pair[1].as_str()),
            Some("4")
        );
        assert_eq!(
            arguments
                .windows(2)
                .find(|pair| pair[0] == "--casci-orbitals")
                .map(|pair| pair[1].as_str()),
            Some("6")
        );
    }

    #[test]
    fn bracketed_casci_accepts_the_or_orbital_suffix_alias() {
        assert_eq!(super::super::method_tasks::parse_bracket_casci("CASCI[6e,4or]").unwrap(), (6, 4));
    }

    #[test]
    fn method_declaration_scopes_the_reference_backend() {
        let spaced = parse_input_method_declaration("HF RIJK", None, None).unwrap();
        assert_eq!(spaced.method, MethodChoice::Hf);
        assert_eq!(spaced.cli_method, "hf");
        assert_eq!(spaced.reference_two_electron.as_deref(), Some("rijk"));

        let rhf_alias = parse_input_method_declaration("RHF-RIJK", None, None).unwrap();
        assert_eq!(rhf_alias.method, MethodChoice::Hf);
        assert_eq!(rhf_alias.cli_method, "hf");
        assert_eq!(rhf_alias.reference_two_electron.as_deref(), Some("rijk"));

        let dft = parse_input_method_declaration("RKS-RIJK PBE", None, None).unwrap();
        assert_eq!(dft.method, MethodChoice::Rks);
        assert_eq!(dft.functional.as_deref(), Some("PBE"));
        assert_eq!(dft.reference_two_electron.as_deref(), Some("rijk"));

        let reordered = parse_input_method_declaration("UKS PBE RIJK", None, None).unwrap();
        assert_eq!(reordered.method, MethodChoice::Uks);
        assert_eq!(reordered.functional.as_deref(), Some("PBE"));
        assert_eq!(reordered.reference_two_electron.as_deref(), Some("rijk"));

        for (declaration, expected_method, expected_backend) in [
            ("UHF-RIJK", MethodChoice::Uhf, "rijk"),
            ("ROHF-RIJK", MethodChoice::Rohf, "rijk"),
            ("RKS-RIJK PBE0", MethodChoice::Rks, "rijk"),
            ("UKS-RIJK PBE0", MethodChoice::Uks, "rijk"),
        ] {
            let parsed = parse_input_method_declaration(declaration, None, None).unwrap();
            assert_eq!(parsed.method, expected_method);
            assert_eq!(
                parsed.reference_two_electron.as_deref(),
                Some(expected_backend)
            );
        }
    }

    #[test]
    fn method_declaration_rejects_duplicate_or_conflicting_backends() {
        assert!(parse_input_method_declaration("HF-RIJK RIJK", None, None).is_err());
        assert!(parse_input_method_declaration("HF-RIJK EXACT", None, None).is_err());
    }

    #[test]
    fn active_orbital_input_is_one_based_and_order_preserving() {
        assert_eq!(
            parse_one_based_orbital_list("[12, 13, 14, 18, 21]").unwrap(),
            vec![11, 12, 13, 17, 20]
        );
        assert_eq!(
            parse_one_based_orbital_list("13:18").unwrap(),
            vec![12, 13, 14, 15, 16, 17]
        );
        assert!(parse_one_based_orbital_list("[0, 1]").is_err());
    }

    /// `active_space = [10-12, 13-15, 17, 19, 21]`: ranges and single
    /// orbitals mixed, one-based as printed; both range forms, in CASCI and
    /// CASSCF; a repeated orbital is an error, not a silent merge.
    #[test]
    fn active_space_lists_take_ranges_and_single_orbitals() {
        let expected = vec![9, 10, 11, 12, 13, 14, 16, 18, 20];
        assert_eq!(super::super::casscf::parse_one_based_list("[10-12, 13-15, 17, 19, 21]").unwrap(), expected);
        assert_eq!(super::super::casscf::parse_one_based_list("10 - 12 13:15 17,19 21").unwrap(), expected);
        assert_eq!(parse_one_based_orbital_list("[10-12, 13-15, 17, 19, 21]").unwrap(), expected);
        assert!(super::super::casscf::parse_one_based_list("[10-12, 11]").is_err());
        assert!(super::super::casscf::parse_one_based_list("[12-10]").is_err());
        assert!(super::super::casscf::parse_one_based_list("[0-3]").is_err());
        let arguments = parse_input_method_declaration("HF CASSCF[auto,10e,10o] NEVPT2", None, None).unwrap().method_arguments;
        assert!(arguments.windows(2).any(|w| w[0] == "--casscf-auto-max-electrons" && w[1] == "10"));
        assert!(arguments.iter().any(|a| a == "--casscf-auto"));
    }

    #[test]
    fn active_orbitals_never_define_or_resize_the_cas() {
        let selected = parse_one_based_orbital_list("[12, 13, 14, 18, 21]").unwrap();
        assert!(validate_casci_active_space_declaration(None, None, &selected).is_err());
        assert!(validate_casci_active_space_declaration(Some(6), Some(4), &selected).is_err());
        validate_casci_active_space_declaration(Some(6), Some(5), &selected).unwrap();
    }

    #[test]
    fn malformed_bracketed_casci_is_rejected() {
        assert!(parse_input_method_declaration("HF CASCI[4,6]", None, None).is_err());
        assert!(parse_input_method_declaration("HF CASCI[4e,6o", None, None).is_err());
        assert!(parse_input_method_declaration("HF CASCI[13e,6o]", None, None).is_err());
    }

    #[test]
    fn documented_input_examples_parse_through_the_cli_frontend() {
        // The CLI and the Python worker compile this same input adapter.
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = if env!("CARGO_PKG_NAME") == "behemoth-python" {
            manifest.join("../..")
        } else {
            manifest
        };
        let directory = root.join("examples/multireference");
        let mut inputs = std::fs::read_dir(&directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "inp"))
            .collect::<Vec<_>>();
        inputs.sort();
        assert!(!inputs.is_empty(), "missing multireference input files");
        for path in inputs {
            let name = path.file_name().unwrap().to_string_lossy();
            let parsed = Cli::from_input_file(path.to_str().unwrap());
            if name.contains("expected_error") {
                assert!(
                    parsed.is_err(),
                    "{name} must remain an expected-error example"
                );
            } else {
                parsed.unwrap_or_else(|error| panic!("{name} did not parse: {error:#}"));
            }
        }
    }
}

/// `true/yes/on/1` or `false/no/off/0`, case-insensitive.
fn parse_on_off(value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        other => bail!("expected true or false, got `{other}`"),
    }
}
