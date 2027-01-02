//! Calculation input adapter. The file reader owns quoting, units, atom
//! selectors and relative paths. This layer checks every method-specific
//! keyword before starting a potentially expensive job.

use super::{
    declaration, grid::grid_from_input, method::normalize, Calculation, Excitations, Method, Spin,
    SpinChannel, Task,
};
use crate::correlation::frozen_core::FrozenCorePolicy;
use crate::hamiltonian::tddft::ExactResponseSolver;
use crate::input_file::BehemothInput;
use crate::solver::restricted_scf::ScfAcceleratorKind;
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;
use std::str::FromStr;

#[path = "spectroscopy_input.rs"]
mod optical;
type Fields = BTreeMap<String, String>;

fn boolean(s: &str) -> Result<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "no" | "false" | "off" | "0" => Ok(false),
        "yes" | "true" | "on" | "1" => Ok(true),
        _ => bail!("expected yes or no, got '{s}'"),
    }
}

fn one<'a>(f: &'a Fields, keys: &[&str]) -> Result<Option<&'a str>> {
    let mut found = keys.iter().filter_map(|k| f.get(*k));
    let v = found.next();
    ensure!(
        found.next().is_none(),
        "only one of {} may be supplied",
        keys.join(", ")
    );
    Ok(v.map(String::as_str))
}

fn number<T: FromStr>(f: &Fields, keys: &[&str]) -> Result<Option<T>> {
    one(f, keys)?
        .map(|s| {
            s.parse()
                .map_err(|_| anyhow::anyhow!("invalid {} value '{s}'", keys[0]))
        })
        .transpose()
}

fn allow(fields: &Fields, context: &str, keys: &[&str]) -> Result<()> {
    for k in fields.keys() {
        ensure!(
            keys.contains(&k.as_str()),
            "unknown {context} keyword '{k}'"
        );
    }
    Ok(())
}

fn memory_mb(s: &str) -> Result<usize> {
    let s = s.to_ascii_lowercase().replace(' ', "");
    let (value, scale) = if let Some(v) = s.strip_suffix("gb").or_else(|| s.strip_suffix("gib")) {
        (v, 1024)
    } else {
        (
            s.strip_suffix("mb")
                .or_else(|| s.strip_suffix("mib"))
                .unwrap_or(&s),
            1,
        )
    };
    value
        .parse::<usize>()?
        .checked_mul(scale)
        .context("memory limit too large")
}

impl Calculation {
    /// Load a complete job. Relative files are resolved against the input
    /// directory, regardless of the calling application's working directory.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        Self::from_input(&BehemothInput::parse_file(p)?)
            .with_context(|| format!("invalid job in {}", p.display()))
    }

    /// Parse an in-memory input. The filename provides the base directory for
    /// any explicit XYZ path. No directory changes are made.
    pub fn from_text(text: &str, path: impl AsRef<Path>) -> Result<Self> {
        Self::from_input(&BehemothInput::parse_str(text, path)?)
    }

    pub fn from_input(input: &BehemothInput) -> Result<Self> {
        let top = &input.values;
        allow(
            top,
            "top-level",
            &[
                "method",
                "functional",
                "todo",
                "charge",
                "multi",
                "multiplicity",
                "spinpol",
                "xyzfile",
                "memory",
                "max_memory",
                "nproc",
                "threads",
                "verbosity",
                "dispersion",
                "d3_atm",
                "gcp",
                "dipole",
                "orbitals",
                "thermo",
                "solvent",
                "frozen_core",
            ],
        )?;
        let mut job = declaration::parse(
            input.value("method").context("missing method")?,
            input.value("functional"),
            input.value("todo").unwrap_or("energy"),
        )?;
        // Resolve the correlation method before assigning auxbasis. A JK fit
        // changes the orbitals, while the independent pair fit changes PT2/CC.
        if let Some((block, on)) = input.correlation_fitting()? {
            let fitted = match (block, &mut job.method) {
                ("mp2", Method::Mp2 { fitted }) | ("ccsd", Method::Ccsd { fitted, .. }) => fitted,
                _ => bail!("@{block} ri_aux is inconsistent with {}", job.method.name()),
            };
            ensure!(on || !*fitted, "@{block} ri_aux = false conflicts with a method named RI. Remove the RI prefix");
            *fitted = on;
        }
        let elements = &input.geometry.elements;
        job.xyz = input.geometry.xyz_angstrom.clone();
        if !input.basis.is_empty() {
            job.basis = input.basis.resolve(elements, "basis")?;
        }
        job.charge = number(top, &["charge"])?.unwrap_or(0);
        job.multiplicity = number(top, &["multi", "multiplicity"])?.unwrap_or(1);
        if let Some(value) = input.value("spinpol") {
            ensure!(
                matches!(job.method, Method::Gfn1Xtb),
                "spinpol applies only to GFN1-xTB"
            );
            job.spin = match value.to_ascii_lowercase().as_str() {
                "rhf" => Spin::Restricted,
                "rohf" => Spin::RestrictedOpenShell,
                "uhf" => Spin::Unrestricted,
                "total-charge-uhf" => {
                    job.control.xtb_total_charge = true;
                    Spin::Unrestricted
                }
                _ => bail!("GFN1-xTB spinpol expects rhf, rohf, uhf or total-charge-uhf"),
            };
        }
        let mut frozen = input.value("frozen_core");
        let u = job.reference() == Spin::Unrestricted;
        let c = &mut job.control;
        if let Some(v) = number::<u8>(top, &["verbosity"])? {
            ensure!(v <= 2, "verbosity must be 0, 1 or 2");
            c.verbosity = v;
        }
        if let Some(v) = number(top, &["nproc", "threads"])? {
            c.threads = v
        }
        if let Some(v) = one(top, &["memory", "max_memory"])? {
            c.memory_mb = memory_mb(v)?
        }
        for (k, flag) in [
            ("d3_atm", &mut c.three_body),
            ("dipole", &mut c.dipole),
            ("orbitals", &mut c.orbitals),
            ("thermo", &mut c.thermochemistry),
        ] {
            if let Some(v) = input.value(k) {
                *flag = boolean(v)?;
            }
        }
        let (fit, jk_basis) = input.scf_fitting()?;
        if let Some(enabled) = fit.or(jk_basis.map(|_| true)) {
            declaration::set_fit(&mut c.ri_jk, enabled)?;
        }
        // `auto` requests fitting but leaves the auxiliary basis to the driver.
        c.jk_basis = jk_basis
            .filter(|name| !name.eq_ignore_ascii_case("auto"))
            .map(String::from);
        if !input.auxbasis.is_empty() {
            let list = input.auxbasis.resolve(elements, "auxbasis")?;
            let first = list.first().context("missing auxiliary basis")?;
            ensure!(
                list.iter().all(|n| n.eq_ignore_ascii_case(first)),
                "this job requires a uniform fitting basis"
            );
            if matches!(
                job.method,
                Method::DoubleHybrid(_)
                    | Method::Mp2 { fitted: true }
                    | Method::Ccsd { fitted: true, .. }
            ) {
                c.correlation_basis = Some(first.clone());
            } else {
                ensure!(c.jk_basis.is_none(), "duplicate JK fitting basis");
                declaration::set_fit(&mut c.ri_jk, true)?;
                if !first.eq_ignore_ascii_case("auto") {
                    c.jk_basis = Some(first.clone())
                }
            }
        }
        c.dispersion = input.value("dispersion").map(String::from);
        c.gcp = input.value("gcp").map(String::from);
        c.solvent = input.value("solvent").map(String::from);
        if let Some(x) = job.excitations.as_mut() {
            if u {
                x.channel = SpinChannel::Unrestricted
            }
        }
        for (section, fields) in &input.sections {
            let f = &fields.entries;
            match section.as_str() {
                "scf" => {
                    allow(
                        f,
                        "@scf",
                        &[
                            "ri_aux",
                            "direct_scf",
                            "rijk",
                            "norijk",
                            "two_electron",
                            "twoelectron",
                            "jk_basis",
                            "jkfit",
                            "energy_threshold",
                            "ethresh",
                            "density_threshold",
                            "qconv",
                            "gradient_threshold",
                            "gconv",
                            "mixer",
                            "damping",
                            "diis_subspace",
                            "max_iterations",
                        ],
                    )?;
                    if let Some(v) = f.get("direct_scf") {
                        if v.eq_ignore_ascii_case("plain") {
                            // Explicitly disable the preliminary fit as well.
                            declaration::set_fit(&mut c.ri_jk, false)?;
                            c.direct = true;
                        } else {
                            c.direct = boolean(v)
                                .context("direct_scf in @scf expects true, false or plain")?;
                        }
                    }
                    c.max_iterations = number(f, &["max_iterations"])?;
                    c.energy_tolerance = number(f, &["energy_threshold", "ethresh"])?;
                    c.density_tolerance = number(f, &["density_threshold", "qconv"])?;
                    c.orbital_tolerance = number(f, &["gradient_threshold", "gconv"])?;
                    c.diis_subspace = number(f, &["diis_subspace"])?;
                    c.damping = number(f, &["damping"])?;
                    if let Some(s) = f.get("mixer") {
                        c.accelerator = Some(match normalize(s).as_str() {
                            // Historical input files use "diis" for the adaptive
                            // policy. Keep the fixed subspace separately selectable.
                            "fixeddiis" => ScfAcceleratorKind::Diis,
                            "diis" | "adaptive" | "adaptivediis" => {
                                ScfAcceleratorKind::AdaptiveDiis
                            }
                            "none" | "off" => ScfAcceleratorKind::None,
                            "broyden" => ScfAcceleratorKind::Broyden,
                            _ => bail!("unknown SCF mixer '{s}'"),
                        });
                    }
                }
                "grid" => {
                    ensure!(job.method.uses_dft(), "@grid requires a DFT method");
                    c.grid = grid_from_input(input)?;
                }
                "nlc_grid" => {
                    ensure!(job.method.uses_dft(), "@nlc_grid requires a DFT method");
                    allow(f, "@nlc_grid", &["radial_points", "angular_points"])?;
                    let mut g =
                        crate::correlation::dft::vv10_integrator::NonlocalOptions::default().grid;
                    if let Some(n) = number(f, &["radial_points"])? {
                        g.radial_points = n
                    }
                    if let Some(n) = number(f, &["angular_points"])? {
                        g.angular_points = n
                    }
                    c.nonlocal_grid = Some(g);
                }
                "opt" => {
                    if job.task == Task::Irc {
                        allow(f, "@opt", &["coordinates", "irc_steps"])?;
                        if let Some(n) = number(f, &["irc_steps"])? {
                            ensure!(
                                !input
                                    .section("irc")
                                    .is_some_and(|s| s.entries.contains_key("steps")),
                                "specify IRC steps only once"
                            );
                            c.irc_steps = n;
                        }
                    } else {
                        ensure!(
                            matches!(job.task, Task::Optimize | Task::TransitionState)
                                || job.task.is_spectroscopy()
                                || c.relax.is_some(),
                            "@opt requires an optimization"
                        );
                        allow(
                            f,
                            "@opt",
                            &["coordinates", "max_cycles", "max_steps", "rms_gradient"],
                        )?;
                        if let Some(v) = number(f, &["max_cycles", "max_steps"])? {
                            c.optimization_steps = v;
                        }
                        c.gradient_tolerance = number(f, &["rms_gradient"])?;
                    }
                    if let Some(coord) = f.get("coordinates") {
                        (c.internal_coordinates, c.pulay_redundant) = match normalize(coord)
                            .as_str()
                        {
                            "cartesian" | "cart" => (false, false),
                            "internal" | "internals" => (true, false),
                            "pulay" | "pulayredundant" | "pulayredundantinternal" | "redundant" => {
                                (true, true)
                            }
                            _ => bail!("unsupported optimizer coordinates '{coord}'"),
                        };
                    }
                }
                "freq" | "thermo" => {
                    ensure!(
                        matches!(job.task, Task::Hessian | Task::Frequencies),
                        "@{section} requires a Hessian job"
                    );
                    ensure!(
                        section == "freq" || input.section("freq").is_none(),
                        "combine frequency settings in @freq"
                    );
                    allow(
                        f,
                        "@freq",
                        &[
                            "step",
                            "temperature",
                            "pressure",
                            "symmetry_number",
                            "qrrho_cutoff",
                            "thermo",
                        ],
                    )?;
                    if let Some(v) = number(f, &["step"])? {
                        c.displacement_bohr = v;
                    }
                    if let Some(v) = number(f, &["temperature"])? {
                        c.temperature_k = v;
                    }
                    if let Some(v) = number(f, &["pressure"])? {
                        c.pressure_pa = v;
                    }
                    if let Some(v) = number(f, &["symmetry_number"])? {
                        ensure!(v > 0, "an explicit symmetry number must be positive");
                        c.rotational_symmetry = v;
                    }
                    if let Some(v) = number(f, &["qrrho_cutoff"])? {
                        c.qrrho_cutoff_cm1 = v;
                    }
                    if let Some(v) = f.get("thermo") {
                        c.thermochemistry = boolean(v)?;
                    }
                }
                "irc" => {
                    ensure!(job.task == Task::Irc, "@irc requires an IRC job");
                    allow(f, "@irc", &["steps"])?;
                    if let Some(n) = number(f, &["steps"])? {
                        c.irc_steps = n
                    }
                }
                "double_hybrid" | "mp2" | "ccsd" => {
                    let right = matches!(
                        (section.as_str(), &job.method),
                        ("double_hybrid", Method::DoubleHybrid(_))
                            | ("mp2", Method::Mp2 { .. })
                            | ("ccsd", Method::Ccsd { .. })
                    );
                    ensure!(
                        right,
                        "@{section} is inconsistent with {}",
                        job.method.name()
                    );
                    if section == "double_hybrid" {
                        // This controls PT2, independently of the SCF fit.
                        // Preserve the difference between auto and explicit none.
                        allow(f, section, &["frozen_core", "aux"])?;
                        if let Some(value) = f.get("aux") {
                            ensure!(
                                c.correlation_basis.is_none(),
                                "specify the PT2 basis once, using aux inside @double_hybrid"
                            );
                            c.correlation_basis = Some(value.clone());
                        }
                    } else {
                        allow(f, section, &["frozen_core", "ri_aux"])?;
                    }
                    if let Some(value) = f.get("frozen_core") {
                        ensure!(frozen.is_none(), "duplicate frozen-core setting");
                        frozen = Some(value);
                    }
                }
                // Read these together after the method-specific controls.
                // Root and solver conflicts must be independent of section order.
                "adiabatic" | "vibronic" => {}
                "tddft" | "tdhf" => {
                    ensure!(
                        section == "tddft" || input.section("tddft").is_none(),
                        "duplicate response sections"
                    );
                    let x = job
                        .excitations
                        .as_mut()
                        .context("response block requires TDDFT, TDHF, CIS or TDA")?;
                    response_fields(x, f)?;
                    if let Some(s) = f.get("integrals") {
                        let fit = match normalize(s).as_str() {
                            "exact" | "conventional" => false,
                            "fitted" | "ri" | "rijk" => true,
                            _ => bail!("unknown response integral type '{s}'"),
                        };
                        declaration::set_fit(&mut c.ri_jk, fit)?;
                    }
                    if let Some(aux) = f.get("aux") {
                        ensure!(c.jk_basis.is_none(), "duplicate response basis");
                        declaration::set_fit(&mut c.ri_jk, true)?;
                        c.jk_basis = Some(aux.clone());
                    }
                }
                _ => bail!("unknown section '@{section}'"),
            }
        }
        if let Some(value) = frozen {
            ensure!(
                matches!(
                    job.method,
                    Method::Mp2 { .. }
                        | Method::DoubleHybrid(_)
                        | Method::Ccsd { .. }
                        | Method::DirectRpa
                ),
                "frozen_core requires a post-SCF method"
            );
            c.frozen_core = FrozenCorePolicy::parse(value)?;
        }
        optical::configure(&mut job, input)?;
        Ok(job)
    }
}

fn response_fields(x: &mut Excitations, f: &Fields) -> Result<()> {
    allow(
        f,
        "@tddft",
        &[
            "roots",
            "root",
            "target",
            "tda",
            "spin",
            "channel",
            "triplet",
            "solver",
            "integrals",
            "tolerance",
            "aux",
        ],
    )?;
    if let Some(n) = number(f, &["roots"])? {
        x.roots = n;
    }
    x.target = number(f, &["root", "target"])?;
    x.tolerance = number(f, &["tolerance"])?;
    if let Some(v) = f.get("tda") {
        ensure!(!x.tda || boolean(v)?, "conflicting TDA settings");
        x.tda = boolean(v)?;
    }
    if let Some(value) = one(f, &["spin", "channel", "triplet"])? {
        x.channel = if f.contains_key("triplet") {
            if boolean(value)? {
                SpinChannel::Triplet
            } else {
                SpinChannel::Singlet
            }
        } else {
            match normalize(value).as_str() {
                "singlet" | "1" => SpinChannel::Singlet,
                "triplet" | "3" => SpinChannel::Triplet,
                "unrestricted" | "open" => SpinChannel::Unrestricted,
                _ => bail!("unknown response channel '{value}'"),
            }
        };
    }
    if let Some(s) = f.get("solver") {
        x.solver = match normalize(s).as_str() {
            "auto" => ExactResponseSolver::Auto,
            "dense" => ExactResponseSolver::Dense,
            "davidson" => ExactResponseSolver::Davidson,
            "lowmem" | "lowmemory" | "davidsonlowmemory" => ExactResponseSolver::DavidsonLowMemory,
            _ => bail!("unknown response solver '{s}'"),
        };
    }
    Ok(())
}
