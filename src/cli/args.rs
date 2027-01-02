//! Both the command line and the file form pass through the same job parser.

use anyhow::{bail, ensure, Context, Result};
use behemoth::engine::Calculation;
use std::fmt::Write;
use std::path::PathBuf;

const HELP: &str = r#"Behemoth-QC   Molecular electronic structure

    behemoth [--check] INPUT.inp
    behemoth MODEL.json          Evaluate an NEGF matrix model and write JSON to stdout
    behemoth [--check] FILE.vibronic.toml
    behemoth --xyz MOL.xyz --method METHOD [--basis BASIS] [OPTIONS]

    --check                      Validate a job without an SCF
    --list basis|aux|func        List orbital bases, fitting bases or named functionals
    --list xc                    Describe functional families and specialist keywords
    --list methods               List additional method families and input blocks
    --help TOPIC                 Input syntax. Use --help all for every topic
    --help ring-series           Printed orders, mapped sums and ring-CCD checks
    --help electric-field        Static field vector, units and energy example
  Topics include input, basis, grid, scf, hf, dft, mp2, ccsd, cc2, adc2, eom,
  pccd, casci, casscf, nevpt2, ac, acfd, response, xtb, opt, dynamics, qmmm,
  cpcm, properties and adiabatic.
    --json FILE                  Save structured results in a new file
    --charge Q --multi M         Charge and spin multiplicity (defaults 0, 1)
    --method MODEL               HF, UHF, ROHF, RKS, UKS, MP2, RI-MP2,
                                 CCSD, CCSD(T), RI-CCSD, RI-CCSD(T), dRPA, GFN1-xTB
    --functional NAME            Functional for RKS/UKS, including double hybrids
    --dispersion NAME            D3BJ, D3zero or D4
    --scf-ri-aux true|false      Fit the SCF Coulomb and exchange matrices
    --mp2-ri-aux true|false      Fit MP2 pair integrals
    --double-hybrid-ri-aux true|false
                                  Fit the perturbative doubles (default true)
    --tddft-ri-aux true|false    Select fitted response integrals
    --jk-basis NAME              JK fitting basis
    --auxbasis NAME              Fitting basis for the correlation energy
    --direct-scf                 Recompute integrals in the Fock build
    --frozen-core POLICY         auto, none, frozen pairs N, or 'unfreeze(Ne)'
                                 See --help frozen-core for counts and examples
    --gradient | --opt | --ts    Gradient, geometry optimization or saddle search
    --hessian | --freq           Force constants or harmonic vibrations
    --numhessian | --numfreq     Central differences of analytical gradients
    --dipole | --orbitals        SCF properties in a ground-state energy job
    --tdhf | --tddft | --cis     Vertical excitations
    --tda --roots N --root K     Tamm-Dancoff approximation, roots and target
    --triplet                    Triplet spectrum for closed shells
    --solvent water              Continuum solvation, also accepts cosmo/water
    --memory M --nproc N         Memory target in MiB and worker count
    --version | --help           Version or this message

Method-specific inputs include CASCI, CASSCF, NEVPT2, AC0, ACn, AC1n,
ffAC0, dRPA-ACFD, GW, BSE, cBSE, pCCD, CC2, ADC(2), EOM-CCSD, vertical
TD double hybrids, and molecular dynamics. See the input files in examples.
Use a *.kinetics.toml file to propagate an excited-state population model.
A job file can also be given with --input. Supply calculation settings
either in that file or with --xyz. Relative XYZ paths in a file are
resolved from its directory. Use a fresh directory for optimizations and
spectra. Input files support todo = Adiabatic, Vibronic, Raman and
ResonanceRaman. See docs/spectroscopy.md for @adiabatic and @vibronic.
"#;

pub(super) struct Command {
    pub job: Calculation,
    pub json: Option<PathBuf>,
    pub check: bool,
}

impl Command {
    /// The specialized drivers report additional roots, spin components,
    /// orbital windows and convergence information in their native formats.
    pub(super) fn requires_specialized_driver(&self) -> bool {
        use behemoth::engine::{Method, Task};
        let j = &self.job;
        if j.excitations.is_some() {
            return matches!(j.method, Method::DoubleHybrid(_)) || j.control.solvent.is_some();
        }
        matches!(j.method, Method::DirectRpa) && j.task != Task::Energy
    }

    pub fn describe(&self) -> String {
        let j = &self.job;
        let mut name = format!("{} {:?} {:?}", j.method.name(), j.spin, j.task);
        if let Some(t) = j.control.relax {
            let _ = write!(name, " after {t:?}");
        }
        if j.control.numerical_hessian {
            name.push_str(" (numerical)")
        }
        if let Some(x) = &j.excitations {
            let _ = write!(
                name,
                "  {:?} {}  {} roots",
                x.channel,
                if x.tda { "TDA" } else { "coupled response" },
                x.roots
            );
        }
        let mut basis = j.basis.clone();
        basis.dedup();
        let _ = write!(
            name,
            "  {}  Q = {}  multiplicity = {}  {} worker(s)  {} MiB",
            if basis.is_empty() {
                "built-in basis".into()
            } else {
                basis.join("/")
            },
            j.charge,
            j.multiplicity,
            j.control.threads,
            j.control.memory_mb
        );
        name
    }
}

pub(super) fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Command>> {
    let mut raw = String::new();
    let mut tasks = String::new();
    let mut td = String::new();
    let mut scf = String::new();
    let mut input = None;
    let mut json = None;
    let mut check = false;
    let mut any = false;
    while let Some(a) = args.next() {
        any = true;
        let mut value = || -> Result<String> {
            let v = args
                .next()
                .with_context(|| format!("missing value after {a}"))?;
            ensure!(
                !v.trim().is_empty() && !v.starts_with("--"),
                "missing value after {a}"
            );
            ensure!(!v.contains(['\n', '\r', '\0']), "invalid multiline option");
            Ok(v)
        };
        let key = a
            .trim_start_matches('-')
            .replace('-', "")
            .to_ascii_lowercase();
        if !a.starts_with('-') || key == "input" || a == "-i" {
            ensure!(input.is_none(), "supply one job file");
            input = Some(if a.starts_with('-') { value()? } else { a });
            continue;
        }
        match key.as_str() {
            "help" | "h" => {
                print!("{HELP}");
                return Ok(None);
            }
            "version" | "v" => {
                println!("behemoth {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "list" => {
                let topic = value()?;
                ensure!(
                    input.is_none()
                        && raw.is_empty()
                        && tasks.is_empty()
                        && td.is_empty()
                        && scf.is_empty()
                        && !check
                        && json.is_none()
                        && args.next().is_none(),
                    "use --list on its own"
                );
                list(&topic)?;
                return Ok(None);
            }
            "check" => check = true,
            "json" => {
                ensure!(json.is_none(), "duplicate --json");
                let p = PathBuf::from(value()?);
                ensure!(!p.exists(), "{} already exists", p.display());
                json = Some(p);
            }
            "gradient" | "grad" | "opt" | "optimize" | "ts" | "irc" | "hessian" | "freq"
            | "numfreq" | "numhessian" | "tda" | "tdhf" | "cis" | "tddft" | "dipole"
            | "orbitals" | "thermo" => {
                write!(tasks, " {key}")?;
            }
            "roots" | "root" | "solver" => writeln!(td, "{key} = {}", value()?)?,
            "triplet" => writeln!(td, "triplet = true")?,
            "scfriaux" => writeln!(scf, "  ri_aux = {}", value()?)?,
            "tddftriaux" | "tdhfriaux" => writeln!(td, "  ri_aux = {}", value()?)?,
            "doublehybridriaux" | "mp2riaux" | "ccsdriaux" => {
                let block = match key.as_str() {
                    "mp2riaux" => "mp2",
                    "ccsdriaux" => "ccsd",
                    _ => "double_hybrid",
                };
                writeln!(raw, "@{block}\n  ri_aux = {}\nend", value()?)?;
            }
            "rijk" | "norijk" => writeln!(scf, "  {key} = true")?,
            "directscf" => writeln!(scf, "  direct_scf = true")?,
            "d3atm" => writeln!(raw, "d3_atm = true")?,
            "method" | "functional" | "basis" | "auxbasis" | "charge" | "multi"
            | "multiplicity" | "threads" | "nproc" | "memory" | "maxmemory" | "solvent" | "xyz"
            | "dispersion" | "gcp" | "verbosity" | "jkbasis" | "frozencore" => {
                let k = match key.as_str() {
                    "xyz" => "xyzfile",
                    "maxmemory" => "max_memory",
                    "jkbasis" => "jk_basis",
                    "frozencore" => "frozen_core",
                    other => other,
                };
                let v = value()?;
                ensure!(!v.contains('"'), "invalid quote in {a}");
                let out = if k == "jk_basis" { &mut scf } else { &mut raw };
                writeln!(out, "{k} = \"{v}\"")?;
            }
            _ => bail!("unknown option '{a}', use --help"),
        }
    }
    if !any {
        print!("{HELP}");
        return Ok(None);
    }
    ensure!(
        !(json.is_some() && check),
        "--check does not produce calculation results"
    );
    let job = if let Some(file) = input {
        ensure!(
            raw.is_empty() && tasks.is_empty() && td.is_empty() && scf.is_empty(),
            "a job file cannot be mixed with calculation flags"
        );
        Calculation::from_file(file)?
    } else {
        if !tasks.is_empty() {
            writeln!(raw, "todo = {tasks}")?;
        }
        if !scf.is_empty() {
            writeln!(raw, "@scf\n{scf}end")?;
        }
        if !td.is_empty() {
            writeln!(raw, "@tddft\n{td}end")?;
        }
        Calculation::from_text(&raw, "command.inp")?
    };
    Ok(Some(Command { job, json, check }))
}

fn list(topic: &str) -> Result<()> {
    use behemoth::basis::{available, Role};
    match topic.to_ascii_lowercase().as_str() {
        "basis" | "aux" | "auxbasis" => {
            let wanted = if topic.eq_ignore_ascii_case("basis") {
                Role::Orbital
            } else {
                Role::Auxiliary
            };
            for (name, role) in available() {
                if role == wanted {
                    println!("{}", name.replace("_st", "*"));
                }
            }
        }
        "func" | "functional" | "functionals" => {
            ensure!(cfg!(feature = "libxc"), "this build has no LibXC support");
            let mut names = behemoth::engine::Method::named_functionals();
            // These keywords select the native calculation driver.
            names.extend(["spw92-lda", "spw92-legacy", "svwn5-legacy", "pbe-legacy"]);
            names.sort_unstable_by_key(|s| s.to_ascii_lowercase());
            for name in names {
                println!("{name}");
            }
        }
        _ => bail!("expected --list basis, --list aux or --list func"),
    }
    Ok(())
}

pub(super) fn native_help(argv: &[String]) -> bool {
    match argv {
        [flag, topic] if flag == "--list" => matches!(
            topic.as_str(),
            "abinitio" | "methods" | "scf" | "disp" | "dispersion" | "dispersions" | "vdw" | "xc"
        ),
        [flag, topic] if flag == "--help" || flag == "-h" => !topic.starts_with('-'),
        _ => false,
    }
}

pub(super) fn supports_specialized(argv: &[String]) -> bool {
    !argv.iter().any(|a| {
        matches!(
            a.as_str(),
            "--json" | "--list" | "--help" | "--version" | "-h" | "-v"
        )
    }) && (argv.iter().any(|s| s == "--method")
        || argv
            .iter()
            .any(|s| !s.starts_with('-') && std::path::Path::new(s).is_file()))
}

pub(super) fn run_specialized(argv: Vec<String>) -> Result<()> {
    let check = argv.iter().any(|a| a == "--check");
    let mut args = argv
        .into_iter()
        .filter(|v| v != "--check")
        .collect::<Vec<_>>();
    if matches!(args.first().map(String::as_str), Some("--input" | "-i")) {
        ensure!(args.len() == 2, "supply one input file with --input");
        args.remove(0);
    }
    ensure!(!args.is_empty(), "missing input file");
    super::advanced::execute(args, check)
}
