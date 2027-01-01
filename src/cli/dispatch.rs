//! One input router for the executable and the isolated Python worker.
//! Both build these modules from the same sources. Neither runs a job a
//! second time to obtain structured data or to recover from a solver error.

use crate::advanced;
use behemoth::engine::CalculationResult;
use serde::Serialize;

#[path = "args.rs"]
mod args;
#[path = "output.rs"]
mod output;

/// Machine-readable companion to the native report. Method-specific drivers
/// can record several labelled total energies, or none (e.g. a dynamics job).
/// Conflating those with a single ground-state energy would be misleading.
#[derive(Serialize)]
#[serde(tag = "driver", content = "data", rename_all = "snake_case")]
pub(crate) enum Outcome {
    Engine(EngineOutput),
    Specialized(serde_json::Map<String, serde_json::Value>),
    Check {
        description: String,
        derivative_plan: Vec<String>,
    },
    Transport(serde_json::Value),
    Vibronic(serde_json::Map<String, serde_json::Value>),
    Information,
}

/// Ordinary requests keep the same Python driver name with either reporting
/// path. Native fields and library results already contain their own keys.
#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum EngineOutput {
    Native(serde_json::Map<String, serde_json::Value>),
    Library(Box<CalculationResult>),
}

/// Dispatch the method-specific job once. Only use the native ledger for
/// energies reported by this job, keeping the method names and units.
fn specialized(argv: Vec<String>) -> anyhow::Result<Outcome> {
    args::run_specialized(argv)?;
    Ok(Outcome::Specialized(advanced::records::finish()))
}

/// A standalone matrix model has no SCF step. Keep stdout machine-readable.
fn run_transport_model(path: &std::path::Path) -> anyhow::Result<Outcome> {
    use anyhow::Context;
    use behemoth::transport::input::TransportInput;
    use std::io::Write;

    let bytes = std::fs::read(path)
        .with_context(|| format!("cannot read transport model {}", path.display()))?;
    let input: TransportInput = serde_json::from_slice(&bytes)
        .with_context(|| format!("invalid transport model {}", path.display()))?;
    let result = input
        .evaluate()
        .with_context(|| format!("cannot evaluate transport model {}", path.display()))?;
    let mut out = std::io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    Ok(Outcome::Transport(result))
}

/// Execute one command without its program name. Run inside a dedicated
/// process because a method may set native thread limits and write files.
pub(crate) fn run(argv: Vec<String>) -> anyhow::Result<Outcome> {
    if let [file] = argv.as_slice() {
        let path = std::path::Path::new(file);
        if !file.starts_with('-')
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            return run_transport_model(path);
        }
    }
    if argv.iter().any(|a| a.ends_with(".vibronic.toml")) {
        match argv.as_slice() {
            [file] => output::replay(file, false),
            [flag, file] if flag == "--check" => output::replay(file, true),
            [file, flag] if flag == "--check" => output::replay(file, true),
            _ => anyhow::bail!("usage: behemoth [--check] spectrum.vibronic.toml"),
        }?;
        return Ok(Outcome::Vibronic(advanced::records::finish()));
    }
    if args::native_help(&argv) {
        advanced::execute(argv, false)?;
        return Ok(Outcome::Information);
    }
    let parsed = args::parse(argv.iter().cloned());
    let cmd = match parsed {
        Ok(None) => return Ok(Outcome::Information),
        Ok(Some(cmd)) if !cmd.requires_specialized_driver() => cmd,
        Ok(Some(cmd)) => {
            anyhow::ensure!(
                cmd.json.is_none(),
                "this calculation writes its method-specific report and has no --json output"
            );
            return specialized(argv);
        }
        Err(_) if args::supports_specialized(&argv) => {
            // Some native controls are absent from the convenience schema.
            // Only dispatch a file or a complete method command. A failed
            // electronic calculation is never retried on a different path.
            // The method-specific parser owns diagnostics for this path.
            // A valid job may fail later, e.g. because tuning reached a bound.
            return specialized(argv);
        }
        Err(err) => return Err(err),
    };
    if cmd.check {
        let plan = cmd.job.derivative_plan()?;
        let description = cmd.describe();
        println!("Valid input  {description}");
        for line in &plan {
            println!("{line}");
        }
        return Ok(Outcome::Check {
            description,
            derivative_plan: plan,
        });
    }
    output::check_paths(&cmd.job, cmd.json.as_deref())?;
    // The executable and Python must emit the very same native report.
    // Structured Python values travel out of band and never select a
    // different calculation or a shorter output format.
    let start = std::time::Instant::now();
    if cmd.json.is_none() && advanced::try_native_report(&argv, &cmd.job)? {
        return Ok(Outcome::Engine(EngineOutput::Native(
            advanced::records::finish_native(&cmd.job, start.elapsed().as_secs_f64())?,
        )));
    }
    if cmd.job.control.verbosity > 0 {
        println!("Behemoth-QC {}", env!("CARGO_PKG_VERSION"));
        println!("{}", cmd.describe());
    }
    // Display any numerical work before a potentially long pair of
    // geometry optimizations. Single points do not need a second preflight.
    let plan = if cmd.job.task.is_spectroscopy()
        || matches!(
            cmd.job.task,
            behemoth::engine::Task::Hessian | behemoth::engine::Task::Frequencies
        ) {
        cmd.job.derivative_plan()?
    } else {
        Vec::new()
    };
    for line in &plan {
        println!("{line}");
    }
    let result = cmd.job.run()?;
    output::display(&result, &plan)?;
    if let Some(path) = cmd.json {
        output::write_json(&path, &result)?
    }
    Ok(Outcome::Engine(EngineOutput::Library(Box::new(result))))
}
