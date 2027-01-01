//! Thin executable adapter. Chemistry lives in the library.

#[path = "commands/driver.rs"]
mod advanced;
#[path = "cli/args.rs"]
mod args;
#[path = "cli/output.rs"]
mod output;

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("behemoth: {e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> anyhow::Result<()> {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    if argv.iter().any(|a| a.ends_with(".vibronic.toml")) {
        return match argv.as_slice() {
            [file] => output::replay(file, false),
            [flag, file] if flag == "--check" => output::replay(file, true),
            [file, flag] if flag == "--check" => output::replay(file, true),
            _ => anyhow::bail!("usage: behemoth [--check] spectrum.vibronic.toml"),
        };
    }
    if args::native_help(&argv) {
        return advanced::execute(argv, false);
    }
    let parsed = args::parse(argv.iter().cloned());
    let cmd = match parsed {
        Ok(None) => return Ok(()),
        Ok(Some(cmd)) if !cmd.requires_specialized_driver() => cmd,
        Ok(Some(cmd)) => {
            anyhow::ensure!(
                cmd.json.is_none(),
                "this calculation writes its method-specific report and has no --json output"
            );
            return args::run_specialized(argv);
        }
        Err(_) if args::supports_specialized(&argv) => {
            // Some native controls are absent from the convenience schema.
            // Only dispatch a file or a complete method command. A failed
            // electronic calculation is never retried on a different path.
            // The method-specific parser owns diagnostics for this path.
            // A valid job may fail later, e.g. because tuning reached a bound.
            return args::run_specialized(argv);
        }
        Err(err) => return Err(err),
    };
    if cmd.check {
        let plan = cmd.job.derivative_plan()?;
        println!("Valid input  {}", cmd.describe());
        for line in plan {
            println!("{line}");
        }
        return Ok(());
    }
    output::check_paths(&cmd.job, cmd.json.as_deref())?;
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
    Ok(())
}
