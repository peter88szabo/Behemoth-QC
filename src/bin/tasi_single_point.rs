use anyhow::{bail, Context, Result};
use std::env;
use std::fs;
use std::path::PathBuf;

use behemoth::hamiltonian::tasi_eht_hamiltonian::TasiEhtParams;
use behemoth::molecule::Molecule;

#[derive(Debug, Clone)]
struct Cli {
    xyz: PathBuf,
    params: PathBuf,
    charge: isize,
    multiplicity: usize,
    tol: f64,
    closed_shell_only: bool,
}

fn main() -> Result<()> {
    let cli = parse_args(env::args().skip(1).collect())?;
    let xyz = fs::read_to_string(&cli.xyz)
        .with_context(|| format!("failed to read XYZ {}", cli.xyz.display()))?;
    let params = if cli.params.as_os_str().is_empty() {
        TasiEhtParams::from_default_json_file()?
    } else {
        load_params(&cli.params)?
    };

    let mut mol = Molecule::try_new(&xyz)?
        .name(
            cli.xyz
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("tasi_single_point"),
        )
        .charge(cli.charge)
        .multi(cli.multiplicity)
        .basis("sto-3g");

    let res = if cli.closed_shell_only {
        mol.tasi_eht_energy_closed_shell(&params, cli.tol)?
    } else {
        mol.tasi_eht_energy(&params, cli.tol)?
    };

    println!("Tasi SEOEM single point");
    println!("  xyz    : {}", cli.xyz.display());
    if cli.params.as_os_str().is_empty() {
        println!("  Embedded TASI parameters");
    } else {
        println!("  Parameters {}", cli.params.display());
    }
    println!("  charge : {}", cli.charge);
    println!("  multi  : {}", cli.multiplicity);
    println!("  nelec  : {}", res.nelec);
    println!("  Eelec  : {:.14} Eh", res.e_elec);
    println!("  Erep   : {:.14} Eh", res.e_rep);
    println!("  E0     : {:.14} Eh", res.e0);
    println!("  Edisp  : {:.14} Eh", res.e_disp);
    println!("  Etotal : {:.14} Eh", res.e_tot);
    Ok(())
}

fn load_params(path: &PathBuf) -> Result<TasiEhtParams> {
    let s = path.to_string_lossy();
    match path.extension().and_then(|e| e.to_str()) {
        Some("json") => TasiEhtParams::from_json_file(&s),
        _ => TasiEhtParams::from_file(&s),
    }
}

fn parse_args(args: Vec<String>) -> Result<Cli> {
    let mut cli = Cli {
        xyz: PathBuf::new(),
        params: PathBuf::new(),
        charge: 0,
        multiplicity: 1,
        tol: 1.0e-10,
        closed_shell_only: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--xyz" => {
                i += 1;
                cli.xyz = PathBuf::from(value(&args, i, "--xyz")?);
            }
            "--tasi-params" => {
                i += 1;
                cli.params = PathBuf::from(value(&args, i, "--tasi-params")?);
            }
            "--charge" => {
                i += 1;
                cli.charge = value(&args, i, "--charge")?.parse()?;
            }
            "--multi" => {
                i += 1;
                cli.multiplicity = value(&args, i, "--multi")?.parse()?;
            }
            "--tol" => {
                i += 1;
                cli.tol = value(&args, i, "--tol")?.parse()?;
            }
            "--closed-shell-only" => {
                cli.closed_shell_only = true;
            }
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => bail!("unknown argument `{other}`; use --help"),
        }
        i += 1;
    }
    if cli.xyz.as_os_str().is_empty() {
        bail!("missing --xyz FILE");
    }
    Ok(cli)
}

fn value<'a>(args: &'a [String], i: usize, flag: &str) -> Result<&'a str> {
    args.get(i)
        .map(|s| s.as_str())
        .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
}

fn print_help() {
    println!(
        "Tasi SEOEM single-point energy

  --xyz FILE
  --tasi-params FILE
  --charge Q
  --multi M
  --tol T
  --closed-shell-only"
    );
}
