//! External-charge frontend routing; reject unsupported tasks before execution.
use super::*;
use behemoth::embedding::{EmbeddingGradient, LengthUnit, PointChargeEnvironment};
use behemoth::molecule::Molecule;

/// Check single-point tasks and file names before opening any output.
/// Fixed charges are part of the one-electron Hamiltonian. A workflow that
/// rebuilds its molecule without that field solves a different problem.
/// A gradient writer must also support every requested set of centres.
pub(super) fn validate(cli: &Cli) -> Result<()> {
    if cli.point_charge_pcgrad.is_some() && (cli.point_charge_file.is_none() || !cli.gradient) {
        bail!("--pcgrad requires both --point-charges and --gradient");
    }
    if cli.embedding_requested && cli.point_charge_file.is_none() {
        bail!("embedding requires --point-charges (input: point_charges = FILE)");
    }
    if cli.point_charge_file.is_none() && !cli.engrad {
        return Ok(());
    }
    let engrad = engrad_path(cli);
    for output in [cli.point_charge_pcgrad.as_ref(), engrad.as_ref()]
        .into_iter()
        .flatten()
    {
        let output = normalized_path(output)?;
        for input in [
            Some(&cli.xyz_path),
            cli.point_charge_file.as_ref(),
            cli.input_source.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            if output == normalized_path(input)? {
                bail!("gradient output must differ from the charge and molecular input files");
            }
        }
    }
    if let (Some(qm), Some(mm)) = (&engrad, &cli.point_charge_pcgrad) {
        if normalized_path(qm)? == normalized_path(mm)? {
            bail!("--engrad and --pcgrad must name different output files");
        }
    }
    if cli.emission || cli.opt_meci {
        bail!(
            "Emission and MECI do not support fixed point charges or --engrad. \
             Use a single-point TDDFT or TDA gradient for an embedded state."
        );
    }
    if cli.gradient && super::gw_geometry::requested(cli) {
        bail!(
            "GW-family and dRPA gradients do not support fixed point charges or --engrad. \
             Run an unembedded gradient without these options."
        );
    }
    if cli.method == MethodChoice::Xtb {
        if cli.point_charge_file.is_some() && (cli.multiplicity != 1 || cli.spin != SpinPol::Rhf) {
            bail!("xTB damped point-charge embedding requires closed-shell RHF");
        }
        return Ok(());
    }
    if cli.nao.species_dir.is_some()
        || !matches!(
            cli.method,
            MethodChoice::Hf
                | MethodChoice::Uhf
                | MethodChoice::Rohf
                | MethodChoice::Rks
                | MethodChoice::Uks
                | MethodChoice::Tasi
        )
    {
        bail!("Point-charge embedding and --engrad support Gaussian HF/UHF/ROHF/RKS/UKS, GFN1-xTB, and TASI");
    }
    if cli.opt
        || cli.hessian
        || cli.freq
        || cli.scan
        || cli.conformer_search
        || cli.has_new_optimizer_task()
        || cli.moldyn.is_some()
        || cli.casci
    {
        bail!("Point-charge embedding and --engrad currently support single-point energies, gradients and excitation spectra; the requested follow-up workflow is not enabled");
    }
    // A fixed field changes the reference, with no density-response kernel.
    // MM sites are outside the QM basis, grid and fitting domains. The
    // response validator selects the supported single-point TDDFT and TDA
    // gradients, which also differentiate the external potential.
    Ok(())
}

fn normalized_path(path: &std::path::Path) -> Result<PathBuf> {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return Ok(canonical);
    }
    let absolute = if path.is_absolute() {
        path.to_owned()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    Ok(normalized)
}

pub(crate) fn prepare(molecule: &mut Molecule, cli: &Cli) -> Result<()> {
    let Some(path) = &cli.point_charge_file else {
        return Ok(());
    };
    if cli.method == MethodChoice::Xtb {
        return Ok(());
    }
    if cli.method == MethodChoice::Tasi {
        let environment = behemoth::hamiltonian::xtb_hamiltonian::PointChargeEmbedding::from_external_point_charge_file(&path.to_string_lossy())?;
        println!("TASI damped Mulliken embedding: {} external point charges (coordinates in Angstrom)", environment.charges.len());
        molecule.method.point_charge_embedding = Some(environment);
        return Ok(());
    }
    let environment = PointChargeEnvironment::from_file(path, LengthUnit::Angstrom)?;
    println!(
        "Coulomb electrostatic embedding: {} external point charges (coordinates in Angstrom)",
        environment.charges().len()
    );
    molecule.method.coulomb_embedding = Some(environment);
    Ok(())
}

pub(crate) fn finish_gradient(cli: &Cli, gradient: Option<&EmbeddingGradient>) -> Result<()> {
    let Some(gradient) = gradient else {
        return Ok(());
    };
    println!("\nExternal point-charge gradient (Hartree/bohr; dE/dR)");
    for (site, row) in gradient.point_charge_gradient.iter().enumerate() {
        println!(
            "{:>6} {:>20.12e} {:>20.12e} {:>20.12e}",
            site + 1,
            row[0],
            row[1],
            row[2]
        );
    }
    if let Some(path) = &cli.point_charge_pcgrad {
        behemoth::hamiltonian::xtb_hamiltonian::write_external_point_charge_gradient(
            &path.to_string_lossy(),
            &gradient.point_charge_gradient,
        )?;
        println!("Wrote external point-charge gradient: {}", path.display());
    }
    Ok(())
}

fn engrad_path(cli: &Cli) -> Option<PathBuf> {
    cli.engrad.then(|| {
        // Endpoint jobs invoked with flags have no single XYZ path.
        // Input-file jobs keep their usual input-derived output name.
        if cli.opt_ts_with_rda && cli.input_source.is_none() {
            PathBuf::from("transition_state_optimized.engrad")
        } else {
            cli.input_source
                .as_ref()
                .unwrap_or(&cli.xyz_path)
                .with_extension("engrad")
        }
    })
}

/// The two sections consumed by the supplied external QM/MM wrapper protocol.
/// Components are dE/dR in atom order, x/y/z, one number per line.
pub(crate) fn write_engrad(cli: &Cli, energy: f64, gradient: &[[f64; 3]]) -> Result<()> {
    crate::advanced::records::gradient(Some(energy), gradient);
    let Some(path) = engrad_path(cli) else {
        return Ok(());
    };
    if !energy.is_finite() || gradient.iter().flatten().any(|x| !x.is_finite()) {
        bail!("cannot export non-finite energy or gradient");
    }
    let mut output = format!("# The current total energy in Eh\n\n{energy:22.15e}\n# The current gradient in Eh/bohr\n\n");
    for value in gradient.iter().flatten() {
        output.push_str(&format!("{value:22.15e}\n"));
    }
    std::fs::write(&path, output)?;
    println!("Wrote QM energy and gradient: {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(method: &str, extra: &[&str]) -> Result<Cli> {
        let mut args = vec![
            "--xyz",
            "water.xyz",
            "--method",
            method,
            "--basis",
            "sto-3g",
            "--point-charges",
            "charges.pc",
        ];
        if method == "rks" || method == "uks" {
            args.extend(["--functional", "PBE"]);
        }
        args.extend_from_slice(extra);
        Cli::parse(args.into_iter().map(str::to_string).collect())
    }
    #[test]
    fn embedding_cli_routes_gaussian_energy_and_gradient_requests() {
        for method in ["hf", "uhf", "rohf", "rks", "uks", "xtb", "tasi"] {
            let spin = if method == "uhf" || method == "rohf" || method == "uks" {
                vec!["--multi", "2"]
            } else {
                vec![]
            };
            let mut flags = spin.clone();
            flags.extend(["--gradient", "--pcgrad", "charges.grad", "--engrad"]);
            let cli = parse(method, &flags).unwrap();
            assert!(cli.gradient);
            assert!(cli.engrad);
            assert_eq!(cli.point_charge_pcgrad, Some(PathBuf::from("charges.grad")));
            assert!(parse(method, &spin).is_ok());
        }
    }
    #[test]
    fn embedding_cli_rejects_unwired_workflows_and_incomplete_output_requests() {
        for flags in [
            vec!["--opt"],
            vec!["--hessian"],
            vec!["--freq"],
            vec!["--pcgrad", "charges.grad"],
            vec!["--gradient", "--engrad", "--pcgrad", "./water.engrad"],
            vec!["--gradient", "--pcgrad", "charges.pc"],
            vec!["--gradient", "--pcgrad", "./charges.pc"],
            vec!["--gradient", "--pcgrad", "water.xyz"],
        ] {
            assert!(parse("rks", &flags).is_err(), "accepted {flags:?}");
        }
        assert!(parse("mp2", &[]).is_err());
        let args = [
            "--xyz",
            "oh.xyz",
            "--method",
            "xtb",
            "--multi",
            "2",
            "--opt",
            "--point-charges",
            "charges.pc",
        ];
        assert!(Cli::parse(args.into_iter().map(str::to_string).collect()).is_err());
    }
    #[test]
    fn embedding_input_file_resolves_charge_and_gradient_paths_relative_to_input() {
        let folder =
            std::env::temp_dir().join(format!("behemoth_embedding_input_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("job.inp");
        std::fs::write(
            &path,
            "method = RKS PBE
basis = sto-3g
todo = engrad embedding
point_charges = environment.pc
pcgrad = environment.grad
xyz = [
O 0 0 0
H 0 0 0.96
H 0.9 0 -0.24
]
",
        )
        .unwrap();
        let parsed = Cli::from_input_file(path.to_str().unwrap());
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&folder).unwrap();
        let cli = parsed.unwrap();
        assert_eq!(cli.point_charge_file, Some(folder.join("environment.pc")));
        assert!(cli.engrad);
        assert_eq!(engrad_path(&cli), Some(folder.join("job.engrad")));
        assert_eq!(
            cli.point_charge_pcgrad,
            Some(folder.join("environment.grad"))
        );
    }
    #[test]
    fn semiempirical_input_files_enable_embedding_and_engrad() {
        let folder = std::env::temp_dir().join(format!("behemoth_semi_input_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for method in ["xtb", "tasi"] {
            let path = folder.join(format!("{method}.inp"));
            std::fs::write(
                &path,
                format!(
                    "method = {method}
todo = engrad embedding
point_charges = charges.pc
pcgrad = {method}.pcgrad
xyz = [
O 0 0 0
H 0 0 0.96
H 0.91 0 -0.24
]
"
                ),
            )
            .unwrap();
            let cli = Cli::from_input_file(path.to_str().unwrap()).unwrap();
            assert!(cli.engrad && cli.gradient);
            assert_eq!(engrad_path(&cli), Some(folder.join(format!("{method}.engrad"))));
            assert_eq!(cli.point_charge_pcgrad, Some(folder.join(format!("{method}.pcgrad"))));
            assert_eq!(cli.point_charge_file, Some(folder.join("charges.pc")));
            std::fs::remove_file(path).unwrap();
        }
        std::fs::remove_dir(folder).unwrap();
    }

    #[test]
    fn engrad_protocol_preserves_energy_sign_and_atom_xyz_order() {
        let path =
            std::env::temp_dir().join(format!("behemoth_engrad_{}.engrad", std::process::id()));
        let mut cli = parse("hf", &["--gradient"]).unwrap();
        cli.engrad = true;
        cli.xyz_path = path.with_extension("xyz");
        assert_eq!(engrad_path(&cli), Some(path.clone()));
        write_engrad(
            &cli,
            -75.1234567890123,
            &[[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6]],
        )
        .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let numbers: Vec<f64> = text
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| l.trim().parse().unwrap())
            .collect();
        assert_eq!(
            numbers,
            [-75.1234567890123, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6]
        );
        assert!(text.contains("# The current total energy in Eh\n"));
        assert!(text.contains("# The current gradient in Eh/bohr\n"));
    }
    #[test]
    fn engrad_implies_gradient_and_embedding_requires_charges() {
        let arguments = [
            "--xyz",
            "water.xyz",
            "--method",
            "hf",
            "--basis",
            "sto-3g",
            "--engrad",
        ];
        let cli = Cli::parse(arguments.into_iter().map(str::to_string).collect()).unwrap();
        assert!(cli.gradient && cli.engrad);
        let mut missing: Vec<_> = arguments.into_iter().map(str::to_string).collect();
        missing.push("--embedding".to_string());
        assert!(Cli::parse(missing).is_err());
        let mut tasks = Vec::new();
        super::super::input::append_todo_arguments("engrad", &mut tasks).unwrap();
        assert_eq!(tasks, ["--engrad"]);
    }
}
