//! Moving-geometry regression coverage for the CLI's shared force evaluator.
use super::super::{run_ao_moldyn, TwoElectronChoice};
use super::*;
#[cfg(feature = "libxc")]
use std::time::Instant;
use behemoth::correlation::dft::GridPruning;
use behemoth::normalmode::fd_hessian::numerical_hessian_from_gradients;

const H2: &str = "2
H2
H 0 0 0
H 0 0 .80
";
// Use a nondegenerate open-shell state: OH's nearly degenerate pi solutions
// can rotate/switch between independently converged finite displacements.
const WATER_CATION: &str = "3
water cation
O 0 0 0
H .757 0 .586
H -.740 0 .600
";

fn settings(method: &str, functional: Option<&str>, multi: usize, rijk: bool) -> Cli {
    let mut args: Vec<String> = [
        "--xyz",
        "unused.xyz",
        "--method",
        method,
        "--nproc",
        "8",
        "--scf-mixer",
        "diis",
        "--scf-ethresh",
        "1e-12",
        "--scf-qconv",
        "1e-11",
        "--scf-gconv",
        "1e-10",
        "--scf-maxiter",
        "200",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    args.extend(["--multi".to_string(), multi.to_string()]);
    if multi != 1 { args.extend(["--charge".to_string(), "1".to_string()]); }
    if let Some(functional) = functional {
        args.extend(["--xc".to_string(), functional.to_string()]);
    }
    let composite = method == "hf-3c" || functional.is_some_and(|f| f.ends_with("-3c"));
    if !composite && method != "tasi" {
        args.extend(["--basis".to_string(), "def2-svp".to_string()]);
    }
    if rijk {
        args.extend(["--two-electron".to_string(), "rijk".to_string()]);
    }
    let mut cli = Cli::parse(args).unwrap();
    crate::advanced::apply_b97_3c_composite_defaults(&mut cli).unwrap();
    crate::advanced::apply_r2scan_3c_composite_defaults(&mut cli).unwrap();
    crate::advanced::apply_pbeh_3c_composite_defaults(&mut cli).unwrap();
    crate::advanced::apply_b3lyp_3c_composite_defaults(&mut cli).unwrap();
    crate::advanced::apply_hf3c_composite_defaults(&mut cli).unwrap();
    // Fixed quadrature makes these force-consistency tests independent of a
    // geometry-dependent pruning decision. Production grid choices are unchanged.
    cli.dft_grid.radial_points = 75;
    cli.dft_grid.angular_points = 302;
    cli.dft_grid.pruning = GridPruning::None;
    cli
}

fn molecule(cli: &Cli) -> Molecule {
    let m = Molecule::new(if cli.multiplicity == 1 { H2 } else { WATER_CATION })
        .multi(cli.multiplicity).charge(cli.charge);
    if let Some(basis) = &cli.basis {
        m.basis(basis)
    } else {
        m
    }
}

fn displaced(m: &Molecule, axis: usize, delta: f64) -> Molecule {
    let mut result = m.clone();
    result.xyz[1][axis] += delta;
    result.atom[1].coord[axis] += delta;
    result
}

fn max_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn workflow_settings_keep_grid_response_guess_and_backend() {
    let mut cli = settings("uks", Some("pbe0"), 2, true);
    cli.ab_initio_scf.initial_guess =
        Some(behemoth::hamiltonian::hartree_fock::RhfInitialGuess::CoreHamiltonian);
    cli.ab_initio_scf.level_shift = Some(0.25);
    let options = dft_options(&cli, None);
    assert!(options.grid_response);
    assert_eq!(options.grid.radial_points, cli.dft_grid.radial_points);
    assert_eq!(options.grid.angular_points, cli.dft_grid.angular_points);
    assert_eq!(options.grid.pruning, cli.dft_grid.pruning);
    assert_eq!(options.level_shift, 0.25);
    assert_eq!(
        options.initial_guess,
        cli.ab_initio_scf.initial_guess.unwrap()
    );
    assert_eq!(options.energy_tolerance, 1e-12);
    assert!(matches!(
        options.two_electron_mode,
        behemoth::correlation::dft::DftTwoElectronMode::Rijk(_)
    ));
    assert!(options.molecular_corrections.d4.is_none());
}

#[test]
fn workflow_parser_enables_supported_references_and_preserves_other_gates() {
    let supported = [
        ("hf", None, 1, true),
        ("rks", Some("pbe"), 1, true),
        ("rks", Some("pbe0"), 1, true),
        ("rks", Some("r2scan"), 1, true),
        ("uks", Some("svwn5"), 2, true),
        ("uks", Some("pbe"), 2, true),
        ("uks", Some("pbe0"), 2, true),
        ("uks", Some("r2scan"), 2, true),
        ("uks", Some("tpssh"), 2, true),
        ("uhf", None, 2, false),
        ("rohf", None, 2, false),
        ("mp2", None, 1, false),
        ("ri-mp2", None, 1, false),
        ("tasi", None, 1, false),
    ];
    for (method, functional, multi, rijk) in supported {
        let cli = settings(method, functional, multi, rijk);
        for task in [
            behemoth::driver::CalculationTask::MinimumOptimization,
            behemoth::driver::CalculationTask::MolecularDynamics,
            behemoth::driver::CalculationTask::Hessian,
            behemoth::driver::CalculationTask::Frequencies,
        ] {
            let mut request = cli.calculation_request();
            request.add_task(task);
            assert!(
                behemoth::driver::resolve_capabilities(&request)
                    .unsupported_tasks(&request)
                    .is_empty(),
                "{method} {functional:?} {task:?}"
            );
        }
        for flag in ["--opt", "--freq", "--hessian", "--moldyn"] {
            let mut args = vec![
                "--xyz",
                "unused.xyz",
                "--method",
                method,
                "--basis",
                "def2-svp",
                flag,
            ];
            if method == "tasi" {
                args.retain(|a| *a != "--basis" && *a != "def2-svp");
            }
            if rijk {
                args.extend(["--two-electron", "rijk"]);
            }
            if let Some(f) = functional {
                args.extend(["--xc", f]);
            }
            let multi = multi.to_string();
            args.extend(["--multi", &multi, "--nproc", "8"]);
            assert!(Cli::parse(args.into_iter().map(str::to_owned).collect()).is_ok());
        }
    }
    // The fitted gradient paths now cover open-shell HF, restricted LDA
    // and hybrid meta-GGA alongside the other RI-JK references. Verify
    // both construction and the analytical-gradient capability flag.
    for (method, functional, multi, rijk) in [
        ("uhf", None, 2, true),
        ("rohf", None, 2, true),
        ("rks", Some("svwn5"), 1, true),
        ("rks", Some("tpssh"), 1, true),
        ("ump2", None, 2, false),
    ] {
        let cli = settings(method, functional, multi, rijk);
        assert!(cli.resolved_capabilities().capabilities.analytic_gradient);
        assert!(build_ao_evaluator(&cli, "test MD").is_ok(), "{method} {functional:?}");
    }
    let cli = settings("uks", Some("r2scan-3c"), 2, true);
    for task in [
        behemoth::driver::CalculationTask::Scan,
        behemoth::driver::CalculationTask::ReactionPath,
        behemoth::driver::CalculationTask::ConformerSearch,
    ] {
        let mut request = cli.calculation_request();
        request.add_task(task);
        assert_eq!(
            behemoth::driver::resolve_capabilities(&request).unsupported_tasks(&request),
            vec![task]
        );
    }
}

#[cfg(feature = "libxc")]
#[test]
fn composite_workflow_forces_match_corrected_single_points_at_two_geometries() {
    let started = Instant::now();
    for (method, functional, multi, rijk) in [
        ("rks", "r2scan-3c", 1, true),
        ("uks", "r2scan-3c", 2, true),
        ("rks", "b97-3c", 1, true),
        ("uks", "b97-3c", 2, true),
        ("rks", "pbeh-3c", 1, true),
        ("uks", "pbeh-3c", 2, true),
        ("rks", "b3lyp-3c", 1, false),
        ("uks", "b3lyp-3c", 2, true),
    ] {
        let cli = settings(method, Some(functional), multi, rijk);
        let mut m = molecule(&cli);
        let (label, mut force) = build_ao_evaluator(&cli, "test").unwrap();
        for delta in [0.0, 0.017] {
            eprintln!("checking {label}, displacement {delta} bohr");
            m = displaced(&m, 2, delta);
            let (energy, gradient) = force(&mut m).unwrap();
            let mut options = dft_options(&cli, None);
            options.molecular_corrections = dft_corrections_from_cli(&cli, &m).unwrap();
            let correction =
                evaluate_molecular_corrections(&m, &options.molecular_corrections).unwrap();
            assert!(
                correction.energy.abs() > 1e-8,
                "test must exercise corrections"
            );
            let (expected_energy, expected_gradient) = if is_pbeh_3c_functional(functional) {
                if multi == 1 {
                    let r = m
                        .density_functional_closed_shell_pbeh_3c_gradient(&options)
                        .unwrap();
                    (r.rks.total_energy, r.gradient)
                } else {
                    let r = m
                        .density_functional_unrestricted_pbeh_3c_gradient(&options)
                        .unwrap();
                    (r.uks.total_energy, r.gradient)
                }
            } else {
                let spec = named_libxc_method(functional).unwrap();
                if multi == 1 {
                    let r = m
                        .density_functional_closed_shell_libxc_gradient(&options, spec)
                        .unwrap();
                    (r.rks.total_energy, r.gradient)
                } else {
                    let r = m
                        .density_functional_unrestricted_libxc_gradient(&options, spec)
                        .unwrap();
                    (r.uks.total_energy, r.gradient)
                }
            };
            assert!(
                (energy - expected_energy).abs() < 2e-10,
                "{label}: energy mismatch"
            );
            assert!(
                max_diff(&gradient, &expected_gradient) < 2e-9,
                "{label}: gradient mismatch"
            );
            for axis in 0..3 {
                assert!(
                    gradient.iter().map(|g| g[axis]).sum::<f64>().abs() < 1e-8,
                    "{label}: net force"
                );
            }
        }
    }
    eprintln!(
        "composite moving-geometry checks: {:.3} s",
        started.elapsed().as_secs_f64()
    );
}

#[test]
fn hf3c_workflow_adds_corrections_and_forces_are_energy_derivatives() {
    for (method, functional, multi, rijk) in [
        ("hf-3c", None, 1, true),
        ("uks", Some("r2scan-3c"), 2, true),
    ] {
        let cli = settings(method, functional, multi, rijk);
        let mut m = molecule(&cli);
        let (_, mut force) = build_ao_evaluator(&cli, "test").unwrap();
        let (energy, gradient) = force(&mut m).unwrap();
        if cli.hf3c {
            let r = restricted_hartree_fock_gradient(&mut m, &rhf_options_from_cli(&cli)).unwrap();
            let correction =
                evaluate_molecular_corrections(&m, &hf_corrections_from_cli(&cli, &m).unwrap())
                    .unwrap();
            assert!(correction.energy.abs() > 1e-8);
            assert!((energy - r.rhf.total_energy - correction.energy).abs() < 1e-11);
            let expected: Vec<[f64; 3]> = r
                .gradient
                .iter()
                .zip(correction.gradient.iter())
                .map(|(g, c)| [g[0] + c[0], g[1] + c[1], g[2] + c[2]])
                .collect();
            assert!(max_diff(&gradient, &expected) < 1e-10);
        }
        let h = 2e-4;
        let ep = force(&mut displaced(&m, 2, h)).unwrap().0;
        let em = force(&mut displaced(&m, 2, -h)).unwrap().0;
        let error = ((ep - em) / (2.0 * h) - gradient[1][2]).abs();
        eprintln!("{method} {functional:?}: force FD error {error:e}");
        assert!(error < 5e-7);
    }
}

#[test]
fn rijk_numerical_hessian_matches_energy_curvature() {
    for (method, functional, multi) in [
        ("hf", None, 1),
        ("uks", Some("pbe0"), 2),
        ("uks", Some("r2scan-3c"), 2),
    ] {
        let cli = settings(method, functional, multi, true);
        let mut m = molecule(&cli);
        let (_, mut force) = build_ao_evaluator(&cli, "Hessian regression").unwrap();
        eprintln!("Hessian check: {method} {functional:?}");
        let e0 = force(&mut m).unwrap().0;
        let coords: Vec<f64> = m.xyz.iter().flatten().copied().collect();
        let h = 1e-3;
        let hessian = numerical_hessian_from_gradients(&coords, h, 0, |coords| {
            let mut moved = m.clone();
            for (atom, q) in coords.chunks_exact(3).enumerate() {
                moved.xyz[atom] = [q[0], q[1], q[2]];
                moved.atom[atom].coord = moved.xyz[atom];
            }
            Ok(force(&mut moved)?.1.into_iter().flatten().collect())
        })
        .unwrap();
        let ep = force(&mut displaced(&m, 2, h)).unwrap().0;
        let em = force(&mut displaced(&m, 2, -h)).unwrap().0;
        let curvature = (ep - 2.0 * e0 + em) / (h * h);
        assert!(
            (curvature - hessian[(5, 5)]).abs() < 5e-5,
            "{method}: Hessian/energy curvature"
        );
        for row in 0..coords.len() {
            for axis in 0..3 {
                assert!(
                    (0..m.natoms).map(|atom| hessian[(row, 3*atom+axis)]).sum::<f64>().abs() < 2e-5,
                    "{method}: translational mode"
                );
            }
        }
    }
}

#[test]
fn rijk_and_tasi_md_advance_with_both_ensembles() {
    for (index, (method, functional, multi, rijk)) in [
        ("hf", None, 1, true),
        ("uks", Some("r2scan-3c"), 2, true),
        ("tasi", None, 1, false),
    ]
    .into_iter()
    .enumerate()
    {
        for ensemble in [
            behemoth::moldyn::MdEnsemble::Nve,
            behemoth::moldyn::MdEnsemble::Nvt,
        ] {
            let mut cli = settings(method, functional, multi, rijk);
            cli.moldyn = Some(ensemble);
            let mut config = crate::advanced::md_config(&cli).unwrap();
            config.steps = 3;
            config.timestep_fs = 0.05;
            config.initial_temperature = Some(50.0);
            config.random_seed = Some(7);
            config.spectrum_output = None;
            let path = std::env::temp_dir().join(format!(
                "behemoth-rijk-md-{}-{index}-{ensemble:?}.xyz",
                std::process::id()
            ));
            config.trajectory_path = path.to_string_lossy().into_owned();
            let mut m = molecule(&cli);
            let initial = m.xyz.clone();
            let result = run_ao_moldyn(&mut m, &cli, config);
            let trajectory = std::fs::read_to_string(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            let (_, result) = result.unwrap();
            assert_eq!(result.steps, 3);
            assert_eq!(trajectory.lines().count(), 4 * (m.natoms + 2));
            assert!(
                max_diff(&initial, &m.xyz) > 1e-8,
                "{method}: geometry did not advance"
            );
            assert!(m.xyz.iter().flatten().all(|x| x.is_finite()));
            for (xyz, atom) in m.xyz.iter().zip(m.atom.iter()) {
                assert_eq!(*xyz, atom.coord);
            }
        }
    }
}

#[test]
fn md_rejects_ambiguous_frequency_combinations() {
    for extra in ["--gradient", "--freq", "--hessian"] {
        let args = [
            "--xyz",
            "unused.xyz",
            "--method",
            "hf",
            "--basis",
            "def2-svp",
            "--moldyn",
            "NVE",
            extra,
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert!(Cli::parse(args)
            .unwrap_err()
            .to_string()
            .contains("run MD separately"));
    }
    let args = [
        "--xyz",
        "unused.xyz",
        "--method",
        "hf",
        "--basis",
        "def2-svp",
        "--two-electron",
        "rijk",
        "--opt",
        "--moldyn",
        "NVE",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert!(Cli::parse(args).is_ok());
    assert_eq!(
        settings("hf", None, 1, true).two_electron,
        TwoElectronChoice::Rijk
    );
}
