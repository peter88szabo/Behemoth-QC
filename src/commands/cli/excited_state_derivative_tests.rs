//! Small, deterministic regressions for the excited-state derivative dispatch.
//! The deliberately coarse quadrature pins the selected surface and units.
//! These are regression values at fixed geometries, not reference spectra.

use super::*;
use std::sync::Arc;
use behemoth::correlation::dft::GridPruning;
use behemoth::hamiltonian::tddft::root_following::RootFollowing;

/// Use the CLI argument parser, including root, spin and integral validation.
/// The molecule below is supplied in memory. Keep the angular grid fixed so
/// comparisons with independent gradient points have no pruning uncertainty.
fn settings(method: &str, mode: &str, root: &str, extras: &[&str]) -> Result<Cli> {
    let args = [
        "--xyz",
        "unused.xyz",
        "--nproc",
        "1",
        "--method",
        method,
        "--basis",
        "6-31g",
        "--xc",
        "PBE",
        mode,
        "--tddft-ri",
        "--tddft-roots",
        "2",
        "--tddft-root",
        root,
    ];
    let mut cli = Cli::parse(args.iter().chain(extras).map(|s| s.to_string()).collect())?;
    cli.dft_grid.radial_points = 22;
    cli.dft_grid.angular_points = 50;
    cli.dft_grid.pruning = GridPruning::None;
    Ok(cli)
}

/// A closed-shell molecule with two separated transitions for both response
/// modes. The separation is in angstrom in the input and bohr internally.
fn h2() -> Molecule {
    Molecule::new(
        "2
state test
H 0 0 0
H 0 0 0.74
",
    )
    .basis("6-31g")
}

#[test]
fn derivative_requests_never_enter_ground_state_finite_differences() -> Result<()> {
    for method in ["rks", "uks"] {
        for flags in [
            &["--hessian"][..],
            &["--freq"],
            &["--gradient", "--freq"],
            &["--opt", "--freq"],
        ] {
            let cli = settings(method, "--tddft", "1", flags)?;
            let err = crate::advanced::run_kohn_sham_reference(&mut h2(), &cli, method == "uks", "PBE")
                .expect_err("a state derivative must go through the selected response root");
            assert!(err.to_string().contains("state-specific"), "{err}");
        }
    }
    Ok(())
}

#[test]
fn allow_triplet_and_reject_invalid_derivative_tolerances() -> Result<()> {
    settings("rks", "--tddft-tda", "1", &["--tddft-spin", "triplet"])?;
    for task in ["--gradient", "--freq", "--hessian", "--opt"] {
        settings(
            "rks",
            "--tddft-tda",
            "1",
            &[task, "--tddft-spin", "triplet"],
        )?;
    }
    for option in ["--tddft-grad-tolerance", "--tddft-zvector-tolerance"] {
        for value in ["0", "-1", "NaN", "inf"] {
            assert!(settings("rks", "--tddft", "1", &["--freq", option, value]).is_err());
        }
    }
    Ok(())
}

#[test]
fn opt_freq_keeps_the_initial_density_and_new_jobs_get_independent_anchors() -> Result<()> {
    let mut cli = settings(
        "rks",
        "--tddft",
        "2",
        &["--opt", "--freq", "--tddft-follow-root", "on"],
    )?;
    let first = cli
        .exact_response
        .resolved_options(&cli)
        .root_following
        .unwrap();
    let next = cli
        .exact_response
        .resolved_options(&cli)
        .root_following
        .unwrap();
    assert!(!Arc::ptr_eq(&first, &next));
    cli.exact_response.options.root_following = Some(RootFollowing::shared());
    let opt = ExcitedSurface::new(&cli, "optimization")?;
    cli.opt = false;
    let mut freq = ExcitedSurface::new(&cli, "vibrations")?;
    freq.prepare_stencil();
    assert!(Arc::ptr_eq(
        opt.response.root_following.as_ref().unwrap(),
        freq.response.root_following.as_ref().unwrap()
    ));
    Ok(())
}

/// An ordinary CLI derivative dispatch must validate both modes before
/// running the SCF. The coupled low-memory recurrence is unavailable.
#[test]
fn gradient_solver_controls_reach_both_spin_drivers() -> Result<()> {
    for method in ["rks", "uks"] {
        let options = ["--gradient", "--tddft-solver", "lowmem"];
        settings(method, "--tddft-tda", "1", &options)?;
        let error = settings(method, "--tddft", "1", &options).err().unwrap();
        assert!(error.to_string().contains("lowmem"));
        assert!(settings(
            method,
            "--tddft",
            "1",
            &["--gradient", "--tddft-maxiter", "0"]
        )
        .is_err());
        for mode in ["--tddft-tda", "--tddft"] {
            let at = |solver: &str| -> Result<_> {
                let cli = settings(
                    method,
                    mode,
                    "1",
                    &[
                        "--gradient",
                        "--tddft-solver",
                        solver,
                        "--tddft-grad-tolerance",
                        "1e-8",
                    ],
                )?;
                let surface = ExcitedSurface::new(&cli, "gradient")?;
                surface.displaced(&h2(), &cli)
            };
            let direct = at("dense")?;
            let solvers: &[&str] = if mode == "--tddft-tda" {
                &["davidson", "lowmem"]
            } else {
                &["davidson"]
            };
            for solver in solvers {
                let iterative = at(solver)?;
                assert!((direct.energy - iterative.energy).abs() < 1e-8);
                for (a, b) in direct
                    .gradient
                    .iter()
                    .flatten()
                    .zip(iterative.gradient.iter().flatten())
                {
                    assert!(
                        (a - b).abs() < 1e-7,
                        "{method} {mode} {solver} gradient mismatch {a} versus {b}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// The energy and diagonal force constant must depend on both the state and
/// the response model. Constants come from separate single-gradient jobs at
/// z_H2 +/- 0.005 bohr. The ground-state value would be about 0.386625 Eh/a0².
#[test]
fn displaced_forces_and_center_energy_belong_to_the_requested_root() -> Result<()> {
    for (method, mode, root, expected_e, expected_k) in [
        ("rks", "--tddft-tda", "1", -0.610774071025, 0.45217087),
        ("rks", "--tddft-tda", "2", -0.114138929355, 0.49009633),
        ("uks", "--tddft", "1", -0.771450325351, 0.45167278),
        ("uks", "--tddft", "2", -0.622377433827, 0.43031293),
    ] {
        // Historical references used exact SCF with an explicit fitted TD operator.
        let cli = settings(method, mode, root, &["--no-rijk", "--gradient", "--freq"])?;
        let mut surface = ExcitedSurface::new(&cli, "vibrations")?;
        surface.prepare_stencil();
        let mol = h2();
        let center = surface.displaced(&mol, &cli)?;
        assert_eq!(center.root + 1, cli.exact_response.root);
        assert!(
            (center.energy - expected_e).abs() < 2e-6,
            "{method} {mode} {root} {}",
            center.energy
        );
        let force_component = |dz: f64| -> Result<f64> {
            let mut xyz: Vec<_> = mol.xyz.iter().flatten().copied().collect();
            xyz[5] += dz;
            Ok(surface
                .displaced(&crate::advanced::displaced_molecule(&mol, &xyz), &cli)?
                .gradient[1][2])
        };
        let h = crate::advanced::NUMERICAL_HESSIAN_STEP_BOHR;
        let k = (force_component(h)? - force_component(-h)?) / (2.0 * h);
        assert!((k - expected_k).abs() < 2e-5, "{method} {mode} {root} {k}");
    }
    Ok(())
}

/// Keep the anchor fixed and deliberately ask for a different index on the
/// same geometry. This simulates disagreement between index and character
/// without relying on a particular diagonalizer's ordering at a crossing.
#[test]
fn energy_order_guard_rejects_relabeling_while_tracking_can_reselect() -> Result<()> {
    let mut cli = settings("rks", "--tddft-tda", "1", &["--hessian"])?;
    let mut surface = ExcitedSurface::new(&cli, "Hessian")?;
    surface.prepare_stencil();
    let mol = h2();
    let center = surface.displaced(&mol, &cli)?;
    surface.root = 1;
    let err = surface.displaced(&mol, &cli).err().unwrap();
    assert!(err.to_string().contains("moved to state"), "{err}");
    cli.exact_response.follow_root = true;
    let tracked = surface.displaced(&mol, &cli)?;
    assert_eq!(center.root, tracked.root);
    assert!((center.energy - tracked.energy).abs() < 1e-10);
    Ok(())
}

/// For HeH+ at 1 angstrom the signed derivative was also evaluated with
/// independent relaxed densities and a center-of-mass-preserving stretch.
/// This catches substitution of a ground-state or optical transition dipole.
#[test]
fn infrared_samples_use_the_relaxed_dipole_in_atomic_units() -> Result<()> {
    // Pin the orbital model used for the independent HeH+ reference.
    let cli = settings("rks", "--tddft-tda", "1", &["--charge", "1", "--freq", "--no-rijk"])?;
    let mut surface = ExcitedSurface::new(&cli, "IR")?;
    surface.prepare_stencil();
    let mol = Molecule::new(
        "2
IR
He 0 0 0
H 0 0 1
",
    )
    .charge(1)
    .basis("6-31g");
    let center = surface.displaced(&mol, &cli)?;
    assert!((center.dipole[2] - 0.685776653436).abs() < 2e-6);
    let amu = 1_822.888_486_209;
    let (a, b) = (mol.mass[0] * amu, mol.mass[1] * amu);
    let mu = |q: f64| -> Result<f64> {
        let mut xyz: Vec<_> = mol.xyz.iter().flatten().copied().collect();
        xyz[2] -= q * (b / (a * (a + b))).sqrt();
        xyz[5] += q * (a / (b * (a + b))).sqrt();
        Ok(surface
            .displaced(&crate::advanced::displaced_molecule(&mol, &xyz), &cli)?
            .dipole[2])
    };
    let slope = (mu(0.01)? - mu(-0.01)?) / 0.02;
    assert!((slope - 0.028778759902).abs() < 1e-6, "{slope}");
    Ok(())
}

/// D3 is a geometry-only addition in Hartree and Hartree/bohr. Verify the
/// optimizer and the vibrational driver include the same term exactly once.
#[test]
fn optimizer_and_stencil_apply_one_dispersion_correction() -> Result<()> {
    let mut cli = settings("rks", "--tddft-tda", "1", &["--opt", "--freq"])?;
    let mut mol = h2();
    let bare = ExcitedSurface::new(&cli, "bare")?.displaced(&mol, &cli)?;
    cli.dispersion = Some("d3bj".into());
    let correction = behemoth::dispersion::evaluate_molecular_corrections(
        &mol,
        &crate::advanced::dft_corrections_from_cli(&cli, &mol)?,
    )?;
    assert!(correction.energy.abs() > 1e-10);
    let point = ExcitedSurface::new(&cli, "vibrations")?.displaced(&mol, &cli)?;
    let (_, mut optimizer) = super::super::optimization::build_ao_evaluator(&cli, "optimization")?;
    let (energy, gradient) = optimizer(&mut mol)?;
    assert!((point.energy - bare.energy - correction.energy).abs() < 1e-10);
    assert!((point.energy - energy).abs() < 1e-10);
    assert!((point.gradient[1][2] - bare.gradient[1][2] - correction.gradient[1][2]).abs() < 1e-9);
    assert!((point.gradient[1][2] - gradient[1][2]).abs() < 1e-9);
    Ok(())
}

/// Parse both reference options and exercise a real TDA gradient with an
/// explicit reference on disk. A displaced restart must match the same
/// geometry evaluated in the original in-memory workflow.
#[test]
fn tda_gradient_restart_matches_the_same_displacement() -> Result<()> {
    let path = std::env::temp_dir().join(format!("behemoth-follow-cli-{}.ref", std::process::id()));
    let name = path.to_str().unwrap();
    let save = settings(
        "rks",
        "--tddft-tda",
        "1",
        &[
            "--opt",
            "--tddft-follow-root",
            "on",
            "--tddft-follow-write",
            name,
        ],
    )?;
    let surface = ExcitedSurface::new(&save, "optimization")?;
    let mut mol = h2();
    surface.displaced(&mol, &save)?;
    mol.atom[1].coord[2] += 0.003;
    mol.xyz[1] = mol.atom[1].coord;
    let original = surface.displaced(&mol, &save)?;
    let restart = settings(
        "rks",
        "--tddft-tda",
        "1",
        &[
            "--gradient",
            "--tddft-follow-root",
            "on",
            "--tddft-follow-read",
            name,
        ],
    )?;
    let resumed = ExcitedSurface::new(&restart, "gradient")?.displaced(&mol, &restart)?;
    assert_eq!(original.root, resumed.root);
    assert!((original.energy - resumed.energy).abs() < 1e-10);
    assert!((original.gradient[1][2] - resumed.gradient[1][2]).abs() < 1e-9);
    std::fs::remove_file(path)?;
    Ok(())
}

/// Differentiate the tracked energy of each separated H2 TDA state on
/// both sides of the geometry in bohr. This exercises the emission stages
/// and the two independent MECI evaluators through the real response solver.
/// Degenerate rotations are exercised separately on constructed densities.
#[test]
fn emission_and_meci_follow_both_sides_of_a_displacement() -> Result<()> {
    let mut cli = settings(
        "rks",
        "--tddft-tda",
        "1",
        &["--opt", "--tddft-follow-root", "on"],
    )?;
    cli.opt = false;
    cli.emission = true;
    cli.exact_response.options.root_following = Some(RootFollowing::shared());
    let mol = h2();
    let check = |job: &Cli, center: &ExcitedSurface, displaced: &ExcitedSurface| -> Result<f64> {
        let expected = job.exact_response.root - 1;
        let point = center.displaced(&mol, job)?;
        assert_eq!(point.root, expected);
        let sample = |dz: f64| -> Result<f64> {
            let mut xyz: Vec<_> = mol.xyz.iter().flatten().copied().collect();
            xyz[5] += dz;
            let nearby = displaced.displaced(&crate::advanced::displaced_molecule(&mol, &xyz), job)?;
            assert_eq!(nearby.root, expected);
            Ok(nearby.energy)
        };
        let h = 2e-4;
        let numerical = (sample(h)? - sample(-h)?) / (2.0 * h);
        let analytical = point.gradient[1][2];
        assert!(
            (numerical - analytical).abs() < 5e-5,
            "state {expected} analytic {analytical} numerical {numerical}"
        );
        Ok(point.energy)
    };
    let minimum = ExcitedSurface::new(&cli, "emission minimum")?;
    let frequencies = ExcitedSurface::new(&cli, "emission frequencies")?;
    let first = check(&cli, &minimum, &frequencies)?;
    cli.emission = false;
    cli.opt_meci = true;
    cli.meci_lower = 1;
    cli.meci_upper = 2;
    cli.exact_response.options.root_following = Some(RootFollowing::intersection(0, 1, true)?);
    let lower = ExcitedSurface::new(&cli, "lower MECI surface")?;
    let mut upper_cli = cli.clone();
    upper_cli.exact_response.root = 2;
    let upper = ExcitedSurface::new(&upper_cli, "upper MECI surface")?;
    let a = check(&cli, &lower, &lower)?;
    let b = check(&upper_cli, &upper, &upper)?;
    assert!((a - first).abs() < 1e-10 && b > a + 0.1);
    Ok(())
}

#[test]
fn emission_and_meci_accept_distinct_workflow_references() -> Result<()> {
    let mut cli = settings(
        "rks",
        "--tddft-tda",
        "1",
        &["--opt", "--tddft-follow-root", "on"],
    )?;
    cli.opt = false;
    cli.emission = true;
    cli.exact_response.validate(&cli)?;
    cli.exact_response.options.root_following = Some(RootFollowing::shared());
    let opt = ExcitedSurface::new(&cli, "emission minimum")?;
    let freq = ExcitedSurface::new(&cli, "emission frequencies")?;
    assert!(std::sync::Arc::ptr_eq(
        opt.response.root_following.as_ref().unwrap(),
        freq.response.root_following.as_ref().unwrap()
    ));
    cli.emission = false;
    cli.opt_meci = true;
    cli.meci_lower = 1;
    cli.meci_upper = 2;
    cli.exact_response.validate(&cli)?;
    cli.meci_upper = 1;
    assert!(cli.exact_response.validate(&cli).is_err());
    assert!(settings(
        "rks",
        "--tddft-tda",
        "1",
        &["--opt", "--tddft-follow-read", "file"]
    )
    .is_err());
    assert!(settings(
        "rks",
        "--tddft-tda",
        "1",
        &[
            "--opt",
            "--tddft-follow-root",
            "on",
            "--tddft-follow-read",
            "old",
            "--tddft-follow-write",
            "new"
        ]
    )
    .is_err());
    Ok(())
}

/// File jobs must select the electronic state on every route, including
/// the two explicit numerical keywords and opt-in fitted response.
#[test]
fn singlet_hessian_method_from_real_input() -> Result<()> {
    for mode in ["TDDFT", "TDDFT-TDA"] {
        for functional in ["SVWN5", "PBE", "PBE0", "B3LYP", "CAM-B3LYP"] {
            for task in ["Hessian", "Freq", "NumHessian", "NumFreq"] {
                let input = format!(
                    "method = RKS {functional} {mode}
basis = cc-pvdz
todo = {task}
@tddft
 roots = 2
 root = 2
 hessian_solver = matrix_free
end
charge = 0
multi = 1
xyz = [
 H 0 0 0
 H 0 0 0.74
]
"
                );
                let path = std::env::temp_dir().join(format!(
                    "td_hessian_{}_{mode}_{functional}_{task}.inp", std::process::id()
                ));
                std::fs::write(&path, input)?;
                let parsed = Cli::from_input_file(path.to_str().unwrap());
                std::fs::remove_file(path)?;
                let cli = parsed?;
                let surface = ExcitedSurface::new(&cli, "a Hessian")?;
                assert_eq!(surface.root, 1);
                assert_eq!(
                    surface.response.hessian_solver,
                    behemoth::hamiltonian::tddft::StateHessianSolver::MatrixFree
                );
                assert_eq!(cli.freq, task.ends_with("Freq"));
                assert_eq!(cli.hessian, task.ends_with("Hessian"));
                assert_eq!(surface.analytical(&h2(), &cli), !task.starts_with("Num"),
                    "{mode} {functional} {task}");
            }
        }
    }
    let cli = settings("rks", "--tddft", "1", &["--freq"])?;
    assert!(ExcitedSurface::new(&cli, "fitted")?.analytical(&h2(), &cli));
    Ok(())
}

/// Degenerate response must never reach an optimization, an isolated
/// derivative or a numerical stencil. Check both file and CLI parsing.
#[test]
fn multiplet_input_window_and_task() -> Result<()> {
    for task in [
        "Hessian",
        "Freq",
        "NumHessian",
        "NumFreq",
        "Opt Freq",
        "Energy",
    ] {
        let input = format!(
            "method = RKS PBE TDDFT
basis = cc-pvdz
todo = {task}
@tddft
 roots = 3
 root = 2
 degenerate_roots = 2
 hessian_solver = matrix_free
end
charge = 0
multi = 1
xyz = [
 H 0 0 0
 H 0 0 0.74
]
"
        );
        let path = std::env::temp_dir().join(format!(
            "td_hessian_multiplet_{}_{task}.inp",
            std::process::id()
        ));
        std::fs::write(&path, input)?;
        let parsed = Cli::from_input_file(path.to_str().unwrap());
        std::fs::remove_file(path)?;
        if matches!(task, "Hessian" | "Freq") {
            let cli = parsed?;
            assert_eq!(cli.exact_response.degenerate_roots, 2);
            assert_eq!(cli.exact_response.root, 2);
        } else {
            assert!(parsed.is_err(), "{task}");
        }
    }
    for count in ["0", "2", "3"] {
        assert!(settings(
            "rks",
            "--tddft",
            "2",
            &["--freq", "--tddft-degenerate-roots", count]
        )
        .is_err());
    }
    Ok(())
}

/// A genuine KXC-only functional is useful for gradient differences.
/// Verify the reason shown to the user on automatic selection. An
/// explicit NumFreq on PBE must never claim that LXC is missing.
#[test]
fn kxc_only_automatic_hessian_warning() -> Result<()> {
    let mut cli = settings("rks", "--tddft", "1", &["--freq"])?;
    cli.functional = Some("libxc:mgga_x_rscan+mgga_c_rscan".to_string());
    let surface = ExcitedSurface::new(&cli, "a Hessian")?;
    assert!(!surface.analytical(&h2(), &cli));
    let reason = surface.fallback_warning(&h2(), "TDDFT").unwrap();
    for phrase in [
        "Warning",
        "only a numerical",
        "mgga_x_rscan",
        "LXC",
        "analytical gradients",
    ] {
        assert!(reason.contains(phrase), "{reason}");
    }
    cli.functional = Some("PBE".to_owned());
    let surface = ExcitedSurface::new(&cli, "a Hessian")?;
    assert!(surface.fallback_warning(&h2(), "TDDFT").is_none());
    Ok(())
}

/// The two imaginary internal modes sort before translations and
/// rotations at this trial geometry. Only the six rigid columns should
/// lose their IR label. Retain the soft real mode of a linear molecule.
#[test]
fn excited_ir_keeps_the_imaginary_mode_in_the_internal_block() {
    let non_linear = [-7., -3., -1e-10, -1e-11, 0., 0., 1e-11, 1e-10, 5.];
    assert_eq!(
        state_mode_order(&non_linear, false),
        [2, 3, 4, 5, 6, 7, 0, 1, 8]
    );
    let linear = [-4., -1e-10, 0., 0., 0., 1e-10, 1e-8, 2., 3.];
    assert_eq!(state_mode_order(&linear, true), [1, 2, 3, 4, 5, 0, 6, 7, 8]);
}
