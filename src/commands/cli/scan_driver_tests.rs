use super::*;
fn settings() -> Cli {
    Cli::parse(
        [
            "--xyz",
            "water.xyz",
            "--method",
            "hf",
            "--basis",
            "sto-3g",
            "--scan",
            "--scan-coordinate",
            "bond",
            "--scan-atoms",
            "1,2",
            "--scan-start",
            "0.95",
            "--scan-end",
            "1.05",
            "--scan-points",
            "3",
            "--opt-coord",
            "pulay-redundant-internal",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
    )
    .unwrap()
}
fn water() -> (Vec<String>, Vec<f64>, ConnectivityModel) {
    (
        vec!["O".into(), "H".into(), "H".into()],
        [0., 0., 0., 0.96, 0., 0., -0.24, 0.93, 0.]
            .iter()
            .map(|x| x / BOHR_TO_ANGSTROM)
            .collect(),
        ConnectivityModel {
            rcov_disp: vec![1.66, 0.78, 0.78],
            kcn: 7.5,
            facmin: 0.6,
        },
    )
}
struct PairPotential;
impl Objective for PairPotential {
    fn energy(&mut self, x: &[f64]) -> anyhow::Result<f64> {
        let mut g = vec![0.; x.len()];
        self.energy_gradient(x, &mut g)
    }
    fn gradient(&mut self, x: &[f64], g: &mut [f64]) -> anyhow::Result<()> {
        self.energy_gradient(x, g)?;
        Ok(())
    }
    fn energy_gradient(&mut self, x: &[f64], g: &mut [f64]) -> anyhow::Result<f64> {
        g.fill(0.);
        let mut e = 0.;
        for (a, b, r0) in [(0, 1, 1.8), (0, 2, 1.8), (1, 2, 2.9)] {
            let d: Vec<_> = (0..3).map(|k| x[3 * b + k] - x[3 * a + k]).collect();
            let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            e += 0.5 * (r - r0).powi(2);
            for k in 0..3 {
                let v = (r - r0) * d[k] / r;
                g[3 * b + k] += v;
                g[3 * a + k] -= v;
            }
        }
        Ok(e)
    }
}
impl ScanObjective for PairPotential {}
#[test]
fn scan_native_fixed_targets_and_matching_energies() {
    let (atoms, x, model) = water();
    let mut cli = settings();
    cli.scan_controls.fixed = scan_controls::parse_fixed("angle:2,1,3:104.5").unwrap();
    let mut out = vec![];
    run_scan(&mut PairPotential, &x, &model, &atoms, &cli, &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert_eq!(text.matches("converged=true").count(), 3);
    let lines: Vec<_> = text.lines().collect();
    for frame in lines.chunks_exact(5) {
        let xyz: Vec<f64> = frame[2..]
            .iter()
            .flat_map(|l| {
                l.split_whitespace()
                    .skip(1)
                    .map(|s| s.parse::<f64>().unwrap())
            })
            .collect();
        assert!(
            (geometry::measure(ScanCoordinateChoice::Angle, &[1, 0, 2], &xyz).unwrap() - 104.5)
                .abs()
                < 1e-3
        );
    }
}
#[test]
fn scan_native_honours_step_limit_stop_or_continue_and_preserves_points() {
    let (atoms, x, model) = water();
    for stop in [true, false] {
        let mut cli = settings();
        cli.scan_start = Some(1.2);
        cli.scan_end = Some(1.3);
        cli.scan_controls.max_cycles = 1;
        cli.scan_controls.stop_on_failure = stop;
        let mut out = vec![];
        // Unconverged points are reported, not fatal: only `stop_on_failure` ends the scan early.
        let report = run_scan(&mut PairPotential, &x, &model, &atoms, &cli, &mut out).unwrap();
        assert_eq!(report.stopped, stop);
        assert!(report.points.iter().all(|point| point.status == PointStatus::NotConverged));
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text.matches("scan_step=").count(), if stop { 1 } else { 3 });
        assert!(text.contains("converged=false"));
        assert!(text.contains("opt_steps=1"));
    }
}
#[test]
fn scan_native_fully_constrained_diatomic_evaluates_without_relaxation() {
    struct Bond;
    impl Objective for Bond {
        fn energy(&mut self, x: &[f64]) -> Result<f64> {
            Ok(x.iter().map(|v| v * v).sum())
        }
        fn gradient(&mut self, x: &[f64], g: &mut [f64]) -> Result<()> {
            for (g, x) in g.iter_mut().zip(x) {
                *g = 2. * x;
            }
            Ok(())
        }
    }
    impl ScanObjective for Bond {}
    let cli = settings();
    let mut out = vec![];
    let model = ConnectivityModel {
        rcov_disp: vec![0.78; 2],
        kcn: 7.5,
        facmin: 0.6,
    };
    run_scan(
        &mut Bond,
        &[0., 0., 0., 1.8, 0., 0.],
        &model,
        &["H".into(), "H".into()],
        &cli,
        &mut out,
    )
    .unwrap();
    let text = String::from_utf8(out).unwrap();
    assert_eq!(text.matches("converged=true opt_steps=0").count(), 3);
}
#[test]
fn scan_native_rigid_dihedral_and_fragment_reach_targets() {
    let model = ConnectivityModel {
        rcov_disp: vec![1.9; 4],
        kcn: 7.5,
        facmin: 0.6,
    };
    let atoms = vec!["C".into(); 4];
    let x = vec![0., 1., 0., 0., 0., 0., 1.5, 0., 0., 1.5, 1., 1.];
    let options = GeometryOptions {
        coordinate: ScanCoordinateChoice::Dihedral,
        start: 0.,
        move_fragment: false,
        bond_motion: Default::default(),
    };
    let p = scan_controls::Prepared {
        atoms: vec![0, 1, 2, 3],
        fixed: vec![],
    };
    for target in [-170., 0., 110., 180., 270.] {
        let moved = geometry::rigid(&atoms, &x, &options, &p, target, &model).unwrap();
        assert!(
            geometry::residual(
                options.coordinate,
                geometry::measure(options.coordinate, &p.atoms, &moved).unwrap(),
                target
            )
            .abs()
                < 1e-5
        );
    }
    let model = ConnectivityModel {
        rcov_disp: vec![1.9, 1.9, 0.78],
        kcn: 7.5,
        facmin: 0.6,
    };
    let atoms = vec!["C".into(), "C".into(), "H".into()];
    let x = vec![0., 0., 0., 1.5, 0., 0., 2.5, 0., 0.];
    let options = GeometryOptions {
        coordinate: ScanCoordinateChoice::Bond,
        start: 1.5,
        move_fragment: true,
        bond_motion: Default::default(),
    };
    let p = scan_controls::Prepared {
        atoms: vec![0, 1],
        fixed: vec![],
    };
    let moved = geometry::rigid(&atoms, &x, &options, &p, 2., &model).unwrap();
    assert!((moved[6] - 3.).abs() < 1e-8);
}

#[test]
fn scan_native_bond_motion_preserves_fixed_side_or_midpoint() {
    use super::scan_controls::BondMotion;
    let (atoms, bohr, model) = water();
    let x: Vec<_> = bohr.iter().map(|x| x * BOHR_TO_ANGSTROM).collect();
    let cli = settings();
    let prepared = scan_controls::prepare(&cli, atoms.len()).unwrap();
    for motion in [BondMotion::Second, BondMotion::First, BondMotion::Symmetric] {
        for fragment in [false, true] {
            let o = GeometryOptions {
                coordinate: ScanCoordinateChoice::Bond,
                start: 0.96,
                move_fragment: fragment,
                bond_motion: motion,
            };
            let moved = geometry::rigid(&atoms, &x, &o, &prepared, 1.16, &model).unwrap();
            let expected = match motion {
                BondMotion::Second => (0., 1.16),
                BondMotion::First => (-0.2, 0.96),
                BondMotion::Symmetric => (-0.1, 1.06),
            };
            assert!((moved[0] - expected.0).abs() < 1e-8);
            assert!((moved[3] - expected.1).abs() < 1e-8);
            let expected_third = if fragment { x[6] + expected.0 } else { x[6] };
            assert!((moved[6] - expected_third).abs() < 1e-8);
        }
    }
}

// Rigid scans through the ordinary single-point path (methods with no analytic
// geometry surface, and the counterpoise job), and scans past a failed point.
const H2: &str = "2

H 0.0 0.0 0.0
H 0.0 0.0 0.74
";

/// The CLI a Behemoth input `text` gives, read from a temporary file.
fn parse_input(name: &str, text: &str) -> Result<Cli> {
    let path = std::env::temp_dir().join(format!("behemoth_scan_driver_{}_{name}.inp", std::process::id()));
    std::fs::write(&path, text).unwrap();
    let cli = Cli::from_input_file(path.to_str().unwrap());
    std::fs::remove_file(path).unwrap();
    cli
}

fn from_input(name: &str, text: &str) -> Cli {
    parse_input(name, text).expect("input")
}

/// A three-point H-H bond scan input for `method`, in `mode`.
fn h2_scan_input(method: &str, mode: &str) -> String {
    format!(
        "method = {method}
basis = cc-pvdz
todo = scan
@scan
  coordinate = bond
  atoms = 1,2
  start = 0.6
  end = 1.0
  points = 3
  mode = {mode}
end
charge = 0
multi = 1
xyz = [
  H 0.0 0.0 0.0
  H 0.0 0.0 0.74
]
"
    )
}

/// A four-point rigid H-H bond scan, 0.6 to 1.0 A, with `extra` flags.
fn rigid_h2_scan(extra: &[&str]) -> Cli {
    let mut arguments = vec![
        "--xyz", "h2.xyz", "--method", "hf", "--basis", "sto-3g", "--scan", "--scan-coordinate", "bond", "--scan-atoms",
        "1,2", "--scan-start", "0.6", "--scan-end", "1.0", "--scan-points", "4", "--scan-mode", "rigid",
    ];
    arguments.extend_from_slice(extra);
    Cli::parse(arguments.into_iter().map(str::to_owned).collect()).expect("scan arguments")
}

/// A harmonic H-H bond that fails (as an unconverged SCF would) on the
/// listed calls, counted from 1.
struct FailingBond {
    calls: usize,
    failing_calls: Vec<usize>,
}

impl Objective for FailingBond {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        self.calls += 1;
        if self.failing_calls.contains(&self.calls) {
            bail!("SCF did not converge");
        }
        Ok((x[5] - x[2] - 1.4).powi(2))
    }
}

impl ScanObjective for FailingBond {}

fn scan_h2(cli: &Cli, objective: &mut FailingBond) -> ScanReport {
    let molecule = Molecule::try_new(H2).unwrap();
    let start: Vec<f64> = molecule.xyz.iter().flatten().copied().collect();
    let model = covalent_connectivity(&molecule);
    run_scan(objective, &start, &model, &crate::advanced::atom_labels(&molecule), cli, &mut Vec::new()).expect("the scan reports its points")
}

fn energy(point: &ScanPoint, label: &str) -> f64 {
    point.energies.iter().find(|(known, _)| known == label).unwrap_or_else(|| panic!("no {label} at step {}: {:?}", point.step, point.energies)).1
}

#[test]
fn point_geometry_keeps_the_labels_and_moves_the_atoms() {
    let labels = vec!["Gh(O)".to_string(), "H".to_string()];
    let bohr = [0.0, 0.0, 0.0, 0.1, -0.2, 1.8897259886];
    let (natoms, parsed, coordinates) = behemoth::utils::xyzparser::try_parse_xyz(&point_xyz(&labels, &bohr)).unwrap();
    assert_eq!(natoms, 2);
    assert_eq!(parsed, labels);
    for (atom, expected) in coordinates.iter().zip(bohr.chunks_exact(3)) {
        for axis in 0..3 {
            assert!((atom[axis] - expected[axis]).abs() < 1.0e-10, "{atom:?} vs {expected:?}");
        }
    }
}

#[test]
fn a_failed_point_is_reported_and_the_scan_goes_on() {
    let mut bond = FailingBond { calls: 0, failing_calls: vec![2] };
    let report = scan_h2(&rigid_h2_scan(&[]), &mut bond);
    assert_eq!(bond.calls, 4, "every point is attempted");
    assert!(!report.stopped);
    let failed: Vec<usize> = report.points.iter().filter(|point| matches!(point.status, PointStatus::Failed(_))).map(|point| point.step).collect();
    assert_eq!(failed, vec![2]);
    for point in report.points.iter().filter(|point| point.step != 2) {
        assert_eq!(point.status, PointStatus::Converged, "step {}", point.step);
        assert_eq!(point.energies.len(), 1, "step {}", point.step);
    }
}

#[test]
fn stop_on_failure_still_stops_at_the_first_failed_point() {
    let mut bond = FailingBond { calls: 0, failing_calls: vec![2] };
    let report = scan_h2(&rigid_h2_scan(&["--scan-stop-on-failure", "true"]), &mut bond);
    assert_eq!(bond.calls, 2);
    assert!(report.stopped);
    assert_eq!(report.points.len(), 2);
}

#[test]
fn a_counterpoise_scan_runs_the_counterpoise_job_at_every_geometry() {
    let cli = from_input(
        "counterpoise",
        "method = HF
basis = cc-pvdz
todo = scan, counterpoise
@scan
  coordinate = bond
  atoms = 1,2
  start = 3.0
  end = 4.0
  points = 2
  mode = rigid
end
@counterpoise
  fragments = [1] [2]
end
charge = 0
multi = 1
xyz = [
  He 0.0 0.0 0.0
  He 0.0 0.0 3.0
]
",
    );
    let xyz = crate::advanced::cli_xyz_text(&cli).unwrap();
    let report = single_point_scan(&cli, &xyz, &crate::advanced::run, &mut Vec::new()).unwrap();
    assert_eq!(report.points.len(), 2);
    for point in &report.points {
        assert_eq!(point.status, PointStatus::Converged, "step {}", point.step);
        let (label, corrected) = point
            .energies
            .iter()
            .find(|(label, _)| label.ends_with(" dE(CP)"))
            .unwrap_or_else(|| panic!("no counterpoise-corrected interaction energy at step {}: {:?}", point.step, point.energies));
        let method = label.trim_end_matches(" dE(CP)");
        // The ghost functions lower each fragment: the CP-corrected dE lies above the uncorrected one.
        assert!(*corrected > energy(point, &format!("{method} dE")), "step {}: {:?}", point.step, point.energies);
    }
}

#[test]
fn a_rigid_scan_needs_no_gradient_but_a_relaxed_one_does() {
    for method in ["HF CCSD(T)"] {
        let rigid = from_input("rigid", &h2_scan_input(method, "rigid"));
        assert!(!rigid.needs_analytic_gradient(), "{method}");
        assert!(!analytic_surface(&rigid), "{method}");
        let relaxed = parse_input("relaxed", &h2_scan_input(method, "relaxed"));
        assert!(relaxed.is_err(), "{method}: a relaxed scan needs the analytic gradient");
    }
    let hf = from_input("hf", &h2_scan_input("HF", "rigid"));
    assert!(analytic_surface(&hf), "HF keeps the silent analytic objective");
}

/// An H-H bond scan input whose `@scan` block is `block`.
fn h2_scan_block(name: &str, block: &str) -> Result<Cli> {
    parse_input(
        name,
        &format!(
            "method = HF
basis = sto-3g
todo = scan
@scan
  coordinate = bond
  atoms = 1,2
{block}  mode = rigid
end
charge = 0
multi = 1
xyz = [
  H 0.0 0.0 0.0
  H 0.0 0.0 0.74
]
"
        ),
    )
}

#[test]
fn listed_points_are_the_scan_targets_in_order() {
    let cli = h2_scan_block("listed", "  points = 0.60, 0.70 0.75 1.00\n").unwrap();
    assert_eq!(cli.scan_values.as_deref(), Some(&[0.60, 0.70, 0.75, 1.00][..]));
    assert_eq!((cli.scan_points, cli.scan_start, cli.scan_end), (4, Some(0.60), Some(1.00)));
    let mut bond = FailingBond { calls: 0, failing_calls: Vec::new() };
    let report = scan_h2(&cli, &mut bond);
    let targets: Vec<f64> = report.points.iter().map(|point| point.target).collect();
    assert_eq!(targets, vec![0.60, 0.70, 0.75, 1.00]);
    for point in &report.points {
        assert!((point.actual.unwrap() - point.target).abs() < 1.0e-8, "step {}", point.step);
    }
}

#[test]
fn listed_points_refuse_start_end_and_a_single_value() {
    let both = h2_scan_block(
        "both",
        "  start = 0.6
  points = 0.6 0.8 1.0
",
    );
    assert!(format!("{:#}", both.err().expect("start with a list")).contains("points"));
    assert!(h2_scan_block("single", "  points = 0.6\n").is_err());
    assert!(h2_scan_block("negative", "  points = 0.6 -0.8\n").is_err());
}
