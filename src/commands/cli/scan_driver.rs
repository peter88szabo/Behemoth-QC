//! Native one-dimensional scans, with explicit fixed coordinates and per-point files.
//!
//! Relaxed points use an analytical energy/gradient objective, including
//! either validated FR surface. Rigid HF, MP2/RI-MP2, RKS and UKS scans
//! normally use that objective too. Rigid kernel, CCSD(T) and counterpoise
//! scans run the ordinary single-point calculation at every geometry. The
//! energy ledger collects all reported totals, including multiple kernels
//! on one reference, without computing derivatives for the FR variants.
//!
//! A point that fails (an error in its calculation, a non-finite energy) or
//! does not converge is reported, and the scan goes on to the next point.
//! `@scan stop_on_failure = true` stops at the first such point instead. The
//! trajectory (`rigid_scan.xyz` / `relaxed_scan.xyz`) holds the evaluated
//! points. `rigid_scan_energies.csv` / `relaxed_scan_energies.csv` hold every
//! point with its status and all its energies (Eh).
use super::optimization::AoOptimizerObjective;
use super::scan_controls::{self, GeometryOptions};
use super::scan_geometry as geometry;
use super::{
    build_ao_optimizer_objective, energy_ledger, Cli, OptimizationCoordinateChoice,
    ScanCoordinateChoice, ScanModeChoice,
};
use anyhow::{bail, ensure, Context, Result};
use std::io::Write;
use behemoth::molecule::Molecule;
use behemoth::optimizer::analytic_gradient::covalent_connectivity;
use behemoth::optimizer::internal_coords::ConnectivityModel;
use behemoth::optimizer::{
    optimize_constrained_with_internals, ConstrainedCoordinateMode, ConstrainedOptimizationOptions,
    Objective,
};
const BOHR_TO_ANGSTROM: f64 = 1.0 / 1.8897259886;

pub(crate) fn run_ao_scan(mol: &Molecule, cli: &Cli) -> Result<()> {
    if cli.scan_mode == ScanModeChoice::Rigid && !analytic_surface(cli) {
        return run_single_point_scan(cli, &crate::advanced::cli_xyz_text(cli)?, &crate::advanced::run);
    }
    crate::advanced::print_two_electron_model(cli);
    // One grid topology for the whole scan (see `TrajectoryGridFreeze`), so
    // the relaxed or rigid energy profile is continuous in the scan coordinate.
    let _grid_freeze = behemoth::correlation::dft::TrajectoryGridFreeze::engage();
    let (label, mut objective) = build_ao_optimizer_objective(mol.clone(), cli).context(
        "a relaxed scan needs the analytic gradient of the method; a rigid scan \
         (`@scan mode = rigid`) runs the single-point calculation at every point instead",
    )?;
    let model = objective.connectivity_model();
    let x0 = objective.x0();
    println!("{label} coordinate scan");
    scan_to_files(cli, |trajectory| {
        run_scan(&mut objective, &x0, &model, &crate::advanced::atom_labels(mol), cli, trajectory)
    })
}

/// A rigid scan that runs the ordinary single-point calculation `calculate`
/// (`crate::advanced::run`) at every point: a method without an analytic geometry
/// surface, or the counterpoise job. `xyz` is the starting geometry (A).
pub(crate) fn run_single_point_scan(
    cli: &Cli,
    xyz: &str,
    calculate: &dyn Fn(Cli) -> Result<()>,
) -> Result<()> {
    // One grid topology for the whole scan, as for the analytic objective.
    let _grid_freeze = behemoth::correlation::dft::TrajectoryGridFreeze::engage();
    scan_to_files(cli, |trajectory| single_point_scan(cli, xyz, calculate, trajectory))
}

/// Relaxed scans always use the validated single-surface objective.
fn analytic_surface(cli: &Cli) -> bool {
    let resolved = cli.resolved_capabilities();
    resolved.backend_error.is_none()
        && resolved.capabilities.analytic_gradient
        && super::gw_geometry::validate_surface(cli).is_ok()
}

/// The single-point scan itself, writing the trajectory to `trajectory`.
fn single_point_scan<W: Write>(
    cli: &Cli,
    xyz: &str,
    calculate: &dyn Fn(Cli) -> Result<()>,
    trajectory: &mut W,
) -> Result<ScanReport> {
    ensure!(
        cli.scan_mode == ScanModeChoice::Rigid,
        "this scan runs the single-point calculation at every point, so it is rigid: relaxing a point needs the \
         analytic gradient of the method (`@scan mode = rigid`)"
    );
    let molecule = Molecule::try_new(xyz)?;
    let (_, labels, _) = behemoth::utils::xyzparser::try_parse_xyz(xyz)?;
    let start: Vec<f64> = molecule.xyz.iter().flatten().copied().collect();
    let mut point = cli.clone();
    point.scan = false;
    let mut objective = SinglePointObjective { cli: point, labels, calculate, energies: Vec::new() };
    println!("rigid coordinate scan: the single-point calculation at every point");
    let atoms = crate::advanced::atom_labels(&molecule);
    run_scan(&mut objective, &start, &covalent_connectivity(&molecule), &atoms, cli, trajectory)
}

/// A scan objective: an [`Objective`] that may also list every total energy
/// (Eh) of its last evaluation, by label. The analytic objective lists none:
/// its point carries its one energy.
trait ScanObjective: Objective {
    fn point_energies(&self) -> Vec<(String, f64)> {
        Vec::new()
    }
}

impl ScanObjective for AoOptimizerObjective {}

/// One rigid scan point = the ordinary single-point calculation at that
/// geometry. Its energy is the first total energy the calculation reports
/// (its reference); [`ScanObjective::point_energies`] lists all of them.
struct SinglePointObjective<'a> {
    /// The scan's CLI with the scan itself removed.
    cli: Cli,
    /// The atom labels as the input geometry spells them (ghosts included).
    labels: Vec<String>,
    calculate: &'a dyn Fn(Cli) -> Result<()>,
    /// Every total energy (Eh) the last calculation reported, by label.
    energies: Vec<(String, f64)>,
}

impl Objective for SinglePointObjective<'_> {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        self.energies.clear();
        let mut point = self.cli.clone();
        point.xyz_inline = Some(point_xyz(&self.labels, x));
        energy_ledger::take();
        (self.calculate)(point)?;
        self.energies = energy_ledger::take();
        self.energies
            .first()
            .map(|(_, energy)| *energy)
            .context("the single-point calculation reported no total energy")
    }
}

impl ScanObjective for SinglePointObjective<'_> {
    fn point_energies(&self) -> Vec<(String, f64)> {
        self.energies.clone()
    }
}

/// The XYZ text (A) of the geometry `bohr`, with the input's atom labels.
fn point_xyz(labels: &[String], bohr: &[f64]) -> String {
    use std::fmt::Write as _;
    let mut text = String::new();
    writeln!(text, "{}", labels.len()).unwrap();
    writeln!(text, "scan point").unwrap();
    for (label, atom) in labels.iter().zip(bohr.chunks_exact(3)) {
        writeln!(
            text,
            "{label} {:.12} {:.12} {:.12}",
            atom[0] * BOHR_TO_ANGSTROM,
            atom[1] * BOHR_TO_ANGSTROM,
            atom[2] * BOHR_TO_ANGSTROM
        )
        .unwrap();
    }
    text
}

/// What became of one scan point.
#[derive(Debug, Clone, PartialEq)]
enum PointStatus {
    Converged,
    /// Evaluated, but the constrained optimization or a constraint did not converge.
    NotConverged,
    /// No energy: the calculation failed, with its error.
    Failed(String),
}

impl PointStatus {
    fn name(&self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::NotConverged => "not converged",
            Self::Failed(_) => "failed",
        }
    }
}

/// One scan point: its 1-based step, the target and the reached value of the
/// scan coordinate (A or degrees), and its total energies (Eh) by label.
struct ScanPoint {
    step: usize,
    target: f64,
    actual: Option<f64>,
    energies: Vec<(String, f64)>,
    status: PointStatus,
}

/// Every point the scan attempted. `stopped`: `stop_on_failure` ended the
/// scan at its last point.
struct ScanReport {
    points: Vec<ScanPoint>,
    stopped: bool,
}

impl ScanReport {
    /// Every energy label, in first-reported order.
    fn labels(&self) -> Vec<&str> {
        let mut labels: Vec<&str> = Vec::new();
        for (label, _) in self.points.iter().flat_map(|point| &point.energies) {
            if !labels.contains(&label.as_str()) {
                labels.push(label);
            }
        }
        labels
    }

    fn print(&self) {
        let labels = self.labels();
        let width = |label: &str| label.len().max(18);
        println!();
        println!("Scan summary (coordinate in A or degrees, energies in Eh)");
        print!("  {:>4} {:>12} {:>12} {:<14}", "step", "target", "actual", "status");
        for label in &labels {
            print!(" {label:>w$}", w = width(label));
        }
        println!();
        for point in &self.points {
            let actual = point.actual.map_or("-".to_string(), |value| format!("{value:.6}"));
            print!("  {:>4} {:>12.6} {actual:>12} {:<14}", point.step, point.target, point.status.name());
            for label in &labels {
                let energy = point.energies.iter().find(|(known, _)| known == label);
                let text = energy.map_or("-".to_string(), |(_, value)| format!("{value:.10}"));
                print!(" {text:>w$}", w = width(label));
            }
            println!();
        }
        let unconverged: Vec<&ScanPoint> =
            self.points.iter().filter(|point| point.status != PointStatus::Converged).collect();
        if unconverged.is_empty() {
            println!("  all {} scan points converged", self.points.len());
        } else {
            println!("  {} of {} scan points not converged:", unconverged.len(), self.points.len());
            for point in unconverged {
                match &point.status {
                    PointStatus::Failed(error) => println!("    step {}: failed: {error}", point.step),
                    _ => println!("    step {}: not converged", point.step),
                }
            }
        }
    }

    /// `step,target,actual,status,<label>...`: one row per attempted point.
    fn csv(&self) -> String {
        let labels = self.labels();
        let mut text = format!("step,target,actual,status,{}\n", labels.join(","));
        for point in &self.points {
            let actual = point.actual.map_or(String::new(), |value| format!("{value:.10}"));
            text.push_str(&format!("{},{:.10},{actual},{}", point.step, point.target, point.status.name()));
            for label in &labels {
                let energy = point.energies.iter().find(|(known, _)| known == label);
                text.push(',');
                text.push_str(&energy.map_or(String::new(), |(_, value)| format!("{value:.12}")));
            }
            text.push('\n');
        }
        text
    }
}

/// Runs `scan` with the trajectory file, then prints the summary and writes
/// the energies file. Unconverged points are reported, not an error; a scan
/// that `stop_on_failure` ended early is.
fn scan_to_files(
    cli: &Cli,
    scan: impl FnOnce(&mut std::fs::File) -> Result<ScanReport>,
) -> Result<()> {
    let (trajectory_file, energies_file) = if cli.scan_mode == ScanModeChoice::Rigid {
        ("rigid_scan.xyz", "rigid_scan_energies.csv")
    } else {
        ("relaxed_scan.xyz", "relaxed_scan_energies.csv")
    };
    let mut trajectory = std::fs::File::create(trajectory_file)?;
    let report = scan(&mut trajectory)?;
    report.print();
    std::fs::write(energies_file, report.csv())?;
    // Coordinates use the same angstrom or degree convention as the CSV.
    // Preserve failed points and their indices even when no energy exists.
    crate::advanced::records::workflow("scan", || {
        let rows = report.points.iter().map(|point| {
            let energies = point.energies.iter().cloned().collect::<std::collections::BTreeMap<_, _>>();
            serde_json::json!({
                "step": point.step, "target": point.target, "actual": point.actual,
                "status": point.status.name(), "energies_hartree": energies,
            })
        }).collect();
        serde_json::Value::Array(rows)
    });
    println!("  trajectory : {trajectory_file}");
    println!("  energies   : {energies_file}");
    if report.stopped {
        bail!("the scan stopped at its first unconverged point (`@scan stop_on_failure = true`); the completed points were saved");
    }
    Ok(())
}

fn run_scan<O: ScanObjective, W: Write>(
    objective: &mut O,
    start: &[f64],
    model: &ConnectivityModel,
    atoms: &[String],
    cli: &Cli,
    trajectory: &mut W,
) -> Result<ScanReport> {
    let coordinate = cli.scan_coordinate.unwrap();
    scan_controls::validate(cli, coordinate)?;
    let prepared = scan_controls::prepare(cli, atoms.len())?;
    let options = GeometryOptions {
        coordinate,
        start: cli.scan_start.unwrap(),
        move_fragment: cli.scan_controls.move_fragment,
        bond_motion: cli.scan_controls.bond_motion,
    };
    let initial: Vec<_> = start.iter().map(|x| x * BOHR_TO_ANGSTROM).collect();
    let internals = if cli.scan_mode == ScanModeChoice::Relaxed {
        Some(
            geometry::internals(atoms, &initial, &options, &prepared, model)
                .map_err(anyhow::Error::msg)?,
        )
    } else {
        None
    };
    let coordinate_mode = match cli.opt_coord {
        OptimizationCoordinateChoice::Internal => ConstrainedCoordinateMode::PrimitiveInternal,
        OptimizationCoordinateChoice::PulayRedundantInternal => {
            ConstrainedCoordinateMode::PulayRedundant
        }
        _ if cli.scan_mode == ScanModeChoice::Rigid => ConstrainedCoordinateMode::PulayRedundant,
        _ => bail!("relaxed scans require internal or pulay-redundant-internal coordinates"),
    };
    let mut previous = start.to_vec();
    let mut report = ScanReport { points: Vec::new(), stopped: false };
    for i in 0..cli.scan_points {
        // The listed values (`@scan points = 2.2 2.25 ...`), or evenly spaced from start to end.
        let target = match &cli.scan_values {
            Some(values) => values[i],
            None => {
                options.start
                    + (cli.scan_end.unwrap() - options.start) * i as f64 / (cli.scan_points - 1) as f64
            }
        };
        println!("scan step {}/{} target={target:.8}", i + 1, cli.scan_points);
        let evaluated = if cli.scan_mode == ScanModeChoice::Rigid {
            geometry::rigid(atoms, &initial, &options, &prepared, target, model)
                .map_err(anyhow::Error::msg)
                .and_then(|coords| {
                    let x: Vec<_> = coords.iter().map(|v| v / BOHR_TO_ANGSTROM).collect();
                    let energy = objective.energy(&x)?;
                    Ok((x, energy, true, 0))
                })
        } else {
            let mut constraints = vec![coordinate.target(&prepared.atoms, target)];
            constraints.extend(prepared.fixed.iter().copied());
            optimize_constrained_with_internals(
                &mut *objective,
                previous.clone(),
                internals.as_ref().unwrap().clone(),
                constraints,
                cli.optimization_tolerances.constrained(ConstrainedOptimizationOptions {
                    max_cycles: cli.scan_controls.max_cycles,
                    coordinate_mode,
                    verbosity: cli.verbosity,
                    ..Default::default()
                }),
            )
            .map(|result| (result.x, result.energy, result.converged, result.cycles))
        };
        let evaluated = evaluated.and_then(|(x, energy, converged, steps)| {
            ensure!(
                energy.is_finite() && x.iter().all(|v| v.is_finite()),
                "non-finite energy or geometry"
            );
            Ok((x, energy, converged, steps))
        });
        let (x, energy, converged, steps) = match evaluated {
            Ok(point) => point,
            Err(error) => {
                // The scan goes on: the point is reported in the summary.
                let error = format!("{error:#}");
                println!("scan {} target={target:.8} FAILED: {error}", i + 1);
                report.points.push(ScanPoint {
                    step: i + 1,
                    target,
                    actual: None,
                    energies: Vec::new(),
                    status: PointStatus::Failed(error),
                });
                if cli.scan_controls.stop_on_failure {
                    report.stopped = true;
                    break;
                }
                continue;
            }
        };
        let angstrom: Vec<_> = x.iter().map(|v| v * BOHR_TO_ANGSTROM).collect();
        let actual = geometry::measure(coordinate, &prepared.atoms, &angstrom)
            .map_err(anyhow::Error::msg)?;
        let mut valid = geometry::residual(coordinate, actual, target).abs() < 1e-3;
        for fixed in &prepared.fixed {
            let (c, a) = scan_controls::constraint_atoms(fixed.coordinate);
            let target = if c == ScanCoordinateChoice::Bond {
                fixed.target * BOHR_TO_ANGSTROM
            } else {
                fixed.target.to_degrees()
            };
            let actual = geometry::measure(c, &a, &angstrom).map_err(anyhow::Error::msg)?;
            valid &= geometry::residual(c, actual, target).abs() < 1e-3;
        }
        let converged = converged && valid;
        crate::advanced::write_xyz_frame(trajectory,atoms,&x,BOHR_TO_ANGSTROM,&format!("scan_step={} target={target:.10} actual={actual:.10} E={energy:.12} converged={converged} opt_steps={steps}",i+1))?;
        trajectory.flush()?;
        println!("scan {} target={target:.8} actual={actual:.8} E={energy:.12} converged={converged} opt_steps={steps}",i+1);
        let listed = objective.point_energies();
        report.points.push(ScanPoint {
            step: i + 1,
            target,
            actual: Some(actual),
            energies: if listed.is_empty() { vec![("E".to_string(), energy)] } else { listed },
            status: if converged { PointStatus::Converged } else { PointStatus::NotConverged },
        });
        previous = x;
        if !converged && cli.scan_controls.stop_on_failure {
            report.stopped = true;
            break;
        }
    }
    Ok(report)
}

#[cfg(test)]
#[path = "scan_driver_tests.rs"]
mod tests;
