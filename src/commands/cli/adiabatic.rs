//! Electronic adiabatic transitions between two stationary geometries.
//!
//! The vertical gap belongs to the analytical gradient evaluation at its
//! own geometry. Following a single state continuously is essential. After
//! a crossing, looking up the original energy index again can give the
//! energy of another state. The electronic workflow is the default.

use std::{
    fs,
    path::Path,
    sync::{Arc, Mutex},
};

use super::{
    minimum_coordinates,
    optimization::{AoEvaluator, StateEvaluator, StatePoint},
    photochemistry_driver::output,
    Cli,
};
use crate::advanced::HARTREE_TO_EV;
use anyhow::{ensure, Context, Result};
use behemoth::{
    correlation::dft::TrajectoryGridFreeze,
    molecule::Molecule,
    optimizer::{AnalyticGradientObjective, GeomOptOptions, GeomOptResult},
};

#[path = "adiabatic_options.rs"]
mod options;
#[path = "adiabatic_surfaces.rs"]
mod surfaces;
pub(super) use options::configure;
pub(crate) use options::Options;

const FILES: [&str; 3] = [
    "adiabatic_ground.xyz",
    "adiabatic_excited.xyz",
    "adiabatic.json",
];
// Match the XYZ reader's conversion so a saved endpoint can be used as
// ground = input without changing its internal coordinates on read-back.
const BOHR_TO_ANGSTROM: f64 = 1.0 / 1.889_725_988_6;
const HARTREE_TO_CM: f64 = 219_474.631_363_20;

/// One observed point in the search. Only Cartesian coordinates (bohr),
/// energies (Eh) and a one-based index are retained, never response arrays.
#[derive(Clone, Debug)]
struct Sample {
    x: Vec<f64>,
    root: usize,
    total: f64,
    gap: f64,
}

impl Sample {
    /// An isolated neutral excitation must have a finite positive energy.
    /// Missing metadata indicates a wrong dispatch, never a zero gap.
    fn new(mol: &Molecule, point: &StatePoint) -> Result<Self> {
        let (index, gap) = point
            .transition
            .context("Adiabatic needs a neutral excitation")?;
        ensure!(
            gap.is_finite() && gap > 0.0 && point.energy.is_finite(),
            "invalid vertical energy at root {} ({gap} Eh)",
            index + 1
        );
        Ok(Self {
            x: mol.xyz.iter().flatten().copied().collect(),
            root: index + 1,
            total: point.energy,
            gap,
        })
    }

    /// The common electronic reference, including any geometry corrections.
    fn ground(&self) -> f64 {
        self.total - self.gap
    }

    /// Preserve unrounded energies and the actual tracked index in the
    /// machine-readable result. Coordinates are also available in Angstrom.
    fn record(&self) -> serde_json::Value {
        serde_json::json!({
            "root": self.root, "ground_eh": self.ground(), "excited_eh": self.total,
            "gap_eh": self.gap, "gap_ev": self.gap * HARTREE_TO_EV, "coordinates_bohr": self.x,
        })
    }
}

/// Convert the two matched vertical samples to positive absorption and
/// photon emission energies. E_ad = E_I(R_I) - E_0(R_0) contains neither
/// zero-point term. Report signed relaxation energies, since optimizing
/// into a higher structure or specifying an unrelaxed R0 is informative.
fn differences(start: &Sample, end: &Sample) -> [(&'static str, &'static str, f64); 5] {
    [
        (
            "vertical_absorption",
            "Vertical absorption at R0",
            start.gap,
        ),
        (
            "adiabatic",
            "Electronic adiabatic gap",
            end.total - start.ground(),
        ),
        ("vertical_emission", "Vertical emission at RI", end.gap),
        (
            "excited_relaxation",
            "Excited relaxation",
            start.total - end.total,
        ),
        (
            "ground_deformation",
            "Ground deformation",
            end.ground() - start.ground(),
        ),
    ]
}

/// The last trial may be rejected. Match the optimizer's accepted Cartesian
/// point and total energy exactly since the optimizer owns the same f64
/// values. A nearby energy alone cannot establish geometry or state identity.
fn accepted<'a>(trials: &'a [Sample], x: &[f64], energy: f64) -> Result<&'a Sample> {
    trials
        .iter()
        .rev()
        .find(|p| p.x == x && p.total == energy)
        .context("no transition recorded at the accepted excited geometry")
}

/// Run the same analytic-gradient minimum engine and tolerances as Opt.
/// Convergence is required independently on each optimized surface. A
/// stationary point has not been classified by a harmonic calculation.
fn minimize(
    mol: &mut Molecule,
    evaluate: AoEvaluator,
    cli: &Cli,
    control: &Options,
    name: &str,
) -> Result<GeomOptResult> {
    let mut objective = AnalyticGradientObjective::new(mol.clone(), evaluate);
    let options = cli.optimization_tolerances.internal(GeomOptOptions {
        max_cycles: control.cycles(),
        verbosity: cli.verbosity.max(1),
        ..Default::default()
    });
    let r = minimum_coordinates::minimize(&mut objective, cli.opt_coord, options)
        .with_context(|| format!("Adiabatic {name} optimization failed"))?;
    ensure!(
        r.converged,
        "Adiabatic {name} optimization did not converge after {} cycles",
        r.cycles
    );
    crate::advanced::apply_coords_to_cli_molecule(mol, &r.x);
    println!(
        "  {name} converged in {} cycles  E = {:.12} Eh  RMS(g) = {:.4e} Eh/bohr",
        r.cycles, r.energy, r.grad_rms
    );
    Ok(r)
}

/// Obtain the vertical absorption before the first geometry step, then
/// reuse its force for the optimizer's initial call. The same evaluator
/// keeps the initial state anchor and orbital window through all trials.
fn relax(
    mol: &mut Molecule,
    mut evaluate: StateEvaluator,
    cli: &Cli,
    control: &Options,
    ground: Option<f64>,
    guess: Option<&[f64]>,
) -> Result<(Sample, Sample, usize)> {
    let first = evaluate(mol).context("initial vertical excitation at R0")?;
    let start = Sample::new(mol, &first)?;
    if let Some(e0) = ground {
        // A microhartree allows independent SCF rebuilds at the same R0.
        // A larger inconsistency indicates a different electronic surface.
        ensure!((e0 - start.ground()).abs() <= 1.0e-6,
            "inconsistent ground energy at R0 (optimized {e0:.12}, from the excited surface {:.12} Eh)", start.ground());
    }
    println!(
        "  Root {}  vertical absorption = {:.8} eV",
        start.root,
        start.gap * HARTREE_TO_EV
    );
    println!("\n  [3/3] Excited-state optimization and relaxed transition");
    let samples = Arc::new(Mutex::new(vec![start.clone()]));
    let log = samples.clone();
    let mut cached = Some((mol.xyz.clone(), first));
    if let Some(guess) = guess {
        let aligned = behemoth::normalmode::vibronic::align_geometry(guess, &start.x, &mol.mass)?;
        crate::advanced::apply_coords_to_cli_molecule(mol, &aligned);
        println!(
            "  Using aligned excited geometry from {}",
            control.guess.as_deref().unwrap_or("input")
        );
        cached = None;
    }
    let objective: AoEvaluator = Box::new(move |m| {
        let p = if let Some((x, initial)) = cached.take() {
            ensure!(x == m.xyz, "excited optimization did not start at R0");
            initial
        } else {
            let trial = evaluate(m)?;
            let sample = Sample::new(m, &trial)?;
            log.lock()
                .map_err(|_| anyhow::anyhow!("Adiabatic trial log unavailable"))?
                .push(sample);
            trial
        };
        Ok((p.energy, p.gradient))
    });
    let r = minimize(mol, objective, cli, control, "excited state")?;
    let trials = samples
        .lock()
        .map_err(|_| anyhow::anyhow!("Adiabatic trial log unavailable"))?;
    let end = accepted(&trials, &r.x, r.energy)?.clone();
    Ok((start, end, r.cycles))
}
fn geometry(mol: &Molecule, path: &str) -> Result<Vec<f64>> {
    let txt = fs::read_to_string(path).with_context(|| format!("reading excited_guess {path}"))?;
    let (_, labels, x) = behemoth::utils::xyzparser::try_parse_xyz(&txt)?;
    let expected = crate::advanced::atom_labels(mol);
    ensure!(
        labels.len() == expected.len()
            && labels
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.eq_ignore_ascii_case(b)),
        "excited_guess must use the same atoms in the same order as the initial geometry"
    );
    Ok(x.into_iter().flatten().collect())
}

/// Perform both optimizations as one transaction and keep the tracked root at each endpoint.
pub(crate) fn run(mol: &mut Molecule, cli: &Cli) -> Result<()> {
    let c = cli
        .adiabatic
        .as_ref()
        .context("missing Adiabatic controls")?;
    let guess = c.guess.as_deref().map(|p| geometry(mol, p)).transpose()?;
    output::publish(Path::new("."), "adiabatic", &FILES, |stage| {
        calculate(mol, cli, stage, guess.as_deref())
    })?;
    println!("  Wrote {} and adiabatic_status.json", FILES.join(", "));
    Ok(())
}
fn surface_label(cli: &Cli, label: String) -> String {
    if cli.gw.bse {
        let bse = if cli.gw.bse_tamm_dancoff {
            "BSE-TDA@"
        } else {
            "BSE@"
        };
        label.replacen("BSE@", bse, 1)
    } else if cli.exact_response.enabled {
        let form = if cli.exact_response.tda {
            "TDDFT-TDA"
        } else {
            "TDDFT"
        };
        format!("{form} {label}")
    } else {
        let spin = cli
            .cc2
            .spin
            .or(cli.adc2.spin)
            .map(|s| format!("{s:?}"))
            .or_else(|| cli.eom.spin.map(|s| format!("{s:?}")))
            .unwrap_or_else(|| "Singlet".to_owned());
        format!("{label} {spin}")
    }
}
fn calculate(mol: &mut Molecule, cli: &Cli, stage: &Path, guess: Option<&[f64]>) -> Result<()> {
    let control = cli
        .adiabatic
        .as_ref()
        .context("missing Adiabatic controls")?;
    let _grid = TrajectoryGridFreeze::engage();
    let (label, evaluate) = surfaces::excited(cli)?;
    let label = surface_label(cli, label);
    let follow = if control.follow == Some(true) {
        "overlap"
    } else {
        "index"
    };
    let first = "[1/3]";
    println!("\nElectronic adiabatic transition   {label}");
    println!(
        "  Requested root {} of {}   following by {follow}",
        control.root.unwrap_or(1),
        control.roots.unwrap_or(1)
    );
    let ground = if control.relax_ground() {
        println!("\n  {first} Ground-state optimization");
        Some(minimize(
            mol,
            surfaces::ground(cli)?,
            cli,
            control,
            "ground state",
        )?)
    } else {
        println!("\n  {first} Supplied geometry used as R0. Ground stationarity is assumed.");
        None
    };
    println!("\n  [2/3] Vertical excitation at R0");
    let (start, end, cycles) = relax(
        mol,
        evaluate,
        cli,
        control,
        ground.as_ref().map(|g| g.energy),
        guess,
    )?;
    let labels = crate::advanced::atom_labels(mol);
    crate::advanced::write_xyz_file(
        stage.join(FILES[0]).to_str().context("ground path")?,
        &labels,
        &start.x,
        BOHR_TO_ANGSTROM,
        &format!("Adiabatic R0   E0 = {:.12} Eh", start.ground()),
    )?;
    crate::advanced::write_xyz_file(
        stage.join(FILES[1]).to_str().context("excited path")?,
        &labels,
        &end.x,
        BOHR_TO_ANGSTROM,
        &format!(
            "Adiabatic RI   root {}   EI = {:.12} Eh",
            end.root, end.total
        ),
    )?;
    let mut data = serde_json::json!({
        "method": label, "basis": cli.basis, "charge": cli.charge, "multiplicity": cli.multiplicity,
        "requested_root": control.root, "roots": control.roots, "follow": follow,
        "ground_optimized": ground.is_some(), "ground_cycles": ground.as_ref().map(|g| g.cycles),
        "excited_cycles": cycles, "initial": start.record(), "relaxed": end.record(),
        "zero_point_included": false, "energies": {},
    });
    println!("\n  Electronic transitions   {label}");
    println!("  Geometry    Root       E0 (Eh)             EI (Eh)");
    for (name, p) in [("R0", &start), ("RI", &end)] {
        println!(
            "  {name:<10}  {:>3}  {:>19.12}  {:>19.12}",
            p.root,
            p.ground(),
            p.total
        );
    }
    println!(
        "\n  {:<29} {:>15} {:>14} {:>13}",
        "Quantity", "Eh", "eV", "cm^-1"
    );
    for (key, name, eh) in differences(&start, &end) {
        let ev = eh * HARTREE_TO_EV;
        let cm = eh * HARTREE_TO_CM;
        println!("  {name:<29} {eh:15.10} {ev:14.8} {cm:13.3}");
        data["energies"][key] = serde_json::json!({"eh": eh, "ev": ev, "cm-1": cm});
    }
    data["excited_optimized"] = serde_json::json!(true);
    data["excited_guess"] = serde_json::json!(control.guess);
    crate::advanced::records::collect(|out| {
        out.insert("adiabatic".into(), data.clone());
    });
    println!("  Electronic energies only. A 0-0 energy also requires ZPE(I) - ZPE(0).");
    fs::write(stage.join(FILES[2]), serde_json::to_vec_pretty(&data)?)?;
    Ok(())
}
