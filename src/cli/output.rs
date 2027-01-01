//! Text for terminal clients and a separate, lossless JSON result for tools.
//! User inputs and previous job output are never opened for truncation.

use anyhow::{Context, Result};
use behemoth::engine::{CalculationResult, Task};
use behemoth::normalmode::{coord_labels, print_hessian_matrix};
use ndarray::Array2;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

#[path = "spectroscopy_output.rs"]
mod spectroscopy;
pub(crate) use spectroscopy::replay;

const GEOMETRY: &str = "optimized_geometry.xyz";
// The original spelling is still used by existing GUI clients.
const LEGACY_GEOMETRY: &str = "optimized_geoemtry.xyz";
const TRAJECTORY: &str = "optimization_trajectory.xyz";
const IRC: &str = "irc_trajectory.xyz";

/// Detect collisions with a previous job before doing any electronic work.
/// Every subsequent creation still uses create_new for concurrent callers.
pub(super) fn check_paths(job: &behemoth::engine::Calculation, json: Option<&Path>) -> Result<()> {
    let names: &[&str] = match job.control.relax.unwrap_or(job.task) {
        Task::Optimize | Task::TransitionState => &[GEOMETRY, LEGACY_GEOMETRY, TRAJECTORY],
        Task::Irc => &[IRC],
        _ => &[],
    };
    for name in names.iter().copied().chain(spectroscopy::files(job)) {
        let path = Path::new(name);
        anyhow::ensure!(
            !path.try_exists()?,
            "{} already exists, use a fresh output directory",
            name
        );
        if let Some(j) = json {
            if j.file_name() == path.file_name() {
                let parent = j
                    .parent()
                    .filter(|x| !x.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                anyhow::ensure!(
                    parent.canonicalize()? != std::env::current_dir()?,
                    "JSON would replace {name}"
                );
            }
        }
    }
    Ok(())
}

fn new_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .with_context(|| {
            format!(
                "cannot create {}, use a fresh output directory",
                path.display()
            )
        })?;
    file.write_all(bytes)?;
    Ok(())
}

pub(super) fn write_json(path: &Path, r: &CalculationResult) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(r)?;
    bytes.push(b'\n');
    new_file(path, &bytes)
}

pub(super) fn display(r: &CalculationResult, plan: &[String]) -> Result<()> {
    for w in r.warnings.iter().filter(|w| !plan.contains(w)) {
        println!("Warning: {w}");
    }
    println!(
        "Method: {}   Reference: {:?}   Electrons: {}",
        r.method, r.spin, r.electrons
    );
    if let Some(b) = &r.jk_basis {
        println!("RI-JK basis: {b}")
    }
    if let Some(b) = &r.correlation_basis {
        println!("Correlation fitting basis: {b}")
    }
    if let Some(n) = r.frozen_occupied_orbitals {
        println!("Frozen core: {n} orbitals per spin ({} electrons)", 2 * n);
    }
    if let Some(n) = r.scf_cycles {
        println!("SCF cycles: {n}")
    }
    if let Some(n) = r.grid_points {
        println!("XC grid points: {n}")
    }
    if let Some(e) = r.reference_energy_hartree {
        println!("Reference energy: {e:.12} Eh")
    }
    println!("Total energy: {:.12} Eh", r.energy_hartree);
    if let Some([x, y, z]) = r.dipole_au {
        let d = (x * x + y * y + z * z).sqrt() * 2.541746473;
        println!("Dipole (au): {x:13.8} {y:13.8} {z:13.8}    |mu| = {d:.7} D");
    }
    for o in &r.orbitals {
        println!("{} molecular orbitals (Eh)", o.spin);
        for (i, e) in o.energies_hartree.iter().enumerate() {
            println!(
                "{:5} {:>8} {e:16.10}",
                i + 1,
                if i < o.occupied {
                    "occupied"
                } else {
                    "virtual"
                }
            );
        }
    }
    if !r.excitations.is_empty() {
        println!("root       energy(eV)     lambda(nm)            f");
        for x in &r.excitations {
            println!(
                "{:4} {:16.8} {:14.4} {:14.8}",
                x.root,
                x.energy_ev,
                1239.841984332 / x.energy_ev,
                x.oscillator_strength
            );
        }
        if let Some(k) = r.target_root {
            println!("Target root: {k}")
        }
    }
    if let Some(g) = &r.gradient_hartree_per_bohr {
        println!(
            "Nuclear gradient (Eh/bohr)\nEnergy: {:.12} Eh",
            r.energy_hartree
        );
        for (i, [x, y, z]) in g.iter().enumerate() {
            println!(
                "{:5} {:4} {x:18.12} {y:18.12} {z:18.12}",
                i + 1,
                r.geometry.symbols[i]
            );
        }
    }
    if !r.trajectory.is_empty() {
        let mut frames = String::new();
        for (i, t) in r.trajectory.iter().enumerate() {
            frames.push_str(
                &t.geometry
                    .to_xyz(&format!("cycle {i} E = {:.14} Eh", t.energy_hartree)),
            );
        }
        if r.task == Task::Irc {
            new_file(Path::new(IRC), frames.as_bytes())?;
        } else {
            println!("converged : true");
            println!("cycles    : {}", r.trajectory.len().saturating_sub(1));
            println!("E(final)  : {:.12} Eh", r.energy_hartree);
            if let Some(g) = &r.gradient_hartree_per_bohr {
                let v =
                    (g.iter().flatten().map(|x| x * x).sum::<f64>() / (g.len() * 3) as f64).sqrt();
                println!("RMS(g)    : {v:.10} Eh/bohr");
            }
            let end = r
                .geometry
                .to_xyz(&format!("energy = {:.14} Eh", r.energy_hartree));
            for name in [GEOMETRY, LEGACY_GEOMETRY] {
                new_file(Path::new(name), end.as_bytes())?;
            }
            new_file(Path::new(TRAJECTORY), frames.as_bytes())?;
        }
    }
    if let Some(h) = &r.hessian_hartree_per_bohr2 {
        let n = h.len();
        let cart = Array2::from_shape_fn((n, n), |(i, j)| h[i][j]);
        println!(
            "Hessian method: {}",
            r.hessian_kind.as_deref().unwrap_or("unknown")
        );
        print_hessian_matrix(
            "Cartesian Hessian (Eh/bohr^2)",
            &cart,
            &coord_labels(&r.geometry.symbols),
        );
    }
    if let Some(v) = &r.vibrations {
        println!("Mode    Frequency (cm^-1)     IR (km/mol)");
        for (i, f) in v.frequencies_cm1.iter().enumerate() {
            let ir = v
                .ir_intensities_km_mol
                .as_ref()
                .map(|a| format!("{:14.6}", a[i]))
                .unwrap_or_default();
            println!("{:4} {f:20.6} {ir}", i + 1);
        }
        println!("Zero-point energy: {:.10} Eh", v.zero_point_hartree);
        if let Some(t) = &v.thermochemistry {
            println!(
                "Thermochemistry at {:.2} K and {:.1} Pa",
                t.temperature_k, t.pressure_pa
            );
            println!("Rotational symmetry number: {}", t.rotational_symmetry);
            println!("qRRHO cutoff: {:.3} cm-1", t.qrrho_cutoff_cm1);
            println!("H - E(elec): {:.10} Eh", t.enthalpy_correction_hartree);
            println!("G - E(elec): {:.10} Eh", t.gibbs_correction_hartree);
            println!("Entropy: {:.6} J/(mol K)", t.entropy_j_mol_k);
        }
    }
    if let Some(s) = &r.spectroscopy {
        spectroscopy::display(s)?;
    }
    println!("Elapsed: {:.3} s", r.elapsed_seconds);
    Ok(())
}
