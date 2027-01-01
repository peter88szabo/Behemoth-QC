//! Optional machine-readable companion to the specialized driver's report.
//!
//! The executable and the Python worker run one job per process. Only the
//! worker requests collection. Native results are read at the reporting
//! boundary, before rounding. No quantity is inferred from printed text.
//! The existing energy ledger is separate because a counterpoise job drains
//! that ledger between subsystems.

use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

type Fields = Map<String, Value>;
static FIELDS: OnceLock<Mutex<Fields>> = OnceLock::new();

/// Opt in at worker startup. Avoid building any JSON arrays for plain CLI jobs.
#[allow(dead_code)] // Only the Python worker requests this.
pub(crate) fn enable() {
    FIELDS.get_or_init(|| Mutex::new(Map::new()));
}

/// Evaluate a reporting callback only when a consumer requested its data.
pub(crate) fn collect(write: impl FnOnce(&mut Fields)) {
    if let Some(fields) = FIELDS.get() {
        write(&mut fields.lock().expect("job result collector"));
    }
}

/// A scan or counterpoise job reuses the ordinary single-point reporters.
/// Return the aggregate in place of any last fragment or last point fields.
/// Build the aggregate only under Python, leaving CLI output costs unchanged.
pub(crate) fn workflow(name: &str, data: impl FnOnce() -> Value) {
    collect(|fields| {
        fields.retain(|key, _| matches!(key.as_str(), "reference" | "charge" | "multiplicity"));
        fields.insert(name.into(), data());
    });
}

/// Move the final records out of the one-shot worker. Keep method labels
/// because a single calculation can report both reference and correlated totals.
pub(crate) fn finish() -> Fields {
    let mut result = Map::new();
    collect(|fields| {
        result = std::mem::take(fields);
        let energies: std::collections::BTreeMap<_, _> =
            super::cli::energy_ledger::take().into_iter().collect();
        if !energies.is_empty() && !result.contains_key("scan") {
            result.insert("energies_hartree".into(), json!(energies));
        }
    });
    result
}

/// Record the final Cartesian energy derivative dE/dR in atom-major x,y,z
/// order. The sign is that of a gradient, not a force.
pub(crate) fn gradient(energy: Option<f64>, values: &[[f64; 3]]) {
    collect(|out| {
        if let Some(e) = energy {
            out.insert("energy_hartree".into(), json!(e));
        }
        out.insert("gradient_hartree_per_bohr".into(), json!(values));
    });
}

/// Collect vertical roots. Root numbers are one-based in their own spin
/// channel. An absent oscillator strength is different from a measured zero.
pub(crate) fn spectrum(method: &str, spin: &str, energies: &[f64], strengths: Option<&[f64]>) {
    collect(|out| {
        out.insert("spectrum_method".into(), json!(method));
        let states = energies
            .iter()
            .enumerate()
            .map(|(i, e)| {
                json!({
                    "root": i + 1, "spin": spin,
                    "energy_hartree": e, "energy_ev": e * super::HARTREE_TO_EV,
                    "oscillator_strength": strengths.and_then(|s| s.get(i)),
                })
            })
            .collect();
        out.insert("excitations".into(), Value::Array(states));
    });
}

/// Save the GW active window. Orbital numbers follow the one-based notation
/// of the report. Absent levels remain absent, including frozen occupied MOs.
pub(crate) fn quasiparticles(
    channel: &str,
    first: usize,
    occupied: usize,
    energies: &[f64],
    weights: &[f64],
) {
    collect(|out| {
        let block = out.entry("quasiparticles").or_insert_with(|| json!({}));
        block[channel] = json!({
            "first_orbital": first + 1,
            "occupied_orbitals": occupied,
            "energies_hartree": energies,
            "renormalisation": weights,
        });
    });
}

/// One converged dynamics endpoint. Leave the (potentially large) history
/// in the trajectory written by the native integrator.
pub(crate) fn dynamics(md: &behemoth::moldyn::MdResult) {
    collect(|out| {
        out.insert(
            "dynamics".into(),
            json!({
                "steps": md.steps, "trajectory_path": md.trajectory_path,
                "final_positions_bohr": md.final_positions,
                "final_velocities_au": md.final_velocities,
            }),
        );
    });
}

// Only the ordinary route promises the flat fields below. A specialized job
// can have several references, e.g. two fragments, and must keep its own data.
static ORDINARY: AtomicBool = AtomicBool::new(false);

/// One job runs per worker. Opt in only after parsing the ordinary input.
pub(crate) fn begin_ordinary() {
    ORDINARY.store(FIELDS.get().is_some(), Ordering::Relaxed);
}

/// Add ordinary result metadata without modifying a specialized result.
pub(crate) fn ordinary(write: impl FnOnce(&mut Fields)) {
    if ORDINARY.load(Ordering::Relaxed) {
        collect(write);
    }
}

/// Geometry and bases actually used by the native calculation. Capture these
/// once in the Python worker only. Positions are in bohr in input atom order.
pub(crate) fn molecule(mol: &behemoth::molecule::Molecule, jk: Option<&str>) {
    ordinary(|out| {
        let symbols: Vec<_> = mol
            .atom
            .iter()
            .map(|atom| {
                if atom.ghost {
                    format!("Gh({})", atom.element)
                } else {
                    atom.element.clone()
                }
            })
            .collect();
        let coords: Vec<_> = mol.atom.iter().map(|atom| atom.coord).collect();
        let bases: Vec<_> = mol.atom.iter().map(|atom| &atom.basis.name).collect();
        out.insert(
            "geometry".into(),
            json!({"symbols":symbols, "coordinates_bohr":coords}),
        );
        out.insert("orbital_basis".into(), json!(bases));
        out.insert("jk_basis".into(), json!(jk));
        if let Ok(n) = mol.electron_count() {
            out.insert("electrons".into(), json!(n));
        }
    });
}

/// Keep the unrounded SCF reference for a correlated energy or a spectrum.
pub(crate) fn scf(energy: f64, cycles: usize, points: Option<usize>) {
    ordinary(|out| {
        out.insert("reference_energy_hartree".into(), json!(energy));
        out.insert("scf_cycles".into(), json!(cycles));
        if let Some(n) = points {
            out.insert("grid_points".into(), json!(n));
        }
    });
}

/// Record the applied pair-space truncation and the optional fitting basis.
pub(crate) fn correlation(frozen: usize, aux: Option<&str>) {
    ordinary(|out| {
        out.insert("frozen_occupied_orbitals".into(), json!(frozen));
        if let Some(name) = aux {
            out.insert("correlation_basis".into(), json!(name));
        }
    });
}

/// Finish the ordinary input route without a second SCF. The ledger contains
/// separate reference, MP2, CCSD and triples totals. Select by method rather
/// than insertion order. A target root adds its gap just once to the SCF
/// energy. An explicit derivative surface already owns its final energy.
pub(crate) fn finish_native(
    job: &behemoth::engine::Calculation,
    elapsed: f64,
) -> anyhow::Result<Fields> {
    use anyhow::Context;
    use behemoth::engine::{Method, Spin};
    let mut out = finish();
    if FIELDS.get().is_none() {
        return Ok(out);
    }
    let spin = match job.spin {
        Spin::Auto if job.multiplicity == 1 => Spin::Restricted,
        Spin::Auto => Spin::Unrestricted,
        explicit => explicit,
    };
    out.insert("method".into(), json!(job.method.name()));
    out.insert("task".into(), json!(job.task));
    out.insert("spin".into(), json!(spin));
    out.insert("elapsed_seconds".into(), json!(elapsed));
    let target = job.excitations.as_ref().and_then(|x| x.target);
    out.entry("target_root").or_insert_with(|| json!(target));
    if out.get("energy_hartree").and_then(Value::as_f64).is_none() {
        let totals = out.get("energies_hartree");
        let name = [job.method.name()];
        let labels: &[&str] = match job.method {
            Method::Mp2 { .. } => &["RI-MP2", "RI-UMP2", "MP2", "UMP2"],
            Method::Ccsd { triples: true, .. } => &["CCSD(T)", "UCCSD(T)"],
            Method::Ccsd { triples: false, .. } => &["CCSD", "UCCSD"],
            Method::HartreeFock | Method::Hf3c => &["RHF", "ROHF", "UHF"],
            Method::Dft(_) => &["RKS", "UKS"],
            Method::Gfn1Xtb => &["xTB"],
            _ => &name,
        };
        let mut energy = labels
            .iter()
            .find_map(|&key| totals?.get(key)?.as_f64())
            .or_else(|| {
                if matches!(
                    job.method,
                    Method::HartreeFock | Method::Dft(_) | Method::Hf3c
                ) {
                    out.get("reference_energy_hartree")?.as_f64()
                } else {
                    None
                }
            })
            .with_context(|| format!("no {} total in native report", job.method.name()))?;
        if let Some(root) = target {
            let gap = out
                .get("excitations")
                .and_then(|v| v.get(root - 1))
                .and_then(|item| item.get("energy_hartree"))
                .and_then(Value::as_f64)
                .context("target outside solved root window")?;
            energy += gap;
        }
        out.insert("energy_hartree".into(), json!(energy));
    }
    Ok(out)
}
