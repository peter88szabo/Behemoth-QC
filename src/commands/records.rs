//! Optional machine-readable companion to the specialized driver's report.
//!
//! The executable and the Python worker run one job per process. Only the
//! worker requests collection. Native results are read at the reporting
//! boundary, before rounding. No quantity is inferred from printed text.
//! The existing energy ledger is separate because a counterpoise job drains
//! that ledger between subsystems.

use serde_json::{json, Map, Value};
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
