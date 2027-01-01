//! Small, flat per-element property tables D4 needs beyond D3's covalent
//! radii and r4/r2 values (which are reused directly from `dft_d3`, see
//! `super::covalent_radius`/`super::r4r2`).

use anyhow::{bail, Context, Result};
use serde::Deserialize;

const SOURCE: &str = include_str!("data/element_properties.json");

#[derive(Debug, Deserialize)]
struct ElementProperties {
    electronegativity: Vec<f64>,
    hardness: Vec<f64>,
    effective_charge: Vec<f64>,
}

fn table() -> Result<&'static ElementProperties> {
    static PARSED: std::sync::OnceLock<Result<ElementProperties, String>> =
        std::sync::OnceLock::new();
    PARSED
        .get_or_init(|| serde_json::from_str(SOURCE).map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| anyhow::anyhow!("failed to load D4 element property tables: {error}"))
}

/// Pauling electronegativity, used by D4's own covalent coordination number
/// (which weights each pair's counting function by an electronegativity
/// difference, unlike the EEQ model's plain erf-counted CN).
pub(crate) fn electronegativity(z: usize) -> Result<f64> {
    lookup(&table()?.electronegativity, z, "electronegativity")
}

/// Chemical hardness (Pearson-type), used to build the charge-scaling
/// steepness `gc * eta_i` in `zeta` -- distinct from the EEQ2019 charge
/// model's own hardness table
/// ([`crate::properties::eeq_charges`]), which is a different, separately
/// fitted quantity despite the similar name.
pub(crate) fn hardness(z: usize) -> Result<f64> {
    lookup(&table()?.hardness, z, "hardness")
}

/// Effective (valence) nuclear charge, added to both a reference system's
/// and the actual atom's charge before charge-scaling, so that `zeta`
/// compares chemically comparable quantities rather than raw partial
/// charges.
pub(crate) fn effective_charge(z: usize) -> Result<f64> {
    lookup(&table()?.effective_charge, z, "effective charge")
}

fn lookup(values: &[f64], z: usize, name: &str) -> Result<f64> {
    if z == 0 || z > values.len() {
        bail!("no D4 {name} tabulated for element Z={z}");
    }
    Ok(values[z - 1])
}
