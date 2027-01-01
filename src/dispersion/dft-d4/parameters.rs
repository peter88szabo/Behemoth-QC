//! Functional-dependent D4 damping parameters, and the D4 charge/CN-model
//! parameters (`ga`, `gc`, `wf`).

use anyhow::{bail, Context, Result};
use serde::Deserialize;

const PARAMETER_SOURCE: &str = include_str!("data/functional_parameters.json");

/// The two-body + optional three-body Becke-Johnson damping parameters for
/// one functional, in the "bj-eeq-atm" variant this project uses exclusively
/// (D4's charge model is always EEQ here; the ATM three-body term is
/// controlled by `s9`, which is 0 to disable it — matching dftd4's own
/// "bj-eeq-two" vs "bj-eeq-atm" convention of only differing in `s9`).
#[derive(Clone, Copy, Debug)]
pub struct D4Parameters {
    pub s6: f64,
    pub s8: f64,
    pub s9: f64,
    pub a1: f64,
    pub a2: f64,
    pub alp: f64,
}

/// Charge/CN-model parameters controlling how the reference systems for one
/// atom are weighted and charge-scaled (independent of the damping
/// parameters above). dftd4's own defaults (`ga=3.0, gc=2.0, wf=6.0`), but
/// some composite methods override these — e.g. r2SCAN-3c uses
/// `ga=2.0, gc=1.0, wf=6.0` (confirmed against both `parameters.toml`, which
/// only carries damping parameters, and Psi4's own r2scan-3c preset, which
/// carries the model parameters separately) — so this project keeps the two
/// concerns distinct rather than folding `ga`/`gc`/`wf` into `D4Parameters`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4ModelParameters {
    pub ga: f64,
    pub gc: f64,
    pub wf: f64,
}

impl Default for D4ModelParameters {
    fn default() -> Self {
        let defaults = model_constants().expect("D4 model constants must load");
        Self {
            ga: defaults.ga_default,
            gc: defaults.gc_default,
            wf: defaults.wf_default,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct D4Config {
    pub functional: String,
    pub three_body: bool,
    pub model: D4ModelParameters,
    pub coordination_cutoff_bohr: f64,
    pub two_body_cutoff_bohr: f64,
    pub three_body_cutoff_bohr: f64,
    pub cutoff_smoothing_width_bohr: f64,
}

impl D4Config {
    pub fn new(functional: impl Into<String>) -> Self {
        Self {
            functional: functional.into(),
            three_body: false,
            model: D4ModelParameters::default(),
            coordination_cutoff_bohr: 40.0,
            two_body_cutoff_bohr: 60.0,
            three_body_cutoff_bohr: 40.0,
            cutoff_smoothing_width_bohr: 0.0,
        }
    }

    pub fn with_three_body(mut self, enabled: bool) -> Self {
        self.three_body = enabled;
        self
    }

    pub fn with_model_parameters(mut self, model: D4ModelParameters) -> Self {
        self.model = model;
        self
    }

    pub fn parameters(&self) -> Result<D4Parameters> {
        parameters_for(&self.functional, self.three_body)
    }

    pub fn validate(&self) -> Result<()> {
        if self.functional.trim().is_empty() {
            bail!("D4 requires a functional name for damping-parameter lookup");
        }
        self.parameters()?;
        Ok(())
    }
}

fn normalize(label: &str) -> String {
    label
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .collect()
}

#[derive(Debug, Deserialize)]
struct DampingEntry {
    s6: Option<f64>,
    s8: f64,
    s9: Option<f64>,
    a1: f64,
    a2: f64,
    alp: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct FunctionalEntry {
    #[serde(rename = "bj-eeq-atm")]
    bj_eeq_atm: DampingEntry,
}

#[derive(Debug, Deserialize)]
struct DefaultEntry {
    #[serde(rename = "bj-eeq-atm")]
    bj_eeq_atm: DefaultDamping,
}

#[derive(Debug, Deserialize)]
struct DefaultDamping {
    s6: f64,
    s9: f64,
    alp: f64,
}

#[derive(Debug, Deserialize)]
struct ParameterFile {
    default: DefaultEntry,
    parameter: std::collections::HashMap<String, FunctionalEntry>,
}

fn parameter_file() -> Result<&'static ParameterFile> {
    static PARSED: std::sync::OnceLock<Result<ParameterFile, String>> = std::sync::OnceLock::new();
    PARSED
        .get_or_init(|| serde_json::from_str(PARAMETER_SOURCE).map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| anyhow::anyhow!("failed to load D4 functional parameters: {error}"))
}

/// Looks up the BJ(+ATM) damping parameters for `functional`.
///
/// `three_body` selects whether the ATM `s9` should be applied (matching
/// dftd4's "bj-eeq-two" (`s9=0`) vs "bj-eeq-atm" (`s9` from the table, almost
/// always `1.0`) convention) — set to `false` to force `s9=0` even if the
/// table's own entry is nonzero, which is how a caller disables three-body
/// without needing a second parameter table.
pub fn parameters_for(functional: &str, three_body: bool) -> Result<D4Parameters> {
    let file = parameter_file()?;
    let normalized = normalize(functional);
    let entry = file
        .parameter
        .iter()
        .find(|(key, _)| normalize(key) == normalized)
        .map(|(_, entry)| &entry.bj_eeq_atm)
        .with_context(|| format!("no D4 parameters are available for functional {functional}"))?;

    let default = &file.default.bj_eeq_atm;
    let s9_table = entry.s9.unwrap_or(default.s9);
    Ok(D4Parameters {
        s6: entry.s6.unwrap_or(default.s6),
        s8: entry.s8,
        s9: if three_body { s9_table } else { 0.0 },
        a1: entry.a1,
        a2: entry.a2,
        alp: entry.alp.unwrap_or(default.alp),
    })
}

#[derive(Debug, Deserialize)]
pub(crate) struct ModelConstants {
    pub ga_default: f64,
    pub gc_default: f64,
    pub wf_default: f64,
    pub covalent_cn_k4: f64,
    pub covalent_cn_k5: f64,
    pub covalent_cn_k6: f64,
    pub covalent_cn_steepness: f64,
}

pub(crate) fn model_constants() -> Result<&'static ModelConstants> {
    const SOURCE: &str = include_str!("data/model_constants.json");
    static PARSED: std::sync::OnceLock<Result<ModelConstants, String>> = std::sync::OnceLock::new();
    PARSED
        .get_or_init(|| serde_json::from_str(SOURCE).map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| anyhow::anyhow!("failed to load D4 model constants: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbe0_matches_the_published_d4_bj_atm_parameters() {
        let params = parameters_for("pbe0", true).unwrap();
        // dftd4 assets/parameters.toml, [parameter.pbe0].d4.bj-eeq-atm.
        assert!((params.s8 - 1.20065498).abs() < 1.0e-8);
        assert!((params.a1 - 0.40085597).abs() < 1.0e-8);
        assert!((params.a2 - 5.02928789).abs() < 1.0e-8);
        assert!((params.s6 - 1.0).abs() < 1.0e-12);
        assert!((params.s9 - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn disabling_three_body_zeroes_s9_even_when_the_table_entry_is_nonzero() {
        let params = parameters_for("pbe0", false).unwrap();
        assert_eq!(params.s9, 0.0);
    }

    #[test]
    fn r2scan_3c_matches_its_published_non_default_damping() {
        // dftd4 assets/parameters.toml, [parameter.r2scan-3c]; independently
        // confirmed against Psi4 1.11's own r2scan-3c dispersion preset
        // (a1=0.42, a2=5.65, s8=0.0, s9=2.0).
        let params = parameters_for("r2scan-3c", true).unwrap();
        assert!((params.s8 - 0.0).abs() < 1.0e-12);
        assert!((params.a1 - 0.42).abs() < 1.0e-12);
        assert!((params.a2 - 5.65).abs() < 1.0e-12);
        assert!((params.s9 - 2.0).abs() < 1.0e-12);
    }

    #[test]
    fn an_unknown_functional_is_rejected_rather_than_silently_defaulted() {
        assert!(parameters_for("not-a-real-functional", true).is_err());
    }
}
