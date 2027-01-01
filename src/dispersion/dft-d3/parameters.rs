//! Functional-dependent D3 damping parameters.

use anyhow::{bail, Context, Result};
use serde::Deserialize;

const PARAMETER_SOURCE: &str = include_str!("data/parameters.json");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum D3Damping {
    /// Becke--Johnson rational damping, conventionally called D3(BJ).
    Rational,
    /// Original D3 zero damping.
    Zero,
    /// Modified Becke--Johnson damping.
    ModifiedRational,
    /// Modified zero damping.
    ModifiedZero,
    /// Optimized-power damping.
    OptimizedPower,
    /// Coupled-cluster singles and doubles optimized damping.
    Cso,
    /// C6-dependent Z damping.
    Z,
}

impl D3Damping {
    pub fn keyword(self) -> &'static str {
        match self {
            Self::Rational => "bj",
            Self::Zero => "zero",
            Self::ModifiedRational => "bjm",
            Self::ModifiedZero => "zerom",
            Self::OptimizedPower => "op",
            Self::Cso => "cso",
            Self::Z => "z",
        }
    }

    pub fn parse(label: &str) -> Result<Self> {
        match normalize(label).as_str() {
            "d3" | "d3bj" | "bj" | "rational" => Ok(Self::Rational),
            "d3zero" | "zero" | "zerodamping" => Ok(Self::Zero),
            "d3bjm" | "bjm" | "modifiedrational" | "mrational" => {
                Ok(Self::ModifiedRational)
            }
            "d3zerom" | "zerom" | "modifiedzero" | "mzero" => Ok(Self::ModifiedZero),
            "d3op" | "op" | "optimizedpower" => Ok(Self::OptimizedPower),
            "d3cso" | "cso" => Ok(Self::Cso),
            "d3z" | "z" => Ok(Self::Z),
            _ => bail!(
                "unsupported D3 damping model {label}; use d3bj, d3zero, d3bjm, d3zerom, d3op, d3cso, or d3z"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct D3Parameters {
    pub damping: D3Damping,
    pub s6: f64,
    pub s8: f64,
    pub s9: f64,
    pub rs6: f64,
    pub rs8: f64,
    pub a1: f64,
    pub a2: f64,
    pub alp: f64,
    pub bet: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct D3Config {
    pub functional: String,
    pub damping: D3Damping,
    pub three_body: bool,
    pub coordination_cutoff_bohr: f64,
    pub two_body_cutoff_bohr: f64,
    pub three_body_cutoff_bohr: f64,
    pub cutoff_smoothing_width_bohr: f64,
}

impl D3Config {
    pub fn new(functional: impl Into<String>, damping: D3Damping) -> Self {
        Self {
            functional: functional.into(),
            damping,
            three_body: false,
            coordination_cutoff_bohr: 40.0,
            two_body_cutoff_bohr: 60.0,
            three_body_cutoff_bohr: 40.0,
            cutoff_smoothing_width_bohr: 0.0,
        }
    }

    pub fn d3_bj(functional: impl Into<String>) -> Self {
        Self::new(functional, D3Damping::Rational)
    }

    pub fn with_three_body(mut self, enabled: bool) -> Self {
        self.three_body = enabled;
        self
    }

    pub fn parameters(&self) -> Result<D3Parameters> {
        parameters_for(&self.functional, self.damping, self.three_body)
    }

    pub fn validate(&self) -> Result<()> {
        if self.functional.trim().is_empty() {
            bail!("D3 requires a functional name for damping-parameter lookup");
        }
        for (name, value) in [
            ("coordination", self.coordination_cutoff_bohr),
            ("two-body", self.two_body_cutoff_bohr),
            ("three-body", self.three_body_cutoff_bohr),
        ] {
            if !value.is_finite() || value <= 0.0 {
                bail!("D3 {name} cutoff must be finite and positive");
            }
        }
        if !self.cutoff_smoothing_width_bohr.is_finite() || self.cutoff_smoothing_width_bohr < 0.0 {
            bail!("D3 cutoff smoothing width must be finite and nonnegative");
        }
        self.parameters()?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
struct RawParameters {
    s6: Option<f64>,
    s8: Option<f64>,
    s9: Option<f64>,
    rs6: Option<f64>,
    rs8: Option<f64>,
    a1: Option<f64>,
    a2: Option<f64>,
    alp: Option<f64>,
    bet: Option<f64>,
}

impl RawParameters {
    fn overlay(self, other: Self) -> Self {
        Self {
            s6: other.s6.or(self.s6),
            s8: other.s8.or(self.s8),
            s9: other.s9.or(self.s9),
            rs6: other.rs6.or(self.rs6),
            rs8: other.rs8.or(self.rs8),
            a1: other.a1.or(self.a1),
            a2: other.a2.or(self.a2),
            alp: other.alp.or(self.alp),
            bet: other.bet.or(self.bet),
        }
    }
}

pub fn parameters_for(
    functional: &str,
    damping: D3Damping,
    three_body: bool,
) -> Result<D3Parameters> {
    let root: serde_json::Value =
        serde_json::from_str(PARAMETER_SOURCE).context("invalid bundled D3 parameter database")?;
    let key = damping.keyword();
    let defaults = table_at(&root, &["default", "parameter", "d3", key])
        .with_context(|| format!("missing default D3-{key} parameters"))?;
    let default_raw: RawParameters =
        serde_json::from_value(defaults.clone()).context("invalid default D3 parameter record")?;

    let parameter_table = table_at(&root, &["parameter"])
        .context("missing functional D3 parameter table")?
        .as_object()
        .context("functional D3 parameter database must be a table")?;
    let normalized = normalize(functional);
    let functional_key = parameter_table
        .keys()
        .find(|candidate| normalize(candidate) == normalized)
        .cloned()
        .or_else(|| alias_target(&normalized).map(str::to_string))
        .with_context(|| {
            format!(
                "no D3 parameters are available for functional {functional}; supply a supported functional or explicit D3 parameters"
            )
        })?;
    let functional_raw_value = table_at(&root, &["parameter", &functional_key, "d3", key])
        .with_context(|| {
            format!(
                "D3-{} parameters are not available for functional {}",
                damping.keyword(),
                functional
            )
        })?;
    let functional_raw: RawParameters = serde_json::from_value(functional_raw_value.clone())
        .context("invalid functional D3 parameter record")?;
    let merged = default_raw.overlay(functional_raw);
    let parameters = D3Parameters {
        damping,
        s6: merged.s6.unwrap_or(1.0),
        s8: merged.s8.unwrap_or(1.0),
        s9: if three_body {
            merged.s9.unwrap_or(1.0)
        } else {
            0.0
        },
        rs6: merged.rs6.unwrap_or(1.0),
        rs8: merged.rs8.unwrap_or(1.0),
        a1: merged.a1.unwrap_or(0.4),
        a2: merged.a2.unwrap_or(5.0),
        alp: merged.alp.unwrap_or(14.0),
        bet: merged.bet.unwrap_or(0.0),
    };
    for (name, value) in [
        ("s6", parameters.s6),
        ("s8", parameters.s8),
        ("s9", parameters.s9),
        ("rs6", parameters.rs6),
        ("rs8", parameters.rs8),
        ("a1", parameters.a1),
        ("a2", parameters.a2),
        ("alp", parameters.alp),
        ("bet", parameters.bet),
    ] {
        if !value.is_finite() {
            bail!("non-finite {name} in D3 parameters for {functional}");
        }
    }
    Ok(parameters)
}

fn table_at<'a>(root: &'a serde_json::Value, path: &[&str]) -> Option<&'a serde_json::Value> {
    path.iter().try_fold(root, |value, key| value.get(*key))
}

fn normalize(label: &str) -> String {
    label
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .collect()
}

fn alias_target(normalized: &str) -> Option<&'static str> {
    match normalized {
        "bp86" => Some("bp"),
        "b3lyp5" => Some("b3lyp"),
        "bhandhlyp" => Some("bhlyp"),
        "camb3lyp" => Some("camb3lyp"),
        "m062x" => Some("m062x"),
        "m06l" => Some("m06l"),
        "pbe1pbe" | "pbeh1pbe" => Some("pbe0"),
        "revpbe0" => Some("revpbe0"),
        "tpssh" => Some("tpssh"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_pbe_bj_parameters_from_original_database() {
        let p = parameters_for("PBE", D3Damping::Rational, false).unwrap();
        assert!((p.a1 - 0.4289).abs() < 1.0e-14);
        assert!((p.a2 - 4.4407).abs() < 1.0e-14);
        assert!((p.s8 - 0.7875).abs() < 1.0e-14);
        assert_eq!(p.s9, 0.0);
    }

    #[test]
    fn three_body_is_explicitly_enabled() {
        let p = parameters_for("PBE", D3Damping::Rational, true).unwrap();
        assert_eq!(p.s9, 1.0);
    }
}
