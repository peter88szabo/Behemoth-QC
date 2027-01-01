//! Original gCP element/basis data extracted into a JSON runtime asset.

use std::{collections::HashMap, sync::OnceLock};

use anyhow::{bail, Context, Result};
use serde::Deserialize;

const SOURCE: &str = include_str!("data/parameters.json");
pub(crate) const MAX_GCP_ELEMENT: usize = 36;

#[derive(Debug, Deserialize)]
struct BasisRecord {
    emiss: Vec<f64>,
    nbas: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct GcpData {
    #[allow(dead_code)]
    source: String,
    basis: HashMap<String, BasisRecord>,
    slater_exponents: Vec<f64>,
}

static DATA: OnceLock<GcpData> = OnceLock::new();

fn data() -> &'static GcpData {
    DATA.get_or_init(|| load_data().expect("bundled gCP JSON data must be valid"))
}

pub(crate) fn basis_arrays(name: &str) -> Result<(Vec<f64>, Vec<f64>)> {
    let record = data()
        .basis
        .get(name)
        .with_context(|| format!("unknown bundled gCP basis table {name}"))?;
    Ok((record.emiss.clone(), record.nbas.clone()))
}

pub(crate) fn slater_exponents() -> Result<Vec<f64>> {
    Ok(data().slater_exponents.clone())
}

fn load_data() -> Result<GcpData> {
    let parsed: GcpData =
        serde_json::from_str(SOURCE).context("invalid bundled gCP parameter JSON")?;
    if parsed.slater_exponents.len() != MAX_GCP_ELEMENT {
        bail!(
            "bundled gCP Slater table has {} entries instead of {MAX_GCP_ELEMENT}",
            parsed.slater_exponents.len()
        );
    }
    for (name, record) in &parsed.basis {
        if record.emiss.len() != MAX_GCP_ELEMENT || record.nbas.len() != MAX_GCP_ELEMENT {
            bail!(
                "bundled gCP {name} table dimensions are emiss={}, nbas={}, expected {MAX_GCP_ELEMENT}",
                record.emiss.len(),
                record.nbas.len()
            );
        }
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_literal_and_derived_tables_from_json() {
        let (svp_e, svp_n) = basis_arrays("svp").unwrap();
        assert_eq!(svp_e.len(), 36);
        assert_eq!(svp_n[5], 14.0);
        assert!((svp_e[0] - 0.008_107).abs() < 1.0e-14);

        let (pbeh_e, pbeh_n) = basis_arrays("pbeh3c").unwrap();
        assert_eq!(pbeh_e.len(), 36);
        assert_eq!(pbeh_n.len(), 36);
        assert_eq!(pbeh_e[35], 0.0);
        assert_eq!(slater_exponents().unwrap().len(), 36);
    }
}
