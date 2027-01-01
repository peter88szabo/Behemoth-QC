//! Build dispersion and basis-incompleteness terms from the same recipe
//! for validation, energies and derivatives.

use super::{method::normalize, Calculation, Method};
use crate::correlation::dft::range_separated_methods::{self as range, Correction};
use crate::dispersion::{
    dft_d3::{D3Config, D3Damping},
    dft_d4::{D4Config, D4ModelParameters},
    gcp::GcpConfig,
    MolecularCorrectionOptions,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};

impl Calculation {
    pub(super) fn corrections(&self, m: &Molecule) -> Result<MolecularCorrectionOptions> {
        let c = &self.control;
        let f = self.method.name();
        let k = normalize(f);
        // Keep the parameters bound together. The short-range basis term in
        // B97-3c and HF-3c is part of the corresponding gCP parameter set.
        let (disp, gcp, atm) = match k.as_str() {
            "hf3c" => (Some("d3bj"), Some("hf3c"), false),
            "pbeh3c" => (Some("d3bj"), Some("pbeh3c"), true),
            "b3lyp3c" => (Some("d3bj"), Some("b3lyp/sv(p)"), true),
            "b973c" => (Some("d3bj"), Some("b973c"), true),
            "r2scan3c" => (Some("d4"), Some("r2scan3c"), true),
            _ => (c.dispersion.as_deref(), c.gcp.as_deref(), c.three_body),
        };
        let mut out = MolecularCorrectionOptions::default();
        ensure!(!atm || disp.is_some(), "ATM needs a dispersion model");
        if let Some(label) = disp {
            if matches!(normalize(label).as_str(), "d4" | "d4bj" | "d4eeqatm") {
                let mut d4 = D4Config::new(f).with_three_body(atm);
                if k == "r2scan3c" {
                    d4 = d4.with_model_parameters(D4ModelParameters {
                        ga: 2.0,
                        gc: 1.0,
                        wf: 6.0,
                    });
                }
                d4.validate()?;
                out.d4 = Some(d4);
            } else {
                let d3 = D3Config::new(f, D3Damping::parse(label)?).with_three_body(atm);
                d3.validate()?;
                out.d3 = Some(d3);
            }
        }
        if let Some(request) = gcp {
            let config = if request.eq_ignore_ascii_case("auto") {
                let basis = &m.atom[0].basis.name;
                ensure!(
                    m.atom.iter().all(|a| &a.basis.name == basis),
                    "gCP auto needs a uniform basis"
                );
                let method = match k.as_str() {
                    "hf" | "blyp" | "b3lyp" | "tpss" | "pw6b95" => k.as_str(),
                    _ => "gga",
                };
                GcpConfig::new(method, basis)
            } else {
                let (method, basis) = request.split_once('/').unwrap_or((request, ""));
                GcpConfig::new(method, basis)
            };
            config.validate_for_atomic_numbers(
                &m.atom
                    .iter()
                    .map(|a| a.nproton as usize)
                    .collect::<Vec<_>>(),
            )?;
            out.gcp = Some(config);
        }
        if matches!(self.method, Method::Dft(_)) {
            if let Some(recipe) = range::resolve(f) {
                if recipe.correction != Correction::None || recipe.keyword.ends_with("-v") {
                    ensure!(disp.is_none(), "{f} already includes its own dispersion");
                }
            }
        }
        Ok(out)
    }
}
