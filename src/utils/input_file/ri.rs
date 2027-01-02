//! Block-local resolution-of-the-identity switches shared by native, Rust
//! and Python inputs. The SCF, pair and response integral providers describe
//! distinct approximations, even if they happen to use the same fitting basis.
use super::{BehemothInput, InputSection};
use anyhow::{bail, ensure, Context, Result};

/// Read the documented switch strictly. In particular a misspelled basis
/// must never turn fitting off by being interpreted as a false value.
pub fn ri_enabled(value: &str, block: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => bail!("@{block} ri_aux expects true or false, got '{value}'"),
    }
}

impl BehemothInput {
    /// Driver methods carry their integral source in a typed method variant.
    /// Keep the user's method line intact for diagnostics. A missing switch
    /// leaves an explicit RI or CD method and all historical defaults intact.
    pub fn correlation_fitting(&self) -> Result<Option<(&'static str, bool)>> {
        let mut choice = None;
        for block in ["mp2", "ccsd", "cc2", "adc2", "eom"] {
            if let Some(value) = self.section(block).and_then(|s| s.entries.get("ri_aux")) {
                let on = ri_enabled(value, block)?;
                ensure!(
                    choice.is_none(),
                    "set ri_aux only in the selected correlation method's block"
                );
                ensure!(
                    on || (self.auxbasis.is_empty()
                        && !self.sections[block].entries.contains_key("aux")),
                    "@{block} ri_aux = false conflicts with a correlation auxbasis"
                );
                choice = Some((block, on));
            }
        }
        Ok(choice)
    }

    /// Map an explicit switch to the existing integral selectors before
    /// the two driver schemas diverge. Missing switches never change defaults.
    pub(super) fn resolve_ri_switches(&mut self) -> Result<()> {
        ensure!(
            !self.values.contains_key("ri_aux"),
            "put ri_aux = true or false in @scf or the relevant method block"
        );
        // TDHF and TDDFT use the same response controls.
        if self
            .section("tdhf")
            .is_some_and(|s| s.entries.contains_key("ri_aux"))
        {
            ensure!(
                !self.sections.contains_key("tddft"),
                "give one response block"
            );
            if let Some(hf) = self.sections.remove("tdhf") {
                self.sections.insert("tddft".into(), hf);
            }
        }
        if let Some(dh) = self.sections.get_mut("double_hybrid") {
            resolve_doubles(dh)?;
        }
        let method = self
            .value("method")
            .unwrap_or_default()
            .to_ascii_lowercase();
        if let Some(pccd) = self.sections.get_mut("pccd") {
            // Orbital-optimised pCCD derives the fit from the RHF reference.
            if let Some(v) = pccd.entries.remove("ri_aux") {
                ensure!(
                    method.contains("pccd") || method.contains("ap1rog"),
                    "@pccd ri_aux requires a pCCD calculation"
                );
                let on = ri_enabled(&v, "pccd")?;
                ensure!(
                    on || !pccd.entries.contains_key("aux"),
                    "@pccd ri_aux = false conflicts with its auxiliary basis"
                );
                let scf = self.sections.entry("scf".into()).or_default();
                if let Some(setting) = scf.entries.get("ri_aux") {
                    ensure!(
                        on == ri_enabled(setting, "scf")?,
                        "pCCD shares its RI choice with @scf. Use the same ri_aux in both blocks"
                    );
                } else {
                    scf.entries.insert("ri_aux".into(), on.to_string());
                }
            }
        }
        // GW, BSE and RPA expose one common product basis. A basis supplied
        // via a sibling block must not undo an explicit request to disable RI.
        let screening_basis = ["gw", "bse", "rpa"].iter().any(|b| {
            self.section(b)
                .is_some_and(|s| s.entries.contains_key("aux"))
        });
        for (block, fitted, unfitted) in [
            ("tddft", "fitted", "exact"),
            ("gw", "fitted", "exact"),
            ("bse", "fitted", "exact"),
            ("rpa", "fitted", "exact"),
            ("casci", "ri", "exact"),
            ("casscf", "ri", "exact"),
            ("unoslgpt", "ri", "cholesky"),
        ] {
            let Some(section) = self.sections.get_mut(block) else {
                continue;
            };
            let Some(v) = section.entries.remove("ri_aux") else {
                continue;
            };
            let on = ri_enabled(&v, block)?;
            let named = section.entries.contains_key("aux")
                || section.entries.contains_key("auxiliary_basis")
                || (matches!(block, "gw" | "bse" | "rpa") && screening_basis);
            ensure!(
                on || !named,
                "@{block} ri_aux = false conflicts with a fitting basis"
            );
            ensure!(
                !section.entries.contains_key("integrals")
                    && !section.entries.contains_key("integral_provider"),
                "specify @{block} integral selection once, using ri_aux = true or false"
            );
            section.entries.insert(
                "integrals".into(),
                if on { fitted } else { unfitted }.into(),
            );
        }
        self.resolve_post_cas_fit("nevpt2")?;
        self.resolve_post_cas_fit("ac")?;
        Ok(())
    }

    /// NEVPT2 and AC can reuse fitted CASSCF factors. If explicitly disabled, force
    /// its own Cholesky construction in that case, using the existing default
    /// threshold unless the user supplied one. The converse needs an RI-C
    /// basis even after a conventional CASSCF calculation.
    fn resolve_post_cas_fit(&mut self, block: &str) -> Result<()> {
        let inherit_ri = self
            .section("casscf")
            .and_then(|s| s.entries.get("integrals"))
            .is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "ri" | "df" | "density_fitting"
                )
            });
        let Some(section) = self.sections.get_mut(block) else {
            return Ok(());
        };
        let Some(v) = section.entries.remove("ri_aux") else {
            return Ok(());
        };
        if ri_enabled(&v, block)? {
            ensure!(
                !section.entries.contains_key("cholesky_threshold"),
                "@{block} ri_aux = true conflicts with cholesky_threshold"
            );
            // AC historically inherits the CASSCF factors verbatim. Keep
            // that basis if the user requests RI without overriding it.
            if block == "ac" && inherit_ri && !section.entries.contains_key("auxiliary_basis") {
                return Ok(());
            }
            if !section.entries.contains_key("auxiliary_basis") {
                let orbital = self.basis.resolve(&self.geometry.elements, "basis")?;
                let first = orbital
                    .first()
                    .context("RI for post-CASSCF correlation requires an orbital basis")?;
                ensure!(
                    orbital.iter().all(|b| b.eq_ignore_ascii_case(first)),
                    "choose one @{block} auxiliary_basis for a mixed orbital basis"
                );
                section.entries.insert(
                    "auxiliary_basis".into(),
                    format!("{}-rifit", first.to_ascii_lowercase()),
                );
            }
        } else {
            ensure!(
                !section.entries.contains_key("auxiliary_basis"),
                "@{block} ri_aux = false conflicts with auxiliary_basis"
            );
            if inherit_ri {
                section
                    .entries
                    .entry("cholesky_threshold".into())
                    .or_insert_with(|| "1e-6".into());
            }
        }
        Ok(())
    }
}

/// The option controls both ground-state PT2 and, where present, its
/// perturbative excitation correction. Keep explicit basis names distinct
/// from the switch. Historical aux values still select their former paths.
fn resolve_doubles(section: &mut InputSection) -> Result<()> {
    if let Some(basis) = section.entries.remove("ri_basis") {
        ensure!(
            !basis.trim().is_empty()
                && !matches!(
                    basis.trim().to_ascii_lowercase().as_str(),
                    "false" | "true" | "on" | "off" | "none" | "exact" | "conventional"
                ),
            "ri_basis needs a basis name. Use ri_aux = true or false to select fitting"
        );
        ensure!(
            section.entries.insert("aux".into(), basis).is_none(),
            "specify the double-hybrid fitting basis only once"
        );
    }
    let Some(value) = section.entries.remove("ri_aux") else {
        return Ok(());
    };
    let on = ri_enabled(&value, "double_hybrid")?;
    if let Some(name) = section.entries.get("aux") {
        ensure!(
            on && !matches!(
                name.trim().to_ascii_lowercase().as_str(),
                "false" | "off" | "none" | "exact" | "conventional"
            ),
            "a PT2 fitting basis requires @double_hybrid ri_aux = true. Remove the basis to disable the fit"
        );
    } else {
        section
            .entries
            .insert("aux".into(), if on { "auto" } else { "none" }.into());
    }
    Ok(())
}
