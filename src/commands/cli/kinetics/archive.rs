//! Read the same rates printed by the electronic workflows. Always check
//! ordered state labels, absolute well energies, temperatures and line
//! widths. Transfer counts already include the spin-population average.

use crate::advanced::HARTREE_TO_EV;
use super::{fs, json, BTreeMap, BTreeSet, Channel, Path, Value};
use anyhow::{bail, ensure, Context, Result};

/// Temperature and state metadata shared by all rates in a single pulse.
/// Explicit manual rates allow a deliberately mixed model. A pair of
/// archives cannot silently identify different wells as the same state.
pub(super) struct Reader {
    pub temp: Option<f64>,
    pub warnings: BTreeSet<String>,
    energies: BTreeMap<String, f64>,
    metadata: BTreeMap<String, Value>,
}

struct Rate {
    value: f64,
    temperature: f64,
    sigma: Option<f64>,
    source: &'static str,
    error: Option<f64>,
}

/// Require the actual positive-frequency Einstein-A observable. In a
/// broadened profile use the narrow-line moment, which removes the
/// artificial cubic weighting of the Gaussian tails. Stick rates need
/// a certified small omitted contribution at 0 K.
fn radiative(v: &Value) -> Result<Rate> {
    let thermal = &v["correlation"]["emission"];
    let profile = !thermal.is_null();
    let e = if profile { thermal } else { &v["emission"] };
    ensure!(
        e["observable"] == "Einstein_A_s-1",
        "no emission rate in inverse seconds"
    );
    let (value, bound, temperature, source) = if profile {
        (
            number(e, "narrow_line_estimate")?,
            number(e, "threshold_bound")?,
            number(e, "temperature_k")?,
            "thermal Einstein A, narrow-line moment",
        )
    } else {
        (
            number(e, "sum")?,
            number(e, "missing_rate_upper_bound_s-1")?,
            0.,
            "0 K Einstein A stick sum",
        )
    };
    ensure!(
        bound >= 0. && bound <= 0.01 * value,
        "emission uncertainty exceeds one percent. Tighten the width or increase the stick limit"
    );
    Ok(Rate {
        value,
        temperature,
        sigma: None,
        source,
        error: Some(bound),
    })
}

/// Never choose the first of several widths by accident. When the source
/// contains a single rate the input selector is optional.
fn select<'a>(rows: &'a [Value], width: Option<f64>) -> Result<(&'a Value, f64)> {
    let mut selected = None;
    for row in rows {
        let w = number(row, "sigma_ev")?;
        ensure!(w > 0., "invalid width in archive");
        if width.is_none_or(|s| (w - s).abs() <= 1e-8 * s) {
            ensure!(
                selected.is_none(),
                "ambiguous archived width. Specify one sigma_ev or remove duplicate widths"
            );
            selected = Some((row, w));
        }
    }
    selected.context("no rate at the requested sigma_ev")
}

/// Internal conversion uses the signed momentum trace, including at 0 K.
/// An optional truncated ladder never replaces this result.
fn conversion(v: &Value, width: Option<f64>) -> Result<Rate> {
    let (row, w) = select(v["rates"].as_array().context("missing IC trace")?, width)?;
    for (key, tol) in [
        ("moment_error", 1e-7),
        ("mesh_relative_change", 1e-6),
        ("quadrature_relative_bound", 1e-6),
    ] {
        let err = number(row, key)?;
        ensure!(err >= 0. && err <= tol, "unresolved IC {key}");
    }
    let value = number(row, "rate_s-1")?;
    Ok(Rate {
        value,
        temperature: number(v, "temperature_k")?,
        sigma: Some(w),
        source: "thermal internal conversion",
        error: Some(value * number(row, "quadrature_relative_bound")?),
    })
}

/// ISC and RISC can use a certified thermal rate or an independently
/// bounded zero-temperature ladder. A failed thermal result is never
/// replaced by a possibly misleading few-state sum.
fn spin_change(v: &Value, width: Option<f64>) -> Result<Rate> {
    if let Some(t) = v.get("thermal_isc") {
        let (row, w) = select(t["rates"].as_array().context("missing ISC rates")?, width)?;
        ensure!(
            row["resolved"] == true,
            "unresolved thermal ISC. Check the release, linewidth and Fourier tail"
        );
        let value = number(row, "rate_s-1")?;
        let err = number(row, "mesh_change_s-1")?.abs() + number(row, "alias_bound_s-1")?.abs();
        ensure!(
            err <= 0.01 * value,
            "thermal ISC numerical error exceeds one percent"
        );
        return Ok(Rate {
            value,
            temperature: number(t, "temperature_k")?,
            sigma: Some(w),
            source: "thermal ISC",
            error: Some(err),
        });
    }
    let rows = if let Some(row) = v.get("isc") {
        std::slice::from_ref(row)
    } else {
        v["rates"]
            .as_array()
            .context("missing ISC rate")?
            .as_slice()
    };
    let (row, w) = select(rows, width)?;
    let value = number(row, "partial_rate_s-1")?;
    let bound = number(row, "missing_rate_upper_bound_s-1")?;
    ensure!(
        row["truncation_below_one_percent"] == true && bound >= 0. && bound <= 0.01 * value,
        "unresolved ISC ladder. Increase max_quanta or request the correlation solver"
    );
    Ok(Rate {
        value,
        temperature: 0.,
        sigma: Some(w),
        source: "0 K ISC stick sum",
        error: Some(bound),
    })
}

/// Only fixed-name Behemoth products are accepted. A stale archive must
/// not survive a failed recalculation just because its JSON still exists.
fn load(path: &Path, file: &str) -> Result<Value> {
    let task = match file {
        "vibronic.json" => "adiabatic",
        "spectrum.json" => "spectrum",
        "ic.json" => "ic",
        "isc.json" => "isc",
        _ => bail!("expected vibronic.json, spectrum.json, ic.json or isc.json"),
    };
    let marker = path.with_file_name(format!("{task}_status.json"));
    let v: Value = serde_json::from_slice(
        &fs::read(&marker)
            .with_context(|| format!("missing completion marker {}", marker.display()))?,
    )?;
    ensure!(
        v["status"] == "complete"
            && v["task"] == task
            && v["outputs"]
                .as_array()
                .is_some_and(|a| a.iter().any(|e| e == file)),
        "failed, incomplete or unlisted rate archive"
    );
    Ok(serde_json::from_reader(fs::File::open(path)?)?)
}

impl Reader {
    pub(super) fn new(temp: Option<f64>) -> Result<Self> {
        ensure!(
            temp.is_none_or(|t| t >= 0. && t.is_finite()),
            "invalid temperature_k"
        );
        Ok(Self {
            temp,
            warnings: BTreeSet::new(),
            energies: BTreeMap::new(),
            metadata: BTreeMap::new(),
        })
    }

    /// Check that all occurrences of a well have matching zero-point
    /// inclusive electronic energies and that the release is counted once.
    fn endpoints(&mut self, c: &Channel, v: &Value, file: &str, inline: bool) -> Result<()> {
        let (a, b, ea, eb) = match file {
            "vibronic.json" => {
                let energy = |key: &str| -> Result<f64> {
                    Ok(number(&v[key], "energy_eh")? + number(&v[key], "zpe_eh")?)
                };
                (
                    &v["excited"]["name"],
                    &v["ground"]["name"],
                    energy("excited")?,
                    energy("ground")?,
                )
            }
            _ => {
                let (x, y) = if file == "ic.json" {
                    ("initial", "final")
                } else {
                    ("initial_term", "final_term")
                };
                (
                    &v[x],
                    &v[y],
                    number(v, "initial_zpe_inclusive_eh")?,
                    number(v, "final_zpe_inclusive_eh")?,
                )
            }
        };
        ensure!(
            a == c.from.as_str() && b == c.target(),
            "archived direction {a} -> {b} disagrees with {} -> {}",
            c.from,
            c.target()
        );
        for (s, e) in [(c.from.as_str(), ea), (c.target(), eb)] {
            if let Some(base) = self.energies.insert(s.to_owned(), e) {
                ensure!(
                    (e - base).abs() < 2e-6,
                    "incompatible zero-point energies for {s}"
                );
            }
        }
        let release = match file {
            "vibronic.json" => number(&v["electronic"]["energies"]["zero_zero"], "ev")?,
            "spectrum.json" => number(v, "zero_zero_ev")?,
            _ => number(v, "release_ev")?,
        };
        ensure!(
            (release - (ea - eb) * HARTREE_TO_EV).abs() < 2e-5,
            "inconsistent release between {a} and {b}"
        );
        if let Some(value) = v["thermal_isc"]["release_ev"].as_f64() {
            ensure!((value - release).abs() < 2e-5, "wrong thermal ISC release");
        }
        for key in ["protocol", "atoms", "masses_amu", "qp_counts"] {
            // Earlier inline IC records kept atom and QP metadata only on
            // the enclosing vibronic archive, already checked above. If a
            // second copy exists it must agree, including an explicit null.
            if inline && v.get(key).is_none() {
                continue;
            }
            let h = &v[key];
            if h.is_null() && key != "qp_counts" {
                self.warnings.insert(format!("Earlier archive lacks {key}. Verify the electronic model and the identity of the molecules."));
            } else if let Some(prev) = self.metadata.insert(key.to_owned(), h.clone()) {
                ensure!(prev == *h, "incompatible {key} among rate archives");
            }
        }
        Ok(())
    }

    /// Preserve pole and density alerts. A flagged high root somewhere in
    /// the archive window need not be the pair being read, so retain the warning
    /// and leave the state assignment visible to the user.
    fn alerts(&mut self, v: &Value) {
        for h in [&v["soc"]["response_checks"], &v["soc_response_checks"]] {
            for entry in h.as_object().into_iter().flat_map(|x| x.values()) {
                for w in entry["warnings"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                {
                    self.warnings.insert(w.to_string());
                }
            }
        }
        for key in ["density_alerts_initial", "density_alerts_final"] {
            if v[key]
                .as_array()
                .is_some_and(|a| a.iter().any(|x| !x.is_null()))
            {
                self.warnings.insert(format!(
                    "Density diagnostic {key} = {}. Check the archive window.",
                    v[key]
                ));
            }
        }
    }

    /// Match the observable and its direction to a physical edge. Numeric
    /// units, state selection and quadrature quality are part of the import.
    pub(super) fn rate(
        &mut self,
        base: &Path,
        path: &Path,
        out: &Path,
        c: &Channel,
    ) -> Result<(f64, Value)> {
        let full = base.join(path).canonicalize()?;
        ensure!(
            full.parent() != Some(out),
            "use a separate directory for the kinetic analysis"
        );
        let file = full
            .file_name()
            .and_then(|s| s.to_str())
            .context("invalid rate filename")?;
        let v = load(&full, file)?;
        self.endpoints(c, &v, file, false)?;
        let optical = matches!(file, "vibronic.json" | "spectrum.json");
        let embedded = if file == "vibronic.json" {
            &v["internal_conversion"]
        } else {
            &v
        };
        let rate =
            match c.kind.as_str() {
                "fluorescence" | "phosphorescence" if optical => {
                    if c.kind == "phosphorescence" {
                        ensure!(v["soc"]["emission_population"]=="equal magnetic components",
                        "phosphorescence requires equally populated magnetic components");
                        self.alerts(&v);
                    }
                    radiative(&v)?
                }
                "ic" if matches!(file, "vibronic.json" | "ic.json") => {
                    if file == "vibronic.json" {
                        self.endpoints(c, embedded, "ic.json", true)?;
                    }
                    conversion(embedded, c.sigma_ev)?
                }
                "isc" | "risc" if file == "isc.json" || optical && c.from.starts_with('T') => {
                    if file == "isc.json" {
                        let n = if c.from.starts_with('T') { 3 } else { 1 };
                        ensure!(
                            v["initial_multiplicity"] == n,
                            "incorrect magnetic averaging in ISC archive"
                        );
                    }
                    self.alerts(&v);
                    spin_change(&v, c.sigma_ev)?
                }
                _ => bail!("{} is unavailable from {file}", c.kind),
            };
        ensure!(
            rate.value >= 0. && rate.value.is_finite() && rate.temperature >= 0.,
            "invalid kinetic rate or temperature"
        );
        if let Some(t) = self.temp {
            ensure!(
                (t - rate.temperature).abs() < 1e-6,
                "temperature mismatch ({t} K versus {} K). Replay the rates at one temperature",
                rate.temperature
            );
        }
        self.temp = Some(rate.temperature);
        let mut details = json!({"origin":path,"observable":rate.source,"temperature_k":rate.temperature,
            "sigma_ev":rate.sigma,"numerical_check_s-1":rate.error,"protocol":v["protocol"],
            "method":v["method"],"electronic_model":v["electronic_model"]});
        if c.kind == "ic" {
            details["projection"] = embedded["projection"].clone();
            details["coupling_convention"] = embedded["coupling_convention"].clone();
        }
        Ok((rate.value, details))
    }
}

pub(super) fn number(v: &Value, key: &str) -> Result<f64> {
    v[key]
        .as_f64()
        .filter(|x| x.is_finite())
        .with_context(|| format!("missing or invalid archive value {key}"))
}
