//! Translate block-scoped --FAMILY-ri-aux true|false options on the
//! standalone command line. File inputs use BehemothInput directly.
//! Resolve all selections before the driver checks the reference.
use super::super::driver_correlation::{driver_correlation, CorrelationLevel};
use anyhow::{bail, ensure, Context, Result};
use behemoth::input_file::ri_enabled;

/// Separate the switches from the old CLI flags, preserving their order.
/// No string replacement is performed on paths or arbitrary values.
pub(super) fn expand(mut args: Vec<String>) -> Result<Vec<String>> {
    if !args
        .iter()
        .any(|a| a.starts_with("--") && a.ends_with("-ri-aux"))
    {
        return Ok(args);
    }
    let mut selected = std::collections::BTreeMap::new();
    let mut out = Vec::new();
    let mut it = args.drain(..);
    while let Some(flag) = it.next() {
        let Some(block) = flag
            .strip_prefix("--")
            .and_then(|b| b.strip_suffix("-ri-aux"))
        else {
            out.push(flag);
            continue;
        };
        let raw = it
            .next()
            .with_context(|| format!("{flag} requires true or false"))?;
        let on = ri_enabled(&raw, block)?;
        let key = match block {
            "pccd" => "scf",
            "bse" | "rpa" => "gw",
            "tdhf" => "tddft",
            k => k,
        };
        ensure!(
            selected.insert(key.to_owned(), on).is_none(),
            "specify {key} fitting only once"
        );
    }
    for (block, on) in selected {
        let reject = |names: &[&str]| -> Result<()> {
            if let Some(flag) = out.iter().find(|f| names.contains(&f.as_str())) {
                bail!("--{block}-ri-aux conflicts with {flag}");
            }
            Ok(())
        };
        let option = |value: &str| {
            out.windows(2)
                .find(|a| a[0] == value)
                .map(|p| p[1].as_str())
        };
        match block.as_str() {
            "scf" => {
                reject(&["--two-electron", "--no-rijk", "--norijk"])?;
                if !on {
                    reject(&["--jk-basis", "--pccd-aux"])?;
                }
                out.extend([
                    "--two-electron".into(),
                    if on { "rijk" } else { "exact" }.into(),
                ]);
            }
            "double-hybrid" => {
                if let Some(basis) = option("--double-hybrid-aux") {
                    ensure!(
                        on && !matches!(
                            basis.to_ascii_lowercase().as_str(),
                            "none" | "off" | "exact" | "conventional"
                        ),
                        "the double-hybrid auxiliary basis requires --double-hybrid-ri-aux true"
                    );
                } else {
                    out.extend([
                        "--double-hybrid-aux".into(),
                        if on { "auto" } else { "none" }.into(),
                    ]);
                }
            }
            "mp2" | "cc2" | "adc2" | "eom" | "ccsd" => {
                let idx = out
                    .iter()
                    .position(|v| v == "--method")
                    .context("supply --method with a correlation RI option")?
                    + 1;
                let label = out.get(idx).context("expected a correlation method")?;
                let mut task = driver_correlation(label)
                    .with_context(|| format!("--{block}-ri-aux cannot select {label}"))?;
                task.select_ri(&block, on)?;
                if block == "ccsd" {
                    reject(&["--ccsd-integrals"])?;
                    if !on {
                        reject(&["--ccsd-aux"])?;
                    }
                    // Exact selects the conventional limit including the
                    // tight 1e-10 Eh factorisation for open-shell CC.
                    let integrals = if on { "ri" } else { "exact" };
                    out.extend(["--ccsd-integrals".into(), integrals.into()]);
                } else if on {
                    ensure!(
                        task.level != CorrelationLevel::EomCcsdStar,
                        "EOM-CCSD* requires conventional integrals"
                    );
                    out[idx] = if task.unrestricted {
                        "ri-ump2".into()
                    } else {
                        task.name().to_ascii_lowercase()
                    };
                }
            }
            "tddft" => {
                reject(&["--tddft-exact", "--tddft-ri", "--tddft-fitted"])?;
                if !on {
                    reject(&["--tddft-aux"])?;
                }
                out.push(if on { "--tddft-ri" } else { "--tddft-exact" }.into());
            }
            "gw" => {
                reject(&["--gw-ri", "--gw-fitted", "--gw-cholesky"])?;
                if on {
                    out.push("--gw-ri".into())
                } else {
                    reject(&["--gw-aux"])?;
                }
            }
            "casci" => {
                ensure!(
                    out.iter().any(|a| a == "--casci"),
                    "--casci-ri-aux requires --casci"
                );
                if on {
                    out.push("--casci-ri".into());
                }
            }
            "casscf" => {
                reject(&["--casscf-integrals"])?;
                if !on {
                    reject(&["--casscf-auxiliary-basis"])?;
                }
                out.extend([
                    "--casscf-integrals".into(),
                    if on { "ri" } else { "exact" }.into(),
                ]);
            }
            "ac" | "nevpt2" => {
                let aux = format!("--{block}-auxiliary-basis");
                let threshold = format!("--{block}-cholesky-threshold");
                if on {
                    reject(&[&threshold])?;
                    if option(&aux).is_none() {
                        let name = option("--basis")
                            .context("supply --basis or an explicit auxiliary basis for RI")?;
                        out.extend([aux, format!("{}-rifit", name.to_ascii_lowercase())]);
                    }
                } else {
                    reject(&[&aux])?;
                    if option(&threshold).is_none() {
                        out.extend([threshold, "1e-6".into()]);
                    }
                }
            }
            "unoslgpt" => {
                reject(&["--unoslgpt-integrals"])?;
                if !on {
                    reject(&["--unoslgpt-aux"])?;
                }
                out.extend([
                    "--unoslgpt-integrals".into(),
                    if on { "ri" } else { "cholesky" }.into(),
                ]);
            }

            _ => bail!("unknown RI selection --{block}-ri-aux"),
        }
    }
    Ok(out)
}
