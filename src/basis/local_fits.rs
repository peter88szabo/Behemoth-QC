//! Optional, read-only extension of the RI catalogue from the user's BASIS
//! directory. Only the six named profiles below may use external data. The
//! loader never searches the current directory or executes external programs.

use anyhow::{bail, ensure, Context, Result};
use std::fmt::Write;
use std::path::Path;
use std::sync::OnceLock;

const SOURCE: &str = "BEHEMOTH_MRCC_BASIS";
pub(super) const DUAL: [&str; 2] = ["cc-pvtz-ri-jk-dual_mrcc", "cc-pvqz-ri-jk-dual_mrcc"];
const EXTRA: [&str; 4] = [
    "aug-cc-pwcvdz-ri_mrcc",
    "aug-cc-pwcvtz-ri_mrcc",
    "aug-cc-pwcvqz-ri_mrcc",
    "aug-cc-pwcv5z-ri_mrcc",
];
const EXTRA_ELEMENTS: [&str; 3] = ["Li", "Na", "Mg"];

pub(super) fn missing_element(name: &str, element: &str) -> Option<String> {
    if EXTRA.iter().any(|key| key.eq_ignore_ascii_case(name))
        && EXTRA_ELEMENTS
            .iter()
            .any(|sym| sym.eq_ignore_ascii_case(element))
    {
        Some(format!(
            "{element} requires the additional local records. Set {SOURCE} to a complete MRCC BASIS directory"
        ))
    } else {
        None
    }
}

/// Resolve a named profile once per process. For the weighted core-valence
/// fits only the missing Li, Na and Mg records come from the user's library.
/// The two dual fits have no equivalent in the bundled orbital/RI catalogue.
pub(super) fn resolve(name: &str, bundled: Option<&'static str>) -> Result<Option<&'static str>> {
    let Some(i) = DUAL.iter().chain(EXTRA.iter()).position(|&n| n == name) else {
        return Ok(bundled);
    };
    static FITS: [OnceLock<Result<Option<String>, String>>; DUAL.len() + EXTRA.len()] =
        [const { OnceLock::new() }; DUAL.len() + EXTRA.len()];
    let fit = FITS[i].get_or_init(|| {
        let Some(dir) = std::env::var_os(SOURCE).filter(|v| !v.is_empty()) else {
            return Ok(None);
        };
        load(Path::new(&dir), name, bundled)
            .map(Some)
            .map_err(|e| format!("{e:#}"))
    });
    match fit {
        Ok(Some(text)) => Ok(Some(text)),
        Ok(None) if bundled.is_none() => {
            bail!("'{name}' requires a local fit. Set {SOURCE} to your MRCC BASIS directory")
        }
        Ok(None) => Ok(bundled),
        // An unavailable local extension must never invalidate a complete
        // embedded record for another element. Coverage is checked at the
        // molecular boundary and a missing record remains a hard error.
        Err(_) if bundled.is_some() => Ok(bundled),
        Err(e) => bail!("could not read '{name}' from {SOURCE} — {e}"),
    }
}

/// Keep each record complete. If an explicitly configured library is
/// missing a requested contraction, do not silently substitute another fit.
fn load(dir: &Path, name: &str, bundled: Option<&str>) -> Result<String> {
    let (mut text, atoms): (String, &[&str]) = if let Some(base) = bundled {
        (
            base.trim_end()
                .strip_suffix("$end")
                .context("missing auxiliary terminator")?
                .into(),
            &EXTRA_ELEMENTS,
        )
    } else {
        (
            "$aux_basis\n".into(),
            &["H", "C", "N", "O", "F", "P", "S", "Cl"],
        )
    };
    let key = name
        .strip_suffix("_mrcc")
        .context("invalid local profile")?;
    for symbol in atoms {
        let path = dir.join(symbol);
        let bytes =
            std::fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
        let source = String::from_utf8_lossy(&bytes);
        let marker = format!("{symbol}:{key}");
        let mut lines = source.lines();
        lines
            .find(|l| l.trim().eq_ignore_ascii_case(&marker))
            .with_context(|| format!("missing {marker}"))?;
        lines.next().context("missing basis description")?;
        let prefix = format!("{symbol}:");
        let record = lines
            .take_while(|line| !line.trim_start().starts_with(&prefix))
            .collect::<Vec<_>>()
            .join(" ");
        text.push_str(
            &element_block(symbol, &record).with_context(|| format!("invalid {marker}"))?,
        );
    }
    text.push_str("$end\n");
    Ok(text)
}

/// Parse a general contraction. Exponents are in inverse bohr squared.
/// Coefficients in each angular block run over contractions fastest. Emit
/// one shell per column, retaining even very small nonzero coefficients.
fn element_block(symbol: &str, body: &str) -> Result<String> {
    let mut t = body.split_whitespace();
    let mut size = || {
        t.next()
            .context("missing shell size")?
            .parse::<usize>()
            .context("invalid shell size")
    };
    let n = size()?;
    ensure!((1..=7).contains(&n), "expected 1 to 7 angular blocks");
    let mut sizes = || (0..n).map(|_| size()).collect::<Result<Vec<_>>>();
    let angular = sizes()?;
    let contractions = sizes()?;
    let primitives = sizes()?;
    let mut value = || -> Result<f64> {
        let x = t
            .next()
            .context("short contraction")?
            .replace(['D', 'd'], "E")
            .parse::<f64>()?;
        ensure!(x.is_finite(), "non-finite basis value");
        Ok(x)
    };
    let mut out = format!("{symbol}     0\n");
    for i in 0..n {
        let l = *b"SPDFGHI"
            .get(angular[i])
            .context("angular momentum above i")? as char;
        let (np, nc) = (primitives[i], contractions[i]);
        ensure!(
            (1..=1024).contains(&np) && (1..=1024).contains(&nc),
            "invalid contraction dimensions"
        );
        let exps = (0..np).map(|_| value()).collect::<Result<Vec<_>>>()?;
        ensure!(exps.iter().all(|&x| x > 0.), "exponents must be positive");
        let coefficients = (0..np * nc).map(|_| value()).collect::<Result<Vec<_>>>()?;
        for c in 0..nc {
            let column = coefficients[c..].iter().step_by(nc);
            let count = column.clone().filter(|&&b| b != 0.).count();
            ensure!(count > 0, "empty shell");
            writeln!(out, "{l}   {count}   1.00")?;
            for (&z, &b) in exps.iter().zip(column) {
                if b != 0. {
                    writeln!(out, "  {z:24.12}  {b:20.12}")?;
                }
            }
        }
    }
    ensure!(t.next().is_none(), "unexpected data after contraction");
    out.push_str("****\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contracted_columns_and_malformed_local_records() {
        let block = element_block("H", "1 0 2 2 2.0 0.3 1 0 1D-10 1").unwrap();
        let data = format!("$aux_basis\n{block}$end");
        let shells =
            crate::utils::read_basis::parse_qchem_basis(&data, "test", "aux_basis", "H").unwrap();
        assert_eq!(shells.len(), 2);
        assert_eq!(shells[0].coefficients, vec![1., 1e-10]);
        assert_eq!(shells[1].exponents, vec![0.3]);
        for bad in [
            "1 0 1 1 1",
            "1 7 1 1 1 1",
            "1 0 1 1 -1 1",
            "1 0 1 1 1 0",
            "1 0 1 1 NaN 1",
        ] {
            assert!(element_block("H", bad).is_err());
        }
    }
}
