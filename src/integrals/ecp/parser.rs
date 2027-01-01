//! Read the Gaussian/Q-Chem scalar ECP sections shipped with orbital bases.
use super::{Ecp, EcpTerm};
use anyhow::{bail, ensure, Context, Result};

/// Load an atom's matching ECP from the same file as its orbital basis.
/// Missing ECP sections or elements indicate an all-electron basis entry.
/// Malformed/unsupported ECPs return errors instead of losing the operator.
pub fn read_ecp_for_element(path: &str, element: &str) -> Result<Option<Ecp>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading ECP data in {path}"))?;
    parse_ecp_for_element(&text, element).with_context(|| format!("ECP for {element} in {path}"))
}

/// Parse local and nonlocal channels, retaining file radial-power conventions.
///
/// A header `AU-ECP 3 60` means local f channel, nonlocal s/p/d differences,
/// and 60 removed electrons. Every radial row is `n alpha coefficient`, with
/// potential r^(n-2). SO columns, invalid exponents and incomplete channels
/// are rejected. Only the requested element is interpreted.
pub fn parse_ecp_for_element(text: &str, element: &str) -> Result<Option<Ecp>> {
    let lines: Vec<_> = text
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('!') && !s.starts_with('#'))
        .collect();
    let Some(start) = lines.iter().position(|s| s.eq_ignore_ascii_case("$ecp")) else {
        return Ok(None);
    };
    let end = lines[start + 1..]
        .iter()
        .position(|s| s.eq_ignore_ascii_case("$end"))
        .map_or(lines.len(), |i| start + 1 + i);
    let Some(position) = (start + 1..end).find(|&i| {
        let fields: Vec<_> = lines[i].split_whitespace().collect();
        fields.len() == 2 && fields[0].eq_ignore_ascii_case(element) && fields[1] == "0"
    }) else {
        return Ok(None);
    };
    let mut cursor = position + 1;
    let header: Vec<_> = lines
        .get(cursor)
        .context("missing ECP header")?
        .split_whitespace()
        .collect();
    ensure!(
        header.len() == 3,
        "expected ECP name, local angular momentum, core electron count"
    );
    let local: u8 = header[1]
        .parse()
        .context("invalid ECP local angular momentum")?;
    let core: u8 = header[2]
        .parse()
        .context("invalid ECP core-electron count")?;
    ensure!(
        local <= 8 && core > 0 && core % 2 == 0,
        "unsupported ECP angular momentum or core-electron count"
    );
    let mut result = Ecp {
        name: header[0].to_owned(),
        core_electrons: core,
        local_angular: local,
        terms: Vec::new(),
    };
    cursor += 1;
    let letters = b"spdfghikl";
    for angular in std::iter::once(local).chain(0..local) {
        let expected = if angular == local {
            format!("{} potential", letters[local as usize] as char)
        } else {
            format!(
                "{}-{} potential",
                letters[angular as usize] as char, letters[local as usize] as char
            )
        };
        let label = lines.get(cursor).context("missing ECP angular channel")?;
        ensure!(
            label
                .to_ascii_lowercase()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                == expected,
            "expected `{expected}`, got `{label}` (only scalar semilocal ECPs are supported)"
        );
        cursor += 1;
        let count: usize = lines
            .get(cursor)
            .context("missing ECP primitive count")?
            .parse()
            .context("invalid ECP primitive count")?;
        ensure!(
            count > 0 && count <= 10000,
            "invalid ECP primitive count {count}"
        );
        cursor += 1;
        for _ in 0..count {
            let values: Vec<_> = lines
                .get(cursor)
                .context("truncated ECP channel")?
                .split_whitespace()
                .collect();
            ensure!(
                values.len() == 3,
                "expected three scalar ECP columns; spin-orbit terms are unsupported"
            );
            let power: i32 = values[0].parse().context("invalid ECP radial power")?;
            let exponent: f64 = values[1]
                .replace(['D', 'd'], "E")
                .parse()
                .context("invalid ECP exponent")?;
            let coefficient: f64 = values[2]
                .replace(['D', 'd'], "E")
                .parse()
                .context("invalid ECP coefficient")?;
            ensure!(
                (0..=4).contains(&power)
                    && exponent.is_finite()
                    && exponent > 0.0
                    && coefficient.is_finite(),
                "ECP terms require n=0..4, positive finite exponent and finite coefficient"
            );
            result.terms.push(EcpTerm {
                power,
                angular: angular as i32,
                exponent,
                coefficient,
            });
            cursor += 1;
        }
    }
    if cursor < end && lines[cursor] != "****" && !lines[cursor].eq_ignore_ascii_case("$end") {
        bail!(
            "unexpected data after scalar ECP channels: {}",
            lines[cursor]
        );
    }
    Ok(Some(result))
}
