//! Translate additional method tokens to the same options used on
//! the command line. ACn produces AC1n in the same recurrence. ffAC0
//! evaluates the full AC0 and its particle-particle replacement together.
use anyhow::{bail, ensure, Result};

use super::input::push_cli_value;

/// The CLI flags of the method `task`, or `None` when `task` is not a
/// method (a job, a functional, a backend). Fails on a malformed bracket or
/// an ambiguous name.
pub(super) fn method_task_arguments(task: &str) -> Result<Option<Vec<String>>> {
    let normalized = task.to_ascii_lowercase().replace(['-', '_'], "");
    let mut flags = Vec::new();
    // CASSCF[auto] or CASSCF[auto,10e,10o]: OO-pCCD chooses the space,
    // never above the limit (default 12e,12o).
    if normalized.starts_with("casscf[auto") && normalized.ends_with(']') {
        flags.push("--casscf".to_string());
        flags.push("--energy".to_string());
        flags.push("--casscf-auto".to_string());
        let inside = &task[task.find('[').expect("bracket") + 1..task.len() - 1];
        let limit = inside.trim()[4..].trim().trim_start_matches(',').trim();
        if !limit.is_empty() {
            let (electrons, orbitals) = super::casscf::parse_bracket(&format!("CASSCF[{limit}]"))?
                .ok_or_else(|| anyhow::anyhow!("invalid CASSCF[auto,...] limit in `{task}`; use CASSCF[auto,10e,10o]"))?;
            push_cli_value(&mut flags, "--casscf-auto-max-electrons", &electrons.to_string());
            push_cli_value(&mut flags, "--casscf-auto-max-orbitals", &orbitals.to_string());
        }
        return Ok(Some(flags));
    }
    if let Some((electrons, orbitals)) = super::casscf::parse_bracket(task)? {
        flags.push("--casscf".to_string());
        flags.push("--energy".to_string());
        push_cli_value(&mut flags, "--casscf-electrons", &electrons.to_string());
        push_cli_value(&mut flags, "--casscf-orbitals", &orbitals.to_string());
        return Ok(Some(flags));
    }
    if normalized.starts_with("casci[") && normalized.ends_with(']') {
        let (electrons, orbitals) = parse_bracket_casci(task)?;
        flags.push("--casci".to_string());
        flags.push("--energy".to_string());
        push_cli_value(&mut flags, "--casci-electrons", &electrons.to_string());
        push_cli_value(&mut flags, "--casci-orbitals", &orbitals.to_string());
        return Ok(Some(flags));
    }
    match normalized.as_str() {
        "casci" => {
            flags.push("--casci".to_string());
            flags.push("--energy".to_string());
        }
        "casscf" | "mcscf" => {
            flags.push("--casscf".to_string());
            flags.push("--energy".to_string());
        }
        "nevpt2" | "scnevpt2" => flags.push("--nevpt2".to_string()),
        "ac0" => flags.push("--ac0".to_string()),
        "acn" | "ac1n" => flags.push("--acn".to_string()),
        "ffac0" | "ffac" => flags.push("--ffac0".to_string()),
        "gw" | "g0w0" => flags.push("--gw".to_string()),
        "bse" | "bseg0w0" => flags.push("--bse".to_string()),
        "bsetda" | "bse_tda" => flags.push("--bse-tda".to_string()),
        "bsefull" | "bse_full" | "fullbse" => flags.push("--bse-full".to_string()),
        // Same outer-solver convention as BSE. The KS dielectric always
        // uses full direct RPA, independent of the selected outer solver.
        "cbse" => flags.push("--cbse".to_string()),
        "cbsetda" => flags.push("--cbse-tda".to_string()),
        "cbsefull" => flags.push("--cbse-full".to_string()),
        // Static exchange in the particle-hole response. Keep distinct
        // labels for the energy, its ACFD route, and vertical spectra.
        "phrpax" | "phrpaxplasmon" => flags.push("--phrpax-plasmon".to_string()),
        "phrpaxacfd" => flags.push("--phrpax-acfd".to_string()),
        "phrpaxspectrum" | "phrpaxexcitations" => flags.push("--phrpax-spectrum".to_string()),
        "phrpaxtda" => flags.push("--phrpax-tda".to_string()),
        "galmigphrpax" | "galmigg0wx" | "gmphrpax" => flags.push("--galmig-phrpax".to_string()),
        "rpax" | "rpaxacfd" | "rpaxplasmon" | "rpaxspectrum" | "rpaxtda" | "galmigrpax" => {
            bail!("Use the explicit particle-hole names phRPAx, phRPAx-ACFD, phRPAx-spectrum, phRPAx-TDA or GalMig-phRPAx")
        }
        "drpaspectrum" | "rpaspectrum" | "rpaexcitations" => {
            flags.push("--drpa-spectrum".to_string())
        }
        "rpatda" | "drpatda" => flags.push("--rpa-tda".to_string()),
        "drpaplasmon" | "rpaplasmon" | "drpa" => {
            flags.push("--drpa-plasmon".to_string())
        }
        "drpaacfd" | "rpaacfd" | "acfd" => flags.push("--drpa-acfd".to_string()),
        "drparingseries" | "drparing" | "ringseries" => flags.push("--drpa-ring-series".to_string()),
        "galmigg0wc" | "galmig" | "gm" => flags.push("--galmig-g0wc".to_string()),
        "evgw" => flags.push("--evgw".to_string()),
        "qsgw" => flags.push("--qsgw".to_string()),
        "evgw0" => flags.push("--evgw0".to_string()),
        // APSG here is the xTB-based Rossolov/frozen-geminal correction
        // (`frozen_apsg_correction_from_xtb`), not an ab-initio APSG, so
        // the name says so. The bare spelling stays accepted because
        // nothing else in Behemoth is called `apsg` -- there is no
        // ambiguity to protect against, only a name that was not
        // self-describing.
        "xtbapsg" | "apsg" => flags.push("--apsg".to_string()),
        // Excited states by linear response: the exact engine (TDDFT, its TDA,
        // spin-flip TDA; settings in @tddft), the simplified one (sTDA,
        // sTD-DFT; @stda) and xTB's TDA. Emission and MECI stay jobs.
        "tddft" | "tdhf" => flags.push("--tddft".to_string()),
        "tddfttda" | "tdaexact" | "cis" => flags.push("--tddft-tda".to_string()),
        "spinflip" | "sf" | "sftda" => flags.push("--spin-flip".to_string()),
        "stda" => flags.push("--stda".to_string()),
        "stddft" | "simplifiedtddft" => flags.push("--stddft".to_string()),
        "xtbtda" => flags.push("--tda".to_string()),
        // As with `rpa`, a bare `tda` names three different things: the xTB
        // Tamm-Dancoff spectrum, the ab-initio one, and the Tamm-Dancoff
        // screening of a GW calculation.
        "tda" => bail!(
            "`tda` is ambiguous. Use `xtb-tda` for the xTB Tamm-Dancoff excitation spectrum, \
             or `TDDFT-TDA` for the ab-initio Tamm-Dancoff response; the Tamm-Dancoff \
             screening of a GW calculation is `screening = tda` in @gw, not a method"
        ),
        "xtbrpa" => flags.push("--rpa".to_string()),
        // `rpa` on its own is ambiguous now that there are two unrelated
        // methods with a claim to the name: the xTB particle-hole response
        // and the ab-initio direct-RPA ground-state energy. Refusing it
        // with both alternatives named is better than silently picking
        // one, which is what a bare alias would do.
        "rpa" => bail!(
            "`rpa` is ambiguous. Use `xtb-rpa` for the xTB particle-hole RPA \
             excitation spectrum, or `dRPA-plasmon` / `dRPA-ACFD` for the ab-initio \
             direct-RPA ground-state total energy"
        ),
        _ => return Ok(None),
    }
    Ok(Some(flags))
}


/// Splits a `todo` or `method` line at commas and white space outside
/// brackets, so `CASSCF[4e, 4o]` stays one task.
pub(super) fn split_task_list(text: &str, field: &str) -> Result<Vec<String>> {
    let mut tasks = Vec::new();
    let mut current = String::new();
    let mut bracket_depth = 0usize;
    for character in text.chars() {
        match character {
            '[' => {
                bracket_depth += 1;
                ensure!(
                    bracket_depth == 1,
                    "nested brackets are not valid in `{field}`"
                );
                current.push(character);
            }
            ']' => {
                ensure!(bracket_depth == 1, "unmatched `]` in `{field}`");
                bracket_depth = 0;
                current.push(character);
            }
            ',' if bracket_depth == 0 => {
                if !current.trim().is_empty() {
                    tasks.push(current.trim().to_string());
                }
                current.clear();
            }
            character if character.is_whitespace() && bracket_depth == 0 => {
                if !current.trim().is_empty() {
                    tasks.push(current.trim().to_string());
                }
                current.clear();
            }
            _ => current.push(character),
        }
    }
    ensure!(bracket_depth == 0, "unterminated `[` in `{field}`");
    if !current.trim().is_empty() {
        tasks.push(current.trim().to_string());
    }
    Ok(tasks)
}

pub(super) fn parse_bracket_casci(task: &str) -> Result<(usize, usize)> {
    let start = task
        .find('[')
        .ok_or_else(|| anyhow::anyhow!("invalid bracketed CASCI task `{task}`"))?;
    let end = task
        .rfind(']')
        .ok_or_else(|| anyhow::anyhow!("invalid bracketed CASCI task `{task}`"))?;
    ensure!(
        task[..start].trim().eq_ignore_ascii_case("casci") && end == task.len() - 1,
        "invalid bracketed CASCI task `{task}`; use CASCI[Ne,Mo]"
    );
    let fields = task[start + 1..end]
        .split(',')
        .map(str::trim)
        .collect::<Vec<_>>();
    ensure!(
        fields.len() == 2,
        "invalid bracketed CASCI task `{task}`; use CASCI[4e,6o]"
    );
    let parse_labeled = |field: &str, suffix: &str, label: &str| -> Result<usize> {
        let normalized = field.to_ascii_lowercase();
        let number = normalized
            .strip_suffix(suffix)
            .ok_or_else(|| anyhow::anyhow!("CASCI {label} field `{field}` must end in `{suffix}`"))?
            .trim()
            .parse::<usize>()?;
        ensure!(number > 0, "CASCI {label} count must be positive");
        Ok(number)
    };
    let electrons = parse_labeled(fields[0], "e", "electron")?;
    let orbital_field = fields[1].to_ascii_lowercase();
    let orbital_number = orbital_field
        .strip_suffix("or")
        .or_else(|| orbital_field.strip_suffix('o'))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "CASCI orbital field `{}` must end in `o` (or the alias `or`)",
                fields[1]
            )
        })?;
    let orbitals = orbital_number.trim().parse::<usize>()?;
    ensure!(orbitals > 0, "CASCI orbital count must be positive");
    ensure!(
        electrons <= 2 * orbitals,
        "CAS({electrons}e,{orbitals}o) contains more electrons than spin orbitals"
    );
    Ok((electrons, orbitals))
}
