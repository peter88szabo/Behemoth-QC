//! End-to-end tests for the shared Boolean fitting controls.
//! Each job uses an isolated directory and a fresh reference. Equivalence
//! means the same Hamiltonian at identical geometry, basis and thresholds.

use anyhow::{ensure, Context, Result};
use std::process::Command;

fn run(tag: &str, body: &str, open: bool, success: bool) -> Result<String> {
    let path = std::env::temp_dir().join(format!("ri_switch_{}_{}", std::process::id(), tag));
    std::fs::create_dir(&path)?;
    // The asymmetric water geometry avoids an accidental degeneracy.
    let geometry = if tag == "dihydrogen" {
        "multi = 1\nxyz = [\n H 0 0 0\n H 0 0 0.79\n]"
    } else if open {
        "multi = 2\nxyz = [\n N 0 0 0\n H 0 0 1\n H 0 1 -0.3\n]"
    } else {
        "multi = 1\nxyz = [\n O 0 0 0\n H 0 0 1\n H 0 1 -0.3\n]"
    };
    let text =
        format!("nproc = 1\nmemory = 1200\nbasis = cc-pvdz\ncharge = 0\n{geometry}\n{body}\n");
    std::fs::write(path.join("fit.inp"), &text)?;
    let output = Command::new(env!("CARGO_BIN_EXE_behemoth"))
        .arg("fit.inp")
        .current_dir(&path)
        .output()?;
    std::fs::remove_dir_all(&path)?;
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    ensure!(
        output.status.success() == success,
        "{tag} failed:\n{text}\n{log}"
    );
    Ok(log)
}

/// Read the first signed electronic energy after a specific summary label.
/// CI uses the normal text output in both repositories.
fn total(log: &str, marker: &str) -> Result<f64> {
    log.lines()
        .rev()
        .filter_map(|line| line.split_once(marker))
        .flat_map(|(_, s)| s.split_whitespace())
        .filter_map(|s| s.parse::<f64>().ok())
        .find(|x| *x < -40.)
        .with_context(|| format!("no {marker} in\n{log}"))
}

#[test]
fn ri_aux_mp2_switches_are_independent() -> Result<()> {
    for (reference, open) in [("HF", false), ("UHF", true)] {
        for jk in [false, true] {
            for pair in [false, true] {
                let input=format!("method = {reference} MP2\n@scf\n  ri_aux = {jk}\nend\n@mp2\n  ri_aux = {pair}\nend");
                let previous = format!(
                    "method = {reference}{} {}MP2",
                    if jk { "-RIJK" } else { "" },
                    if pair { "RI-" } else { "" }
                );
                let marker = if pair && !open {
                    "RHF plus RI-MP2 energy"
                } else {
                    "MP2 total energy"
                };
                let a = run("mp2", &input, open, true)?;
                let b = run("mp2_reference", &previous, open, true)?;
                ensure!(
                    (total(&a, marker)? - total(&b, marker)?).abs() < 1e-10,
                    "{input}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn ri_aux_double_hybrid_matrix_and_default() -> Result<()> {
    for jk in [false, true] {
        let start = format!("method = RKS B2PLYP\n@scf\n  ri_aux = {jk}\nend");
        let default = run("dh_default", &start, false, true)?;
        for pair in [false, true] {
            let input = format!("{start}\n@double_hybrid\n  ri_aux = {pair}\nend");
            let previous = format!(
                "method = RKS B2PLYP{}\n@double_hybrid\n  aux = {}\nend",
                if jk { "" } else { " NoRIJK" },
                if pair { "auto" } else { "none" }
            );
            let a = run("dh", &input, false, true)?;
            let b = run("dh_reference", &previous, false, true)?;
            ensure!(
                (total(&a, "Double-hybrid total / Eh")? - total(&b, "Double-hybrid total / Eh")?)
                    .abs()
                    < 1e-10,
                "{input}"
            );
            if pair {
                ensure!(
                    (total(&a, "Double-hybrid total / Eh")?
                        - total(&default, "Double-hybrid total / Eh")?)
                    .abs()
                        < 1e-10,
                    "{input}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ri_aux_conflicts_are_diagnosed() -> Result<()> {
    for invalid in [
        "method = HF\nri_aux = false",
        "method = HF\n@pccd\n ri_aux = true\nend",
        "method = HF dRPA-ACFD\n@rpa\n ri_aux = false\nend",
        "method = HF dRPA-ring-series\n@rpa\n ri_aux = false\nend",
        "method = HF MP2\n@gw\n ri_aux = true\nend",
        "method = HF\n@scf\n  ri_aux = plain\nend",
        "method = HF-RIJK\n@scf\n  ri_aux = false\nend",
        "method = HF RI-MP2\n@mp2\n  ri_aux = false\nend",
        "method = HF MP2\n@ccsd\n  ri_aux = true\nend",
        "method = HF MP2\n@mp2\n ri_aux = yes\nend",
        "method = RKS B2PLYP\n@double_hybrid\n  ri_aux = false\n  ri_basis = cc-pvdz-rifit\nend",
        "method = HF G0W0 BSE\n@gw\n  ri_aux = false\nend\n@bse\n  aux = cc-pvdz-rifit\nend",
    ] {
        let log = run("invalid", invalid, false, false)?;
        ensure!(
            log.contains("ri_aux") || log.contains("fit") || log.contains("RI-JK"),
            "{log}"
        );
    }
    Ok(())
}

/// The four-centre CASSCF energy is independent of the following fit.
/// Conversely, disabling the second fit must not reuse RI factors from
/// the parent. H2 gives a small nonempty CAS and external orbital space.
#[test]
fn post_casscf_ri_choice_does_not_change_the_reference() -> Result<()> {
    for (block, method) in [("nevpt2", "NEVPT2"), ("ac", "AC0")] {
        for parent in [false, true] {
            for fit in [false, true] {
                let body = format!(
                    "method = HF CASSCF[2e,2o] {method}\n@casscf\n ri_aux = {parent}\nend\n@{block}\n ri_aux = {fit}\nend"
                );
                let log = run("dihydrogen", &body, false, true)?;
                ensure!(
                    log.contains("CASSCF integrals: RI factors") == parent,
                    "{log}"
                );
                let post = log.split("CASSCF integrals:").last().unwrap_or(&log);
                if block == "nevpt2" {
                    let result = post
                        .lines()
                        .find(|line| line.contains("SC-NEVPT2  root 0"))
                        .context("missing NEVPT2 factor provenance")?;
                    ensure!(
                        result.contains(if fit {
                            "RI factors"
                        } else {
                            "Cholesky vectors"
                        }),
                        "{result}"
                    );
                } else {
                    let result = post
                        .lines()
                        .find(|line| line.contains("AC integrals:"))
                        .context("missing AC factor provenance")?;
                    ensure!(
                        result.contains(if fit { "RI" } else { "Cholesky" }),
                        "{result}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// A fitted determinant and an unfitted correlation step are independent.
/// Compare the conventional limit with the independently requested tight
/// Cholesky route. In the restricted test only the latter factorises the ERIs.
/// The open-shell paths both use the same 1e-10 Eh diagonal threshold.
#[test]
fn ri_aux_ccsdt_respects_an_independent_fitted_reference() -> Result<()> {
    for (reference, open, label) in [
        ("HF", false, "Total CCSD(T) energy"),
        ("UHF", true, "Total UCCSD(T) energy"),
    ] {
        let input = format!("method = {reference} CCSD(T)\n@scf\n  ri_aux = true\nend\n@ccsd\n  ri_aux = false\nend");
        let control = format!(
            "method = {reference}-RIJK CD-CCSD(T)\n@ccsd\n  cholesky_threshold = 1e-10\nend"
        );
        let plain = run("coupled_cluster", &input, open, true)?;
        let cd = run("control_cholesky", &control, open, true)?;
        ensure!(
            plain.contains("RI-JK") && !plain.contains("RI integrals,"),
            "{plain}"
        );
        ensure!(
            (total(&plain, label)? - total(&cd, label)?).abs() < 2e-8,
            "{plain}\n{cd}"
        );
    }
    Ok(())
}
