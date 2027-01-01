//! Numerical regression against fixed, molecular reference results.
//! The long suites run on request, even without the original executable.
//! See docs/validation.md for geometries, units, tolerances and provenance.

use anyhow::{ensure, Context, Result};
use behemoth::engine::Calculation;
use serde::Deserialize;
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    name: String,
    input: Vec<String>,
    energy: f64,
    energy_decimals: Option<u32>,
    gradient: Option<Vec<f64>>,
    hessian: Option<Vec<f64>>,
    frequencies: Option<Vec<f64>>,
    ir: Option<Vec<f64>>,
    gibbs: Option<f64>,
    states: Option<Vec<[f64; 2]>>,
}

fn compare(name: &str, values: &[f64], expected: &[f64], tolerance: f64) -> Result<()> {
    ensure!(
        !expected.is_empty() && expected.len() == values.len(),
        "{name} size {}, expected {}",
        values.len(),
        expected.len()
    );
    for (i, (&x, &y)) in values.iter().zip(expected).enumerate() {
        ensure!(
            x.is_finite() && y.is_finite() && (x - y).abs() <= tolerance,
            "{name}[{i}] {x:.12e}, expected {y:.12e} within {tolerance:e}"
        );
    }
    Ok(())
}

impl Reference {
    fn verify(&self) -> Result<()> {
        let mut input = self.input.join("\n");
        input.push('\n');
        let job = Calculation::from_text(&input, "molecular.inp")?;
        let r = job.run()?;
        // A numerically small difference could hide a request routed to
        // the wrong integral backend. Test the reference and the perturbative
        // fits separately for both spin catalogues and the NoRIJK controls.
        if self.name.starts_with("rks") || self.name.starts_with("uks") {
            let conventional = self
                .input
                .first()
                .is_some_and(|line| line.contains("NoRIJK"));
            ensure!(r.jk_basis.is_some() != conventional, "SCF fitting route");
            ensure!(
                r.correlation_basis.is_some()
                    == matches!(job.method, behemoth::engine::Method::DoubleHybrid(_)),
                "PT2 fitting route"
            );
        }
        // The lowest precision total in the reference output is xTB
        // thermochemistry, printed to six decimal places in hartree.
        let tol = if self.energy_decimals == Some(6) {
            5.1e-7
        } else {
            1e-8
        };
        compare("total energy", &[r.energy_hartree], &[self.energy], tol)?;
        if let Some(expected) = &self.gradient {
            let g = r
                .gradient_hartree_per_bohr
                .as_deref()
                .context("missing gradient")?;
            compare("gradient", g.as_flattened(), expected, 1e-7)?;
        }
        if let Some(expected) = &self.hessian {
            let h = r.hessian_hartree_per_bohr2.context("missing Hessian")?;
            let dim = 3 * r.geometry.symbols.len();
            ensure!(
                h.len() == dim && h.iter().all(|row| row.len() == dim),
                "Hessian shape"
            );
            let numerical = job.control.numerical_hessian
                || matches!(job.method, behemoth::engine::Method::Gfn1Xtb);
            let route = if numerical { "numerical" } else { "analytical" };
            ensure!(
                r.hessian_kind.as_deref() == Some(route),
                "expected {route} Hessian"
            );
            let flat = h.into_iter().flatten().collect::<Vec<_>>();
            compare("Cartesian Hessian", &flat, expected, 1e-7)?;
        }
        if let Some(expected) = &self.frequencies {
            let v = r.vibrations.context("missing vibration data")?;
            compare("frequency", &v.frequencies_cm1, expected, 0.01)?;
            compare(
                "IR intensity",
                v.ir_intensities_km_mol.as_deref().context("missing IR")?,
                self.ir.as_deref().context("missing IR reference")?,
                0.001,
            )?;
            let g = v
                .thermochemistry
                .context("missing thermochemistry")?
                .gibbs_correction_hartree;
            compare(
                "Gibbs correction",
                &[g],
                &[self.gibbs.context("missing Gibbs reference")?],
                1e-6,
            )?;
        }
        if let Some(states) = &self.states {
            ensure!(
                r.excitations.len() == states.len() && !states.is_empty(),
                "root count"
            );
            for (s, e) in r.excitations.iter().zip(states) {
                compare(
                    "excitation energy and oscillator strength",
                    &[s.energy_ev, s.oscillator_strength],
                    e,
                    1e-6,
                )
                .with_context(|| format!("root {}", s.root))?;
            }
        }
        Ok(())
    }
}

fn run_suite(data: &str, count: usize) -> Result<()> {
    let rows: Vec<Reference> = serde_json::from_str(data)?;
    ensure!(rows.len() == count, "expected {count} reference cases");
    let mut names = BTreeSet::new();
    let mut failures = Vec::new();
    for row in &rows {
        ensure!(names.insert(&row.name), "duplicate case {}", row.name);
        if let Err(e) = row.verify() {
            failures.push(format!("{}  {e:#}", row.name));
        }
    }
    ensure!(
        failures.is_empty(),
        "{} failures\n{}",
        failures.len(),
        failures.join("\n")
    );
    Ok(())
}

#[test]
fn molecular_reference_methods() -> Result<()> {
    run_suite(include_str!("../validation/molecular/core.json"), 82)
}

#[test]
#[cfg(feature = "libxc")]
#[ignore = "all closed-shell energy, gradient, and frequency jobs"]
fn closed_shell_catalogue() -> Result<()> {
    run_suite(include_str!("../validation/molecular/rks.json"), 399)
}

#[test]
#[cfg(feature = "libxc")]
#[ignore = "all open-shell energy, gradient, and frequency jobs"]
fn open_shell_catalogue() -> Result<()> {
    run_suite(include_str!("../validation/molecular/uks.json"), 399)
}

#[test]
#[cfg(feature = "libxc")]
#[ignore = "vertical spectra and selected-state forces"]
fn electronic_response() -> Result<()> {
    run_suite(include_str!("../validation/molecular/response.json"), 108)
}

#[test]
#[cfg(feature = "libxc")]
#[ignore = "solvation, dispersion, direct SCF and gradient differences"]
fn additional_models() -> Result<()> {
    run_suite(include_str!("../validation/molecular/extras.json"), 44)
}

#[test]
#[cfg(feature = "libxc")]
#[ignore = "closed-shell derivatives with conventional Coulomb and exchange"]
fn closed_shell_conventional() -> Result<()> {
    run_suite(
        include_str!("../validation/molecular/rks_conventional.json"),
        266,
    )
}

#[test]
#[cfg(feature = "libxc")]
#[ignore = "open-shell derivatives with conventional Coulomb and exchange"]
fn open_shell_conventional() -> Result<()> {
    run_suite(
        include_str!("../validation/molecular/uks_conventional.json"),
        224,
    )
}

/// Catch newly listed names that have only been tested for syntactic validity.
/// A method in the menu should have actual results for each spin treatment.
#[test]
#[cfg(feature = "libxc")]
fn every_listed_functional_has_molecular_targets() -> Result<()> {
    for data in [
        include_str!("../validation/molecular/rks.json"),
        include_str!("../validation/molecular/uks.json"),
    ] {
        let cases: Vec<Reference> = serde_json::from_str(data)?;
        for name in behemoth::engine::Method::common_functionals() {
            let targets = cases
                .iter()
                .filter(|row| {
                    row.input
                        .first()
                        .and_then(|line| line.split_whitespace().nth(3))
                        .is_some_and(|functional| functional.eq_ignore_ascii_case(name))
                })
                .collect::<Vec<_>>();
            ensure!(
                targets.len() == 3
                    && targets
                        .iter()
                        .any(|r| r.gradient.is_none() && r.hessian.is_none())
                    && targets.iter().any(|r| r.gradient.is_some())
                    && targets
                        .iter()
                        .any(|r| r.hessian.is_some() && r.frequencies.is_some()),
                "missing molecular reference for {name}"
            );
        }
    }
    Ok(())
}

/// Compare the lowest three roots or the selected first-state gradient
/// for the supported functional entries. The reference file records the
/// spin, response approximation and molecule used by each calculation.
#[test]
#[cfg(feature = "libxc")]
#[ignore = "functional survey of TDDFT and TDA singlet spectra"]
fn singlet_spectra() -> Result<()> {
    run_suite(
        include_str!("../validation/response/singlet_spectra.json"),
        212,
    )
}

/// Compare the lowest three roots or the selected first-state gradient
/// for the supported functional entries. The reference file records the
/// spin, response approximation and molecule used by each calculation.
#[test]
#[cfg(feature = "libxc")]
#[ignore = "functional survey of TDDFT and TDA triplet spectra"]
fn triplet_spectra() -> Result<()> {
    run_suite(
        include_str!("../validation/response/triplet_spectra.json"),
        212,
    )
}

/// Compare the lowest three roots or the selected first-state gradient
/// for the supported functional entries. The reference file records the
/// spin, response approximation and molecule used by each calculation.
#[test]
#[cfg(feature = "libxc")]
#[ignore = "functional survey of TDDFT and TDA radical spectra"]
fn radical_spectra() -> Result<()> {
    run_suite(
        include_str!("../validation/response/radical_spectra.json"),
        212,
    )
}

/// Compare the lowest three roots or the selected first-state gradient
/// for the supported functional entries. The reference file records the
/// spin, response approximation and molecule used by each calculation.
#[test]
#[cfg(feature = "libxc")]
#[ignore = "functional survey of TDDFT and TDA singlet gradients"]
fn singlet_gradients() -> Result<()> {
    run_suite(
        include_str!("../validation/response/singlet_gradients.json"),
        196,
    )
}

/// Compare the lowest three roots or the selected first-state gradient
/// for the supported functional entries. The reference file records the
/// spin, response approximation and molecule used by each calculation.
#[test]
#[cfg(feature = "libxc")]
#[ignore = "functional survey of TDDFT and TDA triplet gradients"]
fn triplet_gradients() -> Result<()> {
    run_suite(
        include_str!("../validation/response/triplet_gradients.json"),
        196,
    )
}

/// Compare the lowest three roots or the selected first-state gradient
/// for the supported functional entries. The reference file records the
/// spin, response approximation and molecule used by each calculation.
#[test]
#[cfg(feature = "libxc")]
#[ignore = "functional survey of TDDFT and TDA radical gradients"]
fn radical_gradients() -> Result<()> {
    run_suite(
        include_str!("../validation/response/radical_gradients.json"),
        196,
    )
}
