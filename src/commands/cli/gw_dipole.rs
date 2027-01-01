//! Ground-state BSE properties share the spectrum, including its GW reference.
//! No finite fields, nuclear derivatives, broadened spectra or extra GW cycles.

use super::{Cli, MethodChoice};
use anyhow::{ensure, Context, Result};
use behemoth::correlation::bse::BseDipoleResponse;

/// All fields default off. Either a list or C6 also requests the zero point.
#[derive(Clone, Debug, Default)]
pub(super) struct ResponseRequest {
    pub static_alpha: bool,
    pub imaginary_frequencies: Vec<f64>,
    pub c6: bool,
}

impl ResponseRequest {
    /// A property switch must never implicitly turn on a GW method.
    pub fn requested(&self) -> bool {
        self.static_alpha || self.c6 || !self.imaginary_frequencies.is_empty()
    }

    /// Parse u, not iu, in atomic units. Accept normal input-file lists as
    /// well as a single comma-separated CLI argument. Keep the requested
    /// order, reporting zero only once as the first row.
    pub fn set_grid(&mut self, value: &str) -> Result<()> {
        let value = value.trim();
        let body = if value.starts_with('[') || value.ends_with(']') {
            value
                .strip_prefix('[')
                .and_then(|v| v.strip_suffix(']'))
                .context("unmatched brackets in BSE imaginary_frequencies")?
        } else {
            value
        };
        let mut frequencies = Vec::new();
        for token in body
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
        {
            let u = token
                .parse::<f64>()
                .with_context(|| format!("invalid BSE imaginary frequency {token}"))?;
            ensure!(
                u.is_finite() && u >= 0.0,
                "BSE imaginary_frequencies must be finite and nonnegative in hartree"
            );
            if u > 0.0 {
                frequencies.push(u);
            }
        }
        ensure!(
            body.chars().any(|c| c != ',' && !c.is_whitespace()),
            "empty BSE imaginary_frequencies"
        );
        self.static_alpha = true;
        self.imaginary_frequencies = frequencies;
        Ok(())
    }

    /// Require ordinary static vertical BSE. A corrected energy without a
    /// consistent pole residue is insufficient to reconstruct the response.
    pub fn validate(&self, cli: &Cli) -> Result<()> {
        if !self.requested() {
            return Ok(());
        }
        let gw = &cli.gw;
        ensure!(gw.bse && !gw.cbse
            && !gw.bse_dynamical && !gw.evgw_frozen_screening && !gw.contour && !gw.cholesky
            && !(gw.evgw && gw.qsgw),
            "polarizability and C6 require ordinary static BSE-full or BSE-TDA on spectral G0W0, evGW or qsGW");
        ensure!(
            matches!(
                cli.method,
                MethodChoice::Hf | MethodChoice::Rks | MethodChoice::Uhf | MethodChoice::Uks
            ),
            "BSE dipole response requires RHF, RKS, UHF or UKS"
        );
        ensure!(gw.bse_singlet,
            "a triplet-only BSE spectrum has no ground-state electric response. Request singlet or both");
        ensure!(
            !cli.needs_analytic_gradient()
                && !cli.hessian
                && !cli.freq
                && !cli.emission
                && !cli.opt_meci
                && !cli.scan
                && cli.moldyn.is_none(),
            "BSE ground-state dipole properties require a single fixed-geometry energy calculation"
        );
        Ok(())
    }

    /// Build the compact spectrum lazily so unrequested properties do not
    /// allocate or invalidate a conventional low-root or triplet calculation.
    /// The qsGW iteration record belongs to the caller, outside BseResult.
    pub fn report(
        &self,
        scf_converged: bool,
        qs_converged: Option<bool>,
        build: impl FnOnce() -> Result<BseDipoleResponse>,
    ) -> Result<()> {
        if !self.requested() {
            return Ok(());
        }
        ensure!(
            scf_converged,
            "BSE dipole response requires a converged SCF reference"
        );
        ensure!(
            qs_converged != Some(false),
            "BSE dipole response requires converged qsGW orbitals"
        );
        let response = build()?;
        println!();
        println!("  Ground-state BSE electronic dipole response at fixed nuclei");
        println!(
            "  All {} active charge poles used, independent of printed roots",
            response.pole_count()
        );
        println!(
            "  Sum of oscillator strengths = {:.10} (length gauge, unscaled)",
            response.oscillator_strength_sum()
        );
        println!("  alpha(iu) in a0^3, u in Eh. The first row is the static tensor.");
        println!(
            "  {:>16} {:>17} {:>17} {:>17} {:>17} {:>17} {:>17} {:>17}",
            "u", "xx", "yy", "zz", "xy", "xz", "yz", "isotropic"
        );
        for u in std::iter::once(0.0).chain(self.imaginary_frequencies.iter().copied()) {
            let a = response.polarizability(u)?;
            let mean = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
            crate::advanced::records::collect(|out| {
                let rows = out.entry("polarizabilities").or_insert_with(|| serde_json::json!([]));
                if let Some(rows) = rows.as_array_mut() {
                    rows.push(serde_json::json!({
                        "imaginary_frequency_hartree": u, "tensor_au": a, "isotropic_au": mean
                    }));
                }
            });
            println!("  {:>16.9e} {:>17.10e} {:>17.10e} {:>17.10e} {:>17.10e} {:>17.10e} {:>17.10e} {:>17.10e}",
                u, a[0][0], a[1][1], a[2][2], a[0][1], a[0][2], a[1][2], mean);
        }
        if self.c6 {
            let c6 = response.c6_with(&response)?;
            crate::advanced::records::collect(|out| {
                out.insert("c6_au".into(), serde_json::json!(c6));
            });
            println!("  Isotropic C6(A,A) = {c6:.10} Eh a0^6");
            println!(
                "  Two identical monomers. Exact Casimir-Polder integral of the active BSE poles."
            );
        }
        println!();
        Ok(())
    }
}
