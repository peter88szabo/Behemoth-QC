//! Resolve the orbital J/K approximation once per input, before any solve.
//!
//! The SCF, TD parent and their derivatives must use the same fitting domain.
//! RI for the perturbative doubles belongs to a different approximation. No
//! part of this module sets, clears or infers the correlation auxiliary basis.
//! In particular `NoRIJK` must not turn RI-MP2 or RI-CIS(D) off.

use super::{Cli, MethodChoice, ScfMixer, TwoElectronChoice};
use anyhow::{ensure, Result};
use std::io::{BufRead, BufReader};
use std::path::Path;
use behemoth::utils::read_basis::auxiliary_covers;

const UNIVERSAL: &str = "def2-universal-jkfit";

/// Prefer a matched Coulomb/exchange fit for the four unaugmented cc-pVnZ
/// families in the library. A -rifit set fits *correlation* and is not a
/// substitute for a JKFIT set. For mixed, augmented, custom and def2 orbital
/// bases use the universal fit. Keep one domain for all atoms, including
/// the ghost centres in a counterpoise calculation.
fn preferred_jk(name: &str) -> &'static str {
    let name = Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(name);
    match name.to_ascii_lowercase().as_str() {
        "cc-pvdz" => "cc-pvdz-ri-jk_mrcc",
        "cc-pvtz" => "cc-pvtz-ri-jk_mrcc",
        "cc-pvqz" => "cc-pvqz-ri-jk_mrcc",
        "cc-pv5z" => "cc-pv5z-ri-jk_mrcc",
        _ => UNIVERSAL,
    }
}

impl Cli {
    /// Resolve basis coverage for the ordinary command line. The primary XYZ
    /// reader owns geometry diagnostics. Do not require a geometry here for
    /// capability queries or for the two-endpoint interface.
    pub(super) fn resolve_cli_jk_basis(&mut self) -> Result<()> {
        let mut elements = Vec::new();
        if self.dft_reference() {
            if let Ok(file) = std::fs::File::open(&self.xyz_path) {
                let mut lines = BufReader::new(file).lines().map_while(Result::ok);
                let n = lines
                    .next()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                for line in lines.skip(1).take(n) {
                    if let Some(symbol) = line.split_whitespace().next() {
                        elements.push(symbol.to_owned());
                    }
                }
            }
        }
        self.resolve_fitting_bases(&elements)
    }

    /// The default targets molecular RKS, UKS and the high-spin ROKS engine.
    /// The separate low-spin multiplet solver has no fitted backend.
    fn dft_reference(&self) -> bool {
        matches!(
            self.method,
            MethodChoice::Rks | MethodChoice::Uks | MethodChoice::Roks
        )
    }

    /// Resolve the two independent fitting domains while geometry labels are
    /// available. Even a NoRIJK request can require correlation fitting.
    /// Preserve named overrides and historical non-DFT defaults. Automatic
    /// choices only fall back when a whole basis is unavailable, never after
    /// an SCF failure or part way through a geometry optimization.
    pub(super) fn resolve_fitting_bases(&mut self, elements: &[String]) -> Result<()> {
        use behemoth::correlation::double_hybrid::{resolve_pair_auxiliary, DoubleHybridMethod};
        if self
            .functional
            .as_deref()
            .and_then(DoubleHybridMethod::resolve)
            .is_some()
        {
            let bases = self
                .basis_by_atom
                .as_deref()
                .unwrap_or_else(|| self.basis.as_slice());
            let response = &mut self.double_hybrid_response;
            response.resolved_aux = resolve_pair_auxiliary(
                Some(response.aux.as_deref().unwrap_or("auto")),
                bases.iter().map(String::as_str),
                elements.iter().map(String::as_str),
            )?;
        }
        ensure!(
            !self.jk_basis.trim().is_empty(),
            "jk_basis requires auto or a basis name"
        );
        if !self.jk_basis.eq_ignore_ascii_case("auto") {
            return Ok(());
        }
        self.jk_basis = UNIVERSAL.into();
        if !self.dft_reference()
            || (self.explicit_two_electron && self.two_electron == TwoElectronChoice::Exact)
        {
            return Ok(());
        }
        let preferred = preferred_jk(self.basis.as_deref().unwrap_or_default());
        let homogeneous = self
            .basis_by_atom
            .as_deref()
            .unwrap_or_default()
            .iter()
            .all(|name| preferred_jk(name) == preferred);
        if homogeneous
            && preferred != UNIVERSAL
            && auxiliary_covers(preferred, elements.iter().map(String::as_str))
        {
            self.jk_basis = preferred.into();
        } else if !auxiliary_covers(UNIVERSAL, elements.iter().map(String::as_str))
            && !self.explicit_two_electron
        {
            self.fitting_fallback = Some("no automatic JKFIT basis covers all centres".into());
        }
        Ok(())
    }

    /// Keep explicit alternative algorithms and downstream non-DFT theories
    /// on their own integral protocols. In particular switching a DFT start
    /// for GW/BSE must never silently change its QP or response integrals.
    fn keep_reference_protocol(&self) -> bool {
        self.direct_scf
            || self.dft_cholesky_threshold.is_some()
            || self.eri_engine.is_some()
            || self.nao.species_dir.is_some()
            || self.gw.any_requested()

            || self.casci
            || self.casscf.enabled
            || self.negf.is_some()

            || self.exact_response.exact_requested
    }

    /// Select a compatible pair of SCF and (where used) TD integral sources
    /// before allocating tensors. Explicit requests are validated as given.
    /// If *only* the implicit approximation breaks a previously valid job,
    /// retain the conventional route and report why. Validation runs before
    /// any SCF or integral build. Numerical errors are never retried here.
    pub(super) fn resolve_reference_fitting(&mut self) -> Result<()> {
        if self.explicit_two_electron
            && self.two_electron == TwoElectronChoice::Exact
            && self.direct_scf
        {
            self.direct_scf_plain = true;
        }
        if !self.dft_reference() {
            return self.validate_backend();
        }
        if self.explicit_two_electron {
            if self.two_electron == TwoElectronChoice::Rijk
                && self.exact_response.enabled
                && !self.exact_response.exact_requested
            {
                self.exact_response.enable_fitted();
            }
            return self.validate_backend();
        }
        if self.keep_reference_protocol() {
            self.fitting_fallback = None;
            return self.validate_backend();
        }
        if self.ab_initio_scf.density_damping.unwrap_or(0.) != 0.
            || matches!(self.ab_initio_scf.mixer, Some(ScfMixer::Broyden))
        {
            self.fitting_fallback =
                Some("the selected density mixing requires conventional J/K".into());
        }
        if self.fitting_fallback.is_some() {
            return self.validate_backend();
        }
        let original_response = self.exact_response.clone();
        self.two_electron = TwoElectronChoice::Rijk;
        if self.exact_response.enabled {
            self.exact_response.enable_fitted();
        }
        if let Err(fitted_error) = self.validate_backend() {
            self.two_electron = TwoElectronChoice::Exact;
            self.exact_response = original_response;
            // Keep the diagnostic for the conventional case if the input
            // itself is invalid (bad root, unsupported functional, etc.).
            self.validate_backend()?;
            self.fitting_fallback = Some(fitted_error.to_string());
        }
        Ok(())
    }
}
