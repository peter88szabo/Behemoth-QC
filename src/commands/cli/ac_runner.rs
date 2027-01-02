//! Runs AC0 / ACn / ffAC0 after a converged CASSCF (`method = HF CASSCF[..] AC0`,
//! `ACn`, `ffAC0`). A one-state CASSCF with `ac_roots = 1` uses the
//! ground-state path; a state average (or `ac_roots > 1`) runs state-specific
//! AC on each of the `ac_roots` lowest roots, prints their excitation
//! energies, and returns their absorption spectra (CASSCF transition dipoles,
//! AC energies; [`behemoth::correlation::ac::spectrum`]) for the runner's
//! "Spectra" section.
//!
//! The three-index factors are the CASSCF's own (Cholesky or RI) unless an
//! `ac_cholesky_threshold` asks for different ones; after an exact-integral
//! CASSCF the packed integrals are decomposed to 1e-6 (the NEVPT2 default).

use anyhow::{Context, Result};

use super::ac::AcCli;
use behemoth::correlation::ac::spectrum::{ac_spectra, AcSpectrum};
use behemoth::correlation::ac::{restricted_ac, restricted_ac_roots};
use behemoth::correlation::casscf::CasscfResult;
use behemoth::hamiltonian::hartree_fock::RhfResult;
use behemoth::integrals::cholesky_eri::CholeskyFactors;
use behemoth::molecule_integrals::PackedAoEri;

pub(crate) fn run(
    settings: &AcCli,
    reference: &RhfResult,
    casscf: &CasscfResult,
    casscf_factors: Option<&CholeskyFactors>,
    eris: Option<&PackedAoEri>,
    max_memory_mb: usize,
    casscf_frozen_core: usize,
    ao_dipoles: Option<&[ndarray::Array2<f64>; 3]>,
    frozen_core: usize,
) -> Result<Vec<AcSpectrum>> {
    let reuse = match (casscf_factors, settings.cholesky_threshold) {
        (Some(factors), None) => Some(factors),
        (Some(factors), Some(threshold)) if factors.auxiliary_basis.is_none() && factors.threshold == threshold => Some(factors),
        _ => None,
    };
    let built;
    let factors = match reuse {
        Some(factors) => {
            let source = if settings.auxiliary_basis.is_some() {
                "requested factors"
            } else {
                "the CASSCF factors"
            };
            println!(
                "  AC integrals: {source} ({} vectors{})",
                factors.rank(),
                factors.auxiliary_basis.as_deref().map(|basis| format!(", RI {basis}")).unwrap_or_default()
            );
            factors
        }
        None => {
            let threshold = settings.cholesky_threshold.unwrap_or(1.0e-6);
            let eris = eris.context("AC needs the four-index integrals to build its own Cholesky vectors")?;
            let start = std::time::Instant::now();
            built = behemoth::integrals::cholesky_eri::two_step::cholesky_two_step(eris, threshold)?;
            println!(
                "  AC integrals: Cholesky vectors to {threshold:.0e} ({} vectors, {:.3} s)",
                built.rank(),
                start.elapsed().as_secs_f64()
            );
            &built
        }
    };
    let options = settings.options(max_memory_mb, frozen_core);
    if casscf.state_energies.len() == 1 && settings.roots == 1 {
        let state = restricted_ac(reference, casscf, factors, &options)?;
        record_states(std::slice::from_ref(&state));
    } else {
        anyhow::ensure!(
            settings.roots <= casscf.state_energies.len(),
            "@ac roots = {} but the CASSCF has {} state(s): add `@casscf weights`",
            settings.roots,
            casscf.state_energies.len()
        );
        let results = restricted_ac_roots(reference, casscf, settings.roots, factors, &options, casscf_frozen_core)?;
        record_states(&results);
        if let (true, Some(dipoles)) = (results.len() > 1, ao_dipoles) {
            return ac_spectra(casscf, &results, dipoles);
        }
    }
    Ok(Vec::new())
}

/// Report the checked total energies in root order. Unrequested and
/// unconverged sums stay absent, just as in the native AC report.
fn record_states(states: &[behemoth::correlation::ac::AcResult]) {
    crate::advanced::records::collect(|out| {
        let rows: Vec<_> = states.iter().map(|s| serde_json::json!({
            "reference": s.reference_energy, "AC0": s.total_ac0(), "ffAC0": s.total_ffac0(),
            "ACn": s.total_acn(), "AC1n": s.total_ac1n(),
        })).collect();
        out.insert("ac_totals_hartree".into(), serde_json::Value::Array(rows));
    });
}
