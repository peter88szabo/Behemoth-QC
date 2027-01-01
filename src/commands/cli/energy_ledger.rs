//! Final energies of the calculation that is running, by method label, for
//! jobs that combine several calculations (the counterpoise correction).
//!
//! The runners record each total energy they report (`RKS`, `MP2`,
//! `CCSD(T)`, `ACFD`, ...). Recording costs nothing when no job reads the
//! ledger; a job that does takes it empty before each calculation.

use std::sync::Mutex;

static LEDGER: Mutex<Vec<(String, f64)>> = Mutex::new(Vec::new());

/// Validate the entire requested triples result before either CCSD runner
/// writes its final rows. Input energies and the returned (increment,
/// corrected correlation, corrected total) are in Eh. A converged parent
/// calculation alone cannot supply a missing or invalid triples energy.
/// In particular, keep the same checked total for printout and counterpoise.
pub(crate) fn checked_triples(
    requested: bool,
    correlation: f64,
    total: f64,
    correction: Option<f64>,
) -> anyhow::Result<Option<(f64, f64, f64)>> {
    anyhow::ensure!(
        requested == correction.is_some(),
        "CCSD triples request and returned correction disagree"
    );
    let Some(increment) = correction else {
        return Ok(None);
    };
    let corrected = (increment, correlation + increment, total + increment);
    anyhow::ensure!(
        corrected.0.is_finite() && corrected.1.is_finite() && corrected.2.is_finite(),
        "refusing to report a non-finite CCSD(T) increment, correlation or total energy"
    );
    Ok(Some(corrected))
}

/// Records the total energy (Eh) a runner reports under `label`.
pub(crate) fn record(label: impl Into<String>, energy: f64) {
    if let Ok(mut ledger) = LEDGER.lock() {
        ledger.push((label.into(), energy));
    }
}

/// The energies recorded since the last call, in recording order; a label
/// recorded twice keeps its last value at its first position.
pub(crate) fn take() -> Vec<(String, f64)> {
    let recorded = LEDGER.lock().map(|mut ledger| std::mem::take(&mut *ledger)).unwrap_or_default();
    let mut energies: Vec<(String, f64)> = Vec::new();
    for (label, energy) in recorded {
        match energies.iter_mut().find(|(known, _)| *known == label) {
            Some(entry) => entry.1 = energy,
            None => energies.push((label, energy)),
        }
    }
    energies
}

/// The reporting boundary must reject absent and non-finite corrections,
/// including overflow when both summands are separately finite.
#[test]
fn triples_output_requires_a_complete_finite_energy() {
    assert!(checked_triples(false, -0.5, -2.0, None).unwrap().is_none());
    assert_eq!(
        checked_triples(true, -0.5, -2.0, Some(-0.25)).unwrap(),
        Some((-0.25, -0.75, -2.25))
    );
    assert!(checked_triples(true, 0.0, 0.0, None).is_err());
    assert!(checked_triples(false, 0.0, 0.0, Some(0.0)).is_err());
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(checked_triples(true, 0.0, 0.0, Some(x)).is_err());
    }
    assert!(checked_triples(true, f64::MAX, 0.0, Some(f64::MAX)).is_err());
    assert!(checked_triples(true, 0.0, f64::MAX, Some(f64::MAX)).is_err());
}
