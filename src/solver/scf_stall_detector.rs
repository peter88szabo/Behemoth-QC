//! Deciding that a DIIS SCF is not going to converge, before it says so.
//!
//! # Why this is not a gradient test
//!
//! The obvious detector -- "the DIIS error has stopped falling" -- is the one
//! that does not work, and the reason is worth stating because it shapes
//! everything here.
//!
//! On the stretched Isoprene-OH reference case, DIIS reached iteration 100 with
//! an RMS commutator of **5.7e-6**: by its own convergence measure it was
//! nearly done. The direct-minimisation rescue then lowered the energy by
//! **8.8 mEh**. DIIS had converged the *gradient* while the *energy* was
//! nowhere near converged, which is what a long flat valley looks like from the
//! inside -- the gradient is small everywhere along the floor, but a coordinated
//! rotation along it still drops millihartrees.
//!
//! So the commutator alone can say "fine" while the SCF is failing. The tests
//! below key on **energy stagnation together with density motion**, and use the
//! commutator only for its *rate of decay*, never its magnitude.
//!
//! # Two oscillations, one failure
//!
//! The same trace contains two oscillations and only one is a failure:
//!
//! | | iterations | amplitude | trend | progress underneath |
//! |---|---|---|---|---|
//! | coarse | 1-29 | ~4 Eh | damping: 4.35, 4.09, 3.95, 2.03 | yes, -270.32 to -270.917 |
//! | fine | 30-100 | 1e-3 to 4e-2 | not damping | none |
//!
//! A detector on excursion *magnitude* fires at iteration 2, where DIIS was
//! working and merely extrapolating hard. **Damping is the signal**: a decaying
//! oscillation is converging however ugly it looks, and one whose excursions
//! stop shrinking is a limit cycle. That is what [`limit_cycle`] tests.
//!
//! # Why firing early is nearly free here
//!
//! Psi4 and PySCF must be careful about handing a half-converged density to a
//! second-order solver, because theirs can diverge from one. Behemoth's rescue
//! is a descent method with a line search: every accepted step lowers the
//! energy. A false positive therefore costs time, never correctness -- which is
//! what justifies triggers that lean towards firing.

use std::fmt;

/// One SCF iteration, reduced to what a stall test can read.
///
/// Every field is already computed and stored by each driver's own history, so
/// arming the detector costs no Fock builds and no extra linear algebra.
#[derive(Clone, Copy, Debug)]
pub struct ScfProgress {
    /// Total energy of this iteration's determinant, a variational upper bound.
    pub total_energy: f64,
    /// RMS change of the density matrix entering this iteration.
    pub density_rms: f64,
    /// RMS orthonormal-basis commutator, the DIIS error.
    pub commutator_rms: f64,
}

/// Which test concluded that DIIS had failed.
///
/// Reported to the user, because "the rescue engaged at iteration 36" is only
/// actionable alongside *why*.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StallTrigger {
    /// Divergence: repeated large swings with no improvement of the best energy.
    Divergence,
    /// The commutator entered the endgame zone and then stopped decaying.
    EndgameStall,
    /// The iteration budget was reached with no meaningful commutator progress.
    Budget,
    /// The energy is flat while the density is still far from converged.
    Plateau,
    /// Successive energy excursions are no longer shrinking.
    LimitCycle,
}

impl StallTrigger {
    /// Short name for the SCF output.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Divergence => "divergence",
            Self::EndgameStall => "endgame stall",
            Self::Budget => "no progress within budget",
            Self::Plateau => "energy plateau with a moving density",
            Self::LimitCycle => "non-damping oscillation",
        }
    }
}

impl fmt::Display for StallTrigger {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A decision that DIIS has failed, and the evidence for it.
#[derive(Clone, Debug)]
pub struct StallVerdict {
    pub trigger: StallTrigger,
    /// One line of evidence, printed in the SCF output.
    pub evidence: String,
    /// Iteration at which the decision was taken, one-based.
    pub iteration: usize,
}

/// Thresholds for the stall tests.
///
/// The defaults were fixed against the stretched Isoprene-OH trace and are
/// documented per field with what they do on it. They are deliberately stated
/// as *ratios and windows* rather than absolute residuals, so that they carry
/// across basis sets and system sizes.
#[derive(Clone, Debug)]
pub struct StallDetectorOptions {
    /// Whether to test at all. The rescue itself is governed separately.
    pub enabled: bool,
    /// Iterations before the budget test is armed.
    ///
    /// Not a fraction of `max_iterations`: a user who raises the budget to 300
    /// for a hard case would otherwise not get a rescue until iteration 100.
    pub rescue_after: usize,
    /// Window the budget and plateau tests look back over.
    pub window: usize,
    /// Commutator drop, over one window, that counts as progress.
    pub progress_ratio: f64,
    /// Commutator below which DIIS should be converging superlinearly.
    pub endgame_threshold: f64,
    /// Iterations allowed after entering the endgame before progress is due.
    pub endgame_window: usize,
    /// Energy improvement over a window that counts as progress, in Hartree.
    pub plateau_energy_gain: f64,
    /// How far above `density_tolerance` the density must still be for a flat
    /// energy to mean a plateau rather than convergence.
    pub plateau_density_factor: f64,
    /// Excursions required before their trend is judged.
    pub excursion_minimum: usize,
    /// Energy rise, in Hartree, that counts as a divergence swing.
    pub divergence_swing: f64,
    /// Divergence swings tolerated before switching.
    pub divergence_count: usize,
    /// The SCF's own density convergence threshold.
    pub density_tolerance: f64,
}

impl Default for StallDetectorOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            rescue_after: 30,
            window: 10,
            progress_ratio: 3.0,
            endgame_threshold: 1.0e-4,
            endgame_window: 6,
            plateau_energy_gain: 1.0e-5,
            plateau_density_factor: 100.0,
            excursion_minimum: 3,
            divergence_swing: 1.0,
            divergence_count: 3,
            density_tolerance: 1.0e-8,
        }
    }
}

/// Tests the history for a failed DIIS, returning the first verdict that holds.
///
/// Called once per SCF iteration with the history so far. Pure in its
/// arguments, which is what lets the whole hierarchy be replayed against a
/// recorded trace in the tests rather than only against live calculations.
///
/// The order is by confidence, not by cost: divergence is unambiguous, the
/// endgame stall is nearly so, and the limit-cycle test is last because it is
/// the most inferential. All are cheap.
pub fn detect(history: &[ScfProgress], options: &StallDetectorOptions) -> Option<StallVerdict> {
    if !options.enabled {
        return None;
    }
    let iteration = history.len();
    // An SCF sitting at or below its own density threshold is converging, not
    // stalling, whatever its commutator is doing. Without this guard a run that
    // reaches the tolerance and then flattens -- which is what convergence looks
    // like -- trips the budget test on the very flatness that means success.
    if history
        .last()
        .is_some_and(|step| step.density_rms <= options.density_tolerance)
    {
        return None;
    }
    let verdict = |trigger: StallTrigger, evidence: String| {
        Some(StallVerdict {
            trigger,
            evidence,
            iteration,
        })
    };

    if let Some(evidence) = divergence(history, options) {
        return verdict(StallTrigger::Divergence, evidence);
    }
    if let Some(evidence) = endgame_stall(history, options) {
        return verdict(StallTrigger::EndgameStall, evidence);
    }
    if let Some(evidence) = budget(history, options) {
        return verdict(StallTrigger::Budget, evidence);
    }
    if let Some(evidence) = plateau(history, options) {
        return verdict(StallTrigger::Plateau, evidence);
    }
    if let Some(evidence) = limit_cycle(history, options) {
        return verdict(StallTrigger::LimitCycle, evidence);
    }
    None
}

/// Index of the lowest-energy iteration in the history.
///
/// The handover point. Every DIIS iteration's energy belongs to a genuine
/// idempotent determinant and is therefore a variational upper bound, so the
/// *best* one is a strictly better place to start a descent than the *last*
/// one -- and on an oscillating SCF they can differ by hartrees. Starting from
/// the last orbitals merely because they are the ones in hand throws that away.
pub fn best_determinant(history: &[ScfProgress]) -> Option<usize> {
    history
        .iter()
        .enumerate()
        .filter(|(_, step)| step.total_energy.is_finite())
        .min_by(|left, right| {
            left.1
                .total_energy
                .partial_cmp(&right.1.total_energy)
                .expect("finite energies compare")
        })
        .map(|(index, _)| index)
}

/// Smallest commutator over a half-open index range, `None` if empty.
fn best_commutator(history: &[ScfProgress], range: std::ops::Range<usize>) -> Option<f64> {
    history
        .get(range)?
        .iter()
        .map(|step| step.commutator_rms)
        .filter(|value| value.is_finite())
        .fold(None, |best: Option<f64>, value| {
            Some(best.map_or(value, |current| current.min(value)))
        })
}

/// Lowest energy over a half-open index range, `None` if empty.
fn best_energy(history: &[ScfProgress], range: std::ops::Range<usize>) -> Option<f64> {
    history
        .get(range)?
        .iter()
        .map(|step| step.total_energy)
        .filter(|value| value.is_finite())
        .fold(None, |best: Option<f64>, value| {
            Some(best.map_or(value, |current| current.min(value)))
        })
}

/// T5. Repeated large energy rises with no improvement of the best energy.
///
/// FHI-aims aborts the run on this signature (`sc_abandon_etot`, five
/// consecutive iterations above 1000 eV/atom). Having a rescue, we switch to it
/// instead -- an SCF that is diverging has nothing to gain from more DIIS.
fn divergence(history: &[ScfProgress], options: &StallDetectorOptions) -> Option<String> {
    const SETTLING: usize = 5;
    if history.len() <= SETTLING {
        return None;
    }
    // A big energy rise is not by itself evidence of anything: DIIS extrapolates
    // hard early on, and the reference trace contains four rises of about four
    // Hartree while the energy was genuinely falling underneath them. What
    // distinguishes divergence is that the *best* energy stops improving from
    // one swing to the next. So each swing resets the count if the run has
    // gained ground since the previous one, and only accumulates if it has not.
    let mut swings = 0usize;
    let mut best_at_last_swing: Option<f64> = None;
    for index in 1..history.len() {
        let rise = history[index].total_energy - history[index - 1].total_energy;
        if !(rise > options.divergence_swing) {
            continue;
        }
        let best_now = best_energy(history, 0..index + 1)?;
        let recovered = best_at_last_swing
            .is_some_and(|previous| best_now < previous - options.plateau_energy_gain);
        swings = if recovered { 1 } else { swings + 1 };
        best_at_last_swing = Some(best_now);
    }
    (swings >= options.divergence_count).then(|| {
        let stuck = best_at_last_swing.unwrap_or(f64::NAN);
        format!(
            "{swings} energy rises above {:.1} Eh with the best energy stuck at {stuck:.9}",
            options.divergence_swing
        )
    })
}

/// T2. The commutator entered the endgame and then stopped decaying.
///
/// Near a solution DIIS is superlinear, so once the error is small it should
/// keep falling fast. If it does not, the SCF is on a flat valley where the
/// gradient is small everywhere and DIIS has nothing left to extrapolate --
/// exactly the state a curvature-following minimiser is for.
///
/// This is Psi4's SOSCF trigger read backwards. Psi4 switches to second order
/// *because* the error got small, since second order is efficient there
/// (`scf_iterator.py:449`). We switch only if, having got small, the error then
/// fails to keep falling.
fn endgame_stall(history: &[ScfProgress], options: &StallDetectorOptions) -> Option<String> {
    let entry = history
        .iter()
        .position(|step| step.commutator_rms < options.endgame_threshold)?;
    let due = entry + options.endgame_window;
    if history.len() <= due {
        return None;
    }
    let at_entry = history[entry].commutator_rms;
    let since = best_commutator(history, entry + 1..history.len())?;
    let ratio = at_entry / since.max(f64::MIN_POSITIVE);
    (ratio < options.progress_ratio).then(|| {
        format!(
            "the commutator reached {at_entry:.3e} at iteration {} and has only reached \
             {since:.3e} since, a factor of {ratio:.1} in {} iterations",
            entry + 1,
            history.len() - entry - 1
        )
    })
}

/// T1. The budget is spent and the commutator is not meaningfully falling.
///
/// The backstop that guarantees no run burns its whole iteration budget in
/// vain. Conditional rather than absolute: a large low-gap system that
/// legitimately needs sixty DIIS iterations keeps improving and is left alone.
fn budget(history: &[ScfProgress], options: &StallDetectorOptions) -> Option<String> {
    let iteration = history.len();
    if iteration < options.rescue_after || iteration < 2 * options.window {
        return None;
    }
    let recent = best_commutator(history, iteration - options.window..iteration)?;
    let earlier =
        best_commutator(history, iteration - 2 * options.window..iteration - options.window)?;
    let ratio = earlier / recent.max(f64::MIN_POSITIVE);
    (ratio < options.progress_ratio).then(|| {
        format!(
            "the best commutator improved only {ratio:.1}x over the last {} iterations \
             ({earlier:.3e} to {recent:.3e})",
            options.window
        )
    })
}

/// T3. The energy is flat while the density is still far from converged.
///
/// The signature of wandering rather than converging: the SCF keeps shuffling
/// the density by amounts orders above its tolerance without the energy
/// changing. The density factor is what protects a slow but genuine tail --
/// an SCF that is merely approaching its threshold is not flagged.
fn plateau(history: &[ScfProgress], options: &StallDetectorOptions) -> Option<String> {
    let iteration = history.len();
    if iteration < options.rescue_after || iteration <= options.window {
        return None;
    }
    let current_density = history[iteration - 1].density_rms;
    if !(current_density > options.plateau_density_factor * options.density_tolerance) {
        return None;
    }
    let overall = best_energy(history, 0..iteration)?;
    let before = best_energy(history, 0..iteration - options.window)?;
    let gain = before - overall;
    (gain < options.plateau_energy_gain).then(|| {
        format!(
            "the best energy improved {gain:.3e} Eh over {} iterations while the density is \
             still moving by {current_density:.3e}",
            options.window
        )
    })
}

/// T4. Successive energy excursions are no longer shrinking.
///
/// An excursion is a local energy maximum measured above the best energy seen
/// before it. A damping sequence of excursions is a converging SCF, however
/// violent it looks; one that stops shrinking is a limit cycle.
///
/// This distinction is the whole reason the test exists. On the reference trace
/// the coarse oscillation of iterations 1-29 has excursions of 4.35, 4.09, 3.95
/// and 2.03 Eh -- a detector on magnitude fires at iteration 2 and throws away
/// an SCF that was working. The fine oscillation of iterations 30-100 has
/// excursions two orders smaller that do not shrink, and it is the failure.
fn limit_cycle(history: &[ScfProgress], options: &StallDetectorOptions) -> Option<String> {
    let iteration = history.len();
    if iteration < options.rescue_after {
        return None;
    }
    // Each excursion is recorded with the best energy standing at the time, so
    // the two questions below can be asked of the same sequence.
    let mut excursions: Vec<(usize, f64, f64)> = Vec::new();
    let mut running_best = f64::INFINITY;
    for index in 0..iteration {
        let energy = history[index].total_energy;
        let rose = index > 0 && energy > history[index - 1].total_energy;
        let falls_next = index + 1 < iteration && history[index + 1].total_energy < energy;
        if rose && falls_next && running_best.is_finite() {
            let amplitude = energy - running_best;
            if amplitude > 0.0 {
                excursions.push((index, amplitude, running_best));
            }
        }
        running_best = running_best.min(energy);
    }
    if excursions.len() < options.excursion_minimum {
        return None;
    }
    // Judge only the most recent excursions: an SCF that oscillated violently
    // early and has since settled must not be condemned for its past.
    let recent = &excursions[excursions.len() - options.excursion_minimum..];

    // Strict monotone damping is the wrong test, and the reference trace proves
    // it. Measured above the running best, its coarse excursions are 4.345,
    // 4.182, 4.199 and 2.193 Eh -- one of them is larger than the one before,
    // so a monotonicity test condemns an SCF whose energy was falling from
    // -270.32 to -270.917 underneath. What separates that from a limit cycle is
    // not the shape of the excursions but whether the run gained any ground
    // between them.
    // The excursions must also cover enough ground to be a trend rather than a
    // local flurry. Without this the reference trace fires at iteration 30 on
    // excursions at 15, 20 and 22, which show no gain between them only because
    // the best energy happened to plateau from iteration 11 to 24 -- and then
    // recovered to -270.84 by iteration 25. Seven iterations is a pause; a
    // limit cycle has to persist.
    let span = recent[recent.len() - 1].0 - recent[0].0;
    if span < options.window {
        return None;
    }
    let gained = recent[0].2 - recent[recent.len() - 1].2;
    if gained > options.plateau_energy_gain {
        return None;
    }
    let first = recent[0].1;
    let last = recent[recent.len() - 1].1;
    let shrinking = last * options.progress_ratio < first;
    (!shrinking).then(|| {
        let listed = recent
            .iter()
            .map(|(_, amplitude, _)| format!("{amplitude:.2e}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "the last {} energy excursions ({listed}) are not shrinking and the best energy \
             gained only {gained:.3e} Eh across them",
            recent.len()
        )
    })
}
