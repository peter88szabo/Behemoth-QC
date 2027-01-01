//! Independent, finite-order diagnostics for ACn and AC1n.
//!
//! The recursion returns integrated traces t_k in Hartree. The coupling
//! integration weights them differently in the two sums. A tolerance on
//! the energy must be applied to t_k/(k+1) or t_k/2, not to the raw trace
//! or to the difference between two almost equal floating point totals.
//! Convergence here concerns only Taylor truncation. It says nothing about
//! the chosen pair space, response stability or frequency quadrature.

use super::acn::{AcnResult, AcnTimings};
use super::result::AcnStatus;
use anyhow::{ensure, Result};

/// Build the same partial sums in pair and mode representations. Reject an
/// overflow at the order where it first occurs, before any table can use it.
pub(super) fn accumulate(order_traces: Vec<f64>, timings: AcnTimings) -> Result<AcnResult> {
    ensure!(!order_traces.is_empty(), "ACn needs at least one order");
    let mut acn = Vec::with_capacity(order_traces.len());
    let mut ac1n = Vec::with_capacity(order_traces.len());
    let (mut a, mut b) = (0.0, 0.0);
    for (i, &trace) in order_traces.iter().enumerate() {
        let [da, db] = increments(i, trace);
        a += da;
        b += db;
        ensure!(
            a.is_finite() && b.is_finite(),
            "non-finite AC series at order {}",
            i + 1
        );
        acn.push(a);
        ac1n.push(b);
    }
    Ok(AcnResult {
        order_traces,
        acn,
        ac1n,
        timings,
    })
}

/// The zero-based array index i denotes Taylor order k = i+1.
/// Both weights are 1/2 at first order, reproducing AC0.
fn increments(i: usize, trace: f64) -> [f64; 2] {
    [trace / (i as f64 + 2.0), trace * 0.5]
}

/// Classify both variants from the same raw traces. A caller specifying
/// order one gets its AC0 comparison but no statement about a missing tail.
pub(super) fn statuses(traces: &[f64], tolerance: f64) -> Result<[AcnStatus; 2]> {
    ensure!(
        tolerance.is_finite() && tolerance > 0.0,
        "AC order tolerance must be positive and finite (Eh)"
    );
    ensure!(
        !traces.is_empty() && traces.iter().all(|t| t.is_finite()),
        "missing or non-finite AC order traces"
    );
    Ok([0, 1].map(|variant| {
        let term = |i: usize| increments(i, traces[i])[variant];
        classify(traces.len(), term, tolerance)
    }))
}

/// A four-term window lets us compare two adjacent pairs even in an
/// alternating series. An isolated small coefficient (e.g. cancellation
/// at one order) cannot establish convergence. The absolute geometric
/// remainder estimate assumes the observed decay continues. It is an
/// empirical stopping check, not a rigorous bound on an unknown tail.
///
/// We require the last two increments and the estimated remainder to meet
/// the energy tolerance. Compare both the three-step rate and the change
/// of the two-term envelope. Zero denominators never supply growth evidence.
/// The divergence flag is a warning for sustained growth or two late terms
/// both as large as the entire leading contribution. A large second term
/// alone is compatible with ordinary geometric decay.
fn classify(order: usize, term: impl Fn(usize) -> f64, tolerance: f64) -> AcnStatus {
    let last_increment = term(order - 1);
    if order < 4 {
        return AcnStatus::Insufficient {
            order,
            last_increment,
        };
    }
    let [a, b, c, d] = [4, 3, 2, 1].map(|j| term(order - j).abs());
    let older = a.max(b);
    let recent = c.max(d);
    let rate = |end: f64, start: f64, n: f64| {
        if start == 0.0 {
            return None;
        }
        // Taking separate logs avoids overflow for subnormal denominators.
        let r = ((end.ln() - start.ln()) / n).exp();
        r.is_finite().then_some(r)
    };
    let growth = rate(d, a, 3.);
    let envelope = rate(recent, older, 2.);
    let scale = term(0).abs();
    if let Some(growth) = growth {
        let increasing = growth > 1.05 && recent > older && d > tolerance;
        let catastrophic = order >= 6 && scale > tolerance && c.min(d) > scale;
        if increasing || catastrophic {
            return AcnStatus::Diverging { order, growth };
        }
    }
    let tail_estimate = if recent == 0.0 && b == 0.0 {
        Some(0.0)
    } else {
        // Requiring the envelope prevents a zero final order from
        // producing a fictitious zero error on an alternating subsequence.
        envelope.and_then(|r| {
            let r = r.max(growth.unwrap_or(0.0));
            (r < 1.0 && recent > 0.0)
                .then(|| d.max(c * r) * r / (1.0 - r))
                .filter(|v| v.is_finite())
        })
    };
    if recent <= tolerance && tail_estimate.is_some_and(|tail| tail <= tolerance) {
        AcnStatus::Converged {
            order,
            last_increment,
        }
    } else {
        AcnStatus::Unconverged {
            order,
            last_increment,
            tail_estimate,
        }
    }
}

/// Keep each status adjacent to its value. Only a usable variant gets an
/// energy label. A partial sum remains inspectable in verbose diagnostics.
pub(super) fn summary(
    name: &str,
    status: Option<AcnStatus>,
    partial: f64,
    total: Option<f64>,
    tolerance: f64,
) -> String {
    match (status, total) {
        (Some(AcnStatus::Converged { order, last_increment }), Some(energy)) => format!(
            "    {name} series converged at n = {order} (last increment {last_increment:+.2e} Eh, tolerance {tolerance:.1e} Eh)\n    E_corr({name}) {partial:20.10} Eh\n    E(reference + {name}) {energy:20.10} Eh"),
        (Some(AcnStatus::Insufficient { order, .. }), _) => format!(
            "    {name} at n = {order} has insufficient orders to assess convergence. At least four are required. Diagnostic partial sum {partial:.10} Eh"),
        (Some(AcnStatus::Unconverged { order, last_increment, tail_estimate }), _) => format!(
            "    {name} unconverged at n = {order} (increment {last_increment:+.2e} Eh, tolerance {tolerance:.1e} Eh, geometric tail {}). Diagnostic partial sum {partial:.10} Eh",
            tail_estimate.map_or_else(|| "unavailable".into(), |e| format!("{e:.2e} Eh"))),
        (Some(AcnStatus::Diverging { order, growth }), _) => format!(
            "    {name} shows growth or persistently large terms at n = {order} (three-order rate {growth:.2}). No usable total. Check near-null pairs and the order sequence."),
        _ => format!("    {name} lacks a validated finite total."),
    }
}

#[cfg(test)]
#[path = "series_convergence_tests.rs"]
mod tests;
