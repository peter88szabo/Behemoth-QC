//! First-order pulse kinetics on a finite graph of equilibrated excited states.
//!
//! The column generator acts on *populations*. Rates are in inverse seconds.
//! The input to a triplet edge is already averaged over occupied initial
//! sublevels. A multiplicity factor in the master equation would count it twice.
//! An absorbing channel removes the excitation, so cascades with more than one
//! photon require a different counting model. No rate is inferred from detailed
//! balance. In particular broadened vibronic rates need not obey it exactly.
use anyhow::{ensure, Result};
mod solve;
#[cfg(test)]
mod tests;
mod trace;

/// One nonnegative, time-independent rate. State indices start at zero.
/// A terminal edge (target None) counts one irreversible exit. A marked
/// jump, usually reverse ISC, moves all subsequent events to the delayed set.
#[derive(Clone, Copy, Debug)]
pub struct KineticEdge {
    pub source: usize,
    pub target: Option<usize>,
    pub rate_per_s: f64,
    pub mark: bool,
}

/// Integrated event count and the first, unnormalized time moment in seconds.
/// The count is a quantum yield only when the event is terminal.
#[derive(Clone, Copy, Debug, Default)]
pub struct EventMoment {
    pub count: f64,
    pub first_s: f64,
}
impl EventMoment {
    /// Mean time conditional on this event. A dark channel has no lifetime.
    pub fn mean_time_s(&self) -> Option<f64> {
        (self.count > 0.).then(|| self.first_s / self.count)
    }

    /// Pool channels by summing their raw moments before dividing. Averaging
    /// the conditional times without count weighting gives a biased lifetime.
    pub fn combine(self, other: Self) -> Self {
        Self {
            count: self.count + other.count,
            first_s: self.first_s + other.first_s,
        }
    }
}

/// Population integrals and per-edge moments before or after a first mark.
/// A marked edge itself is classified by the history immediately before it.
#[derive(Clone, Debug)]
pub struct PulseMoments {
    /// Integral of each population in seconds.
    pub residence_s: Vec<f64>,
    /// Integral of time times each population in seconds squared.
    pub first_s2: Vec<f64>,
    /// Expected counts and first moments in the order of the input channels.
    pub channels: Vec<EventMoment>,
}

impl PulseMoments {
    /// Contract residence and first time moments with each outgoing rate.
    fn new(edges: &[KineticEdge], u: Vec<f64>, v: Vec<f64>) -> Result<Self> {
        let channels: Vec<_> = edges
            .iter()
            .map(|e| EventMoment {
                count: e.rate_per_s * u[e.source],
                first_s: e.rate_per_s * v[e.source],
            })
            .collect();
        ensure!(
            channels.iter().all(|e| e.count.is_finite()
                && e.first_s.is_finite()
                && (e.count == 0. || e.mean_time_s().is_some_and(|t| t.is_finite() && t > 0.))),
            "kinetic channel moments outside floating-point range"
        );
        Ok(Self {
            residence_s: u,
            first_s2: v,
            channels,
        })
    }
}

/// Exact time-integrated predictions for one normalized pulse. The returned
/// survival time includes every visit to a transient state, including returns.
#[derive(Clone, Debug)]
pub struct KineticSolution {
    pub total: PulseMoments,
    pub prompt: PulseMoments,
    pub delayed: PulseMoments,
    pub survival_time_s: f64,
    pub terminal_yield: f64,
    pub terminal_time_s: f64,
    pub max_relative_residual: f64,
}

/// One optional time point. Cumulative yields are zero for nonterminal edges.
/// Intensities (events per second per pulse) equal rate times source population.
#[derive(Clone, Debug)]
pub struct KineticSnapshot {
    pub time_s: f64,
    pub prompt: Vec<f64>,
    pub delayed: Vec<f64>,
    pub prompt_yield: Vec<f64>,
    pub delayed_yield: Vec<f64>,
    pub conservation_error: f64,
}

/// Transient generator represented by its physical edges. The preparation
/// dimension determines the number of states. All inputs are copied once.
#[derive(Clone, Debug)]
pub struct KineticModel {
    preparation: Vec<f64>,
    edges: Vec<KineticEdge>,
    exit: Vec<f64>,
    sink: Vec<f64>,
}
impl KineticModel {
    /// Validate probabilities, rates, graph structure and eventual absorption.
    /// All modeled states must have a positive-rate path to a sink, including
    /// states absent from the pulse. An exactly closed cycle has infinite
    /// residence and must never be treated as a dim but finite emitter.
    pub fn new(preparation: &[f64], edges: &[KineticEdge]) -> Result<Self> {
        let n = preparation.len();
        ensure!(
            (1..=256).contains(&n) && (1..=65536).contains(&edges.len()),
            "pulse kinetics needs 1..256 transient states and 1..65536 channels"
        );
        let sum = preparation.iter().sum::<f64>();
        ensure!(
            preparation.iter().all(|&x| x >= 0. && x.is_finite()) && (sum - 1.).abs() <= 1e-10,
            "initial probabilities must be nonnegative and sum to one (sum {sum})"
        );
        let mut exit = vec![0.; n];
        let mut sink = vec![0.; n];
        let mut parents = vec![Vec::<usize>::new(); n];
        for e in edges {
            ensure!(
                e.source < n && e.target.is_none_or(|j| j < n && j != e.source),
                "out-of-range state or self transition"
            );
            ensure!(
                !e.mark || e.target.is_some(),
                "a terminal event cannot mark a return"
            );
            ensure!(
                e.rate_per_s >= 0. && e.rate_per_s.is_finite(),
                "rates must be finite and nonnegative"
            );
            exit[e.source] += e.rate_per_s;
            if let Some(t) = e.target {
                if e.rate_per_s > 0. {
                    parents[t].push(e.source);
                }
            } else {
                sink[e.source] += e.rate_per_s;
            }
        }
        let mut ok: Vec<_> = sink.iter().map(|&x| x > 0.).collect();
        let mut stack: Vec<_> = (0..n).filter(|&j| ok[j]).collect();
        while let Some(t) = stack.pop() {
            for &j in &parents[t] {
                if !ok[j] {
                    ok[j] = true;
                    stack.push(j);
                }
            }
        }
        for (i, &v) in exit.iter().enumerate() {
            ensure!(
                ok[i] && v.is_finite() && v > 0.,
                "state {} has no finite path to irreversible decay or an invalid total rate",
                i + 1
            );
        }
        Ok(Self {
            preparation: preparation.iter().map(|&x| x / sum).collect(),
            edges: edges.to_vec(),
            exit,
            sink,
        })
    }

    /// Total departure rates in inverse seconds. Their reciprocals are
    /// single-visit dwell times, distinct from the total pulse residence.
    pub fn exit_rates(&self) -> &[f64] {
        &self.exit
    }

    /// Calculate lifetimes and event yields by balance equations. The optional
    /// trace propagator is independent and never controls these integrals.
    pub fn solve(&self) -> Result<KineticSolution> {
        solve::integrate(self)
    }

    /// Populations and accumulated terminal yields at absolute times in s.
    /// Sampled times need not resolve the fastest relaxation.
    pub fn trace(&self, times_s: &[f64]) -> Result<Vec<KineticSnapshot>> {
        trace::evaluate(self, times_s)
    }
}
