//! The rolling history and the prediction it drives.

use super::snapshot::{GuessTarget, Snapshot};
use super::{assemble, polynomial, xl_bomd, Scheme};
use anyhow::Result;
use ndarray::Array2;

/// Relative tolerance on the predicted electron count before a prediction is
/// rejected as unusable. See [`ScfGuessHistory::electron_count_is_sane`].
///
/// Deliberately loose. This is a net for catastrophe, not a stability
/// mechanism: a diverging propagation overshoots by whole multiples within a
/// few steps, while a healthy one at a loose SCF threshold can legitimately
/// wander by a fraction of a percent. A tight tolerance fires on the healthy
/// case, and the repeated discard-and-restart it causes made measured drift
/// *worse* -- closed-shell water went from -17 to +466 nHa/step at 0.1%.
const ELECTRON_COUNT_TOLERANCE: f64 = 0.2;

pub use super::assemble::{ChannelSpec, GuessContext};

/// Converged steps, newest first, and the rule for combining them.
///
/// Lives on the molecule so that the SCF -- which is where the current
/// overlap and orthogonaliser exist -- can both read the prediction and
/// record the result, without the dynamics driver having to know which target
/// is in use.
#[derive(Clone, Debug)]
pub struct ScfGuessHistory {
    scheme: Scheme,
    target: GuessTarget,
    snapshots: Vec<Snapshot>,
    /// Past predictions, newest first, one entry per spin channel. Only
    /// [`Scheme::Niklasson`] keeps any.
    predictions: Vec<Vec<Array2<f64>>>,
}

impl Default for ScfGuessHistory {
    fn default() -> Self {
        Self {
            scheme: Scheme::None,
            target: GuessTarget::default(),
            snapshots: Vec::new(),
            predictions: Vec::new(),
        }
    }
}

impl ScfGuessHistory {
    /// Fails if the scheme cannot drive the target; see [`Scheme::supports`].
    pub fn new(scheme: Scheme, target: GuessTarget) -> Result<Self> {
        scheme.supports(target)?;
        Ok(Self { scheme, target, snapshots: Vec::new(), predictions: Vec::new() })
    }

    pub fn scheme(&self) -> Scheme {
        self.scheme
    }

    pub fn target(&self) -> GuessTarget {
        self.target
    }

    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    /// Whether this history will ever produce a prediction.
    pub fn is_active(&self) -> bool {
        self.scheme != Scheme::None
    }

    /// What the SCF must hand back for this target and scheme to work.
    pub fn wants(&self) -> Wants {
        Wants {
            density: self.target == GuessTarget::Density,
            fock: self.target == GuessTarget::Fock,
            orbitals: matches!(
                self.target,
                GuessTarget::Orbitals | GuessTarget::AlignedOrbitals
            ),
            overlap: self.scheme.needs_overlap()
                || matches!(self.target, GuessTarget::Orbitals | GuessTarget::AlignedOrbitals),
        }
    }

    /// Records a converged step.
    ///
    /// A change of basis dimension -- which during dynamics means the caller
    /// changed the basis, not that the atoms moved -- clears the history
    /// rather than mixing matrices that cannot be combined.
    pub fn push(&mut self, mut snapshot: Snapshot) {
        if !self.is_active() {
            return;
        }
        // A change of basis dimension, or of the number of spin channels,
        // makes the stored matrices uncombinable with the new one. Either
        // means the caller changed the calculation rather than moving the
        // atoms, so the window starts again.
        let incoming = snapshot.shape();
        let existing = self.snapshots.first().and_then(Snapshot::shape);
        if let (Some(existing), Some(incoming)) = (existing, incoming) {
            if existing != incoming {
                self.snapshots.clear();
                self.predictions.clear();
            }
        }
        snapshot.retain_for(self.target, self.scheme.needs_overlap());

        // Seed a propagating scheme with converged matrices rather than with
        // its own early low-order guesses.
        //
        // This is not a refinement. A time-reversible propagation is only
        // marginally stable by construction: an error in its history neither
        // grows nor decays, it persists and changes sign every `M + 1` steps,
        // forever. Seeding it from a one- or two-point extrapolation
        // therefore injects a permanent oscillation -- measured at exactly
        // one step's worth of drift, recurring every fourth step, on a
        // trajectory the scheme should reproduce exactly. A converged matrix
        // is the best possible prediction of its own step, so seeding with
        // those starts the recursion clean.
        let depth = self.scheme.prediction_depth();
        if let Scheme::XlBomd { points } = self.scheme {
            // XL-BOMD advances its auxiliary density here, driven by the
            // density the SCF just converged. This is the whole scheme: the
            // auxiliary is propagated, never optimised, which is what keeps
            // the SCF's residual error from acquiring a direction.
            self.propagate_auxiliary(&snapshot, points, depth);
        } else if depth > 0 && self.predictions.len() < depth {
            let seed: Option<Vec<Array2<f64>>> = snapshot
                .channels
                .iter()
                .map(|channel| channel.matrix(self.target).cloned())
                .collect();
            if let Some(seed) = seed {
                self.predictions.insert(0, seed);
                self.predictions.truncate(depth);
            }
        }

        self.snapshots.insert(0, snapshot);
        self.snapshots.truncate(self.scheme.history_length().max(1));
    }

    /// The starting density for the next step, or `None` when there is no
    /// usable history and the caller must build an ordinary guess.
    ///
    /// Takes `&mut self` because [`Scheme::Niklasson`] is a propagation, not
    /// an extrapolation: it must record its own output to subtract one
    /// mirrored step later.
    pub fn predict(&mut self, context: &GuessContext<'_>) -> Result<Option<Vec<Array2<f64>>>> {
        if !self.is_active() || self.snapshots.is_empty() {
            return Ok(None);
        }
        let channels = self.snapshots[0].channels.len();
        if channels == 0 || context.channels.len() != channels {
            // The caller is asking for a different spin treatment than the
            // history holds. Building a fresh guess is correct and cheap;
            // silently reusing the wrong channel count would not be.
            return Ok(None);
        }

        if let Scheme::XlBomd { .. } = self.scheme {
            // The guess *is* the auxiliary: nothing is extrapolated from the
            // stored converged matrices.
            let Some(auxiliary) = self.predictions.first() else {
                return Ok(None);
            };
            if auxiliary.len() != channels {
                return Ok(None);
            }
            let densities = auxiliary.clone();
            return if self.electron_count_is_sane(&densities, context) {
                Ok(Some(densities))
            } else {
                self.predictions.clear();
                Ok(None)
            };
        }

        // The longest run of stored steps that all carry an overlap, which is
        // all the geometric fit may look at.
        let overlaps: Vec<&Array2<f64>> = self
            .snapshots
            .iter()
            .map_while(|snapshot| snapshot.overlap.as_ref())
            .collect();

        let coefficients =
            self.scheme.coefficients(self.snapshots.len(), &overlaps, context.overlap)?;
        if coefficients.is_empty() {
            return Ok(None);
        }

        // The same coefficients drive every channel: they depend on time and
        // geometry, which both spins share, never on spin.
        let mut predicted = Vec::with_capacity(channels);
        for channel in 0..channels {
            predicted.push(assemble::combine(self.target, channel, &coefficients, &self.snapshots)?);
        }

        if let Scheme::Niklasson { points } = self.scheme {
            // The full depth, never one reduced to fit a short history: the
            // recursion must not start until it has a complete, correctly
            // seeded window, and `push` fills that window with converged
            // matrices.
            let depth = self.scheme.prediction_depth();
            match self.predictions.get(depth - 1) {
                Some(mirrored) if mirrored.len() == channels => {
                    for (channel, prediction) in predicted.iter_mut().enumerate() {
                        *prediction = &*prediction - &mirrored[channel];
                    }
                    self.predictions.insert(0, predicted.clone());
                    self.predictions.truncate(depth);
                }
                _ => {
                    // Still seeding. An ordinary time-reversible
                    // extrapolation carries the trajectory until the
                    // propagation can start; the raw Niklasson sum would be
                    // wrong by a factor of two here, its coefficients
                    // totalling two rather than one. Nothing is fed back --
                    // `push` owns the window while it fills.
                    let usable = self.snapshots.len().min(points);
                    let fallback =
                        polynomial::coefficients(usable, 1.min(usable.saturating_sub(1)))?;
                    for (channel, prediction) in predicted.iter_mut().enumerate() {
                        *prediction =
                            assemble::combine(self.target, channel, &fallback, &self.snapshots)?;
                    }
                }
            }
        }

        let densities = predicted
            .into_iter()
            .zip(context.channels)
            .map(|(matrix, spec)| {
                assemble::to_density(
                    self.target,
                    matrix,
                    context.overlap,
                    context.orthogonalizer,
                    *spec,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        if !self.electron_count_is_sane(&densities, context) {
            // The prediction has lost the electron count, so it is not a
            // density and must not be handed to the SCF.
            //
            // This is not hypothetical. A propagating scheme is only
            // marginally stable: if the SCF lands on a different solution for
            // one step -- which open-shell references do, flipping between
            // symmetry-broken solutions -- the step change enters the history
            // and the recursion can neither damp nor forget it. Measured on
            // an OH radical, one such step grew from a 0.07-electron
            // discontinuity to a 100-electron prediction within four steps.
            //
            // Discarding the prediction costs one ordinary SCF from a fresh
            // guess. Clearing the propagation window lets `push` re-seed it
            // from converged matrices, so the scheme restarts clean instead
            // of carrying the damage forward.
            self.predictions.clear();
            return Ok(None);
        }
        Ok(Some(densities))
    }

    /// Advances the XL-BOMD auxiliary by one step, per spin channel.
    ///
    /// On the first converged step there is nothing to propagate from, so the
    /// whole window is filled with that density: the auxiliary starts on the
    /// Born-Oppenheimer surface and the recursion takes over from there.
    fn propagate_auxiliary(&mut self, snapshot: &Snapshot, points: usize, depth: usize) {
        let Ok(parameters) = xl_bomd::dissipation(points) else {
            return;
        };
        let converged: Option<Vec<&Array2<f64>>> = snapshot
            .channels
            .iter()
            .map(|channel| channel.matrix(self.target))
            .collect();
        let Some(converged) = converged else { return };

        if self.predictions.len() < 2 || self.predictions[0].len() != converged.len() {
            // Start the auxiliary on the converged density.
            let seed: Vec<Array2<f64>> = converged.iter().map(|m| (*m).clone()).collect();
            self.predictions = vec![seed; depth];
            return;
        }

        let mut next = Vec::with_capacity(converged.len());
        for (channel, density) in converged.iter().enumerate() {
            let history: Vec<Array2<f64>> = self
                .predictions
                .iter()
                .filter_map(|step| step.get(channel).cloned())
                .collect();
            match xl_bomd::propagate(&history, density, parameters) {
                Ok(advanced) => next.push(advanced),
                // A propagation that cannot run is recoverable: restart the
                // auxiliary from the converged density rather than abandon
                // the trajectory.
                Err(_) => {
                    let seed: Vec<Array2<f64>> =
                        converged.iter().map(|m| (*m).clone()).collect();
                    self.predictions = vec![seed; depth];
                    return;
                }
            }
        }
        self.predictions.insert(0, next);
        self.predictions.truncate(depth);
    }

    /// Whether the predicted densities still hold the electrons they should.
    ///
    /// `trace(P S)` is the electron count, and every stored density is a
    /// converged one carrying the right count. The coefficients of every
    /// scheme here sum to one, so any correct combination of them carries it
    /// too -- which makes a deviation a reliable signal that the prediction
    /// has gone wrong, rather than merely become inaccurate.
    fn electron_count_is_sane(
        &self,
        densities: &[Array2<f64>],
        context: &GuessContext<'_>,
    ) -> bool {
        let expected: f64 = context
            .channels
            .iter()
            .map(|spec| spec.occupied as f64 * spec.occupancy)
            .sum();
        if expected <= 0.0 {
            return true;
        }
        let predicted: f64 = densities
            .iter()
            .map(|density| {
                density
                    .iter()
                    .zip(context.overlap.iter())
                    .map(|(p, s)| p * s)
                    .sum::<f64>()
            })
            .sum();
        if !predicted.is_finite() {
            return false;
        }
        // See ELECTRON_COUNT_TOLERANCE: loose on purpose.
        (predicted - expected).abs() <= ELECTRON_COUNT_TOLERANCE * expected
    }

    /// A one-line description for the run header.
    pub fn describe(&self) -> String {
        if !self.is_active() {
            return "none (a fresh guess every step)".to_string();
        }
        // "propagated" and "extrapolated" are not interchangeable here: a
        // propagating scheme carries its own state forward and never
        // combines the stored converged matrices at all.
        let verb = if self.scheme.is_propagating() { "propagated by" } else { "extrapolated by" };
        format!("{} {verb} {}", self.target.name(), self.scheme.name())
    }
}

/// Which matrices the SCF should hand back after converging.
///
/// Lets the SCF store only what will be read: a trajectory using the density
/// target never pays to keep Fock matrices alive.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wants {
    pub density: bool,
    pub fock: bool,
    pub orbitals: bool,
    pub overlap: bool,
}

impl Wants {
    /// Whether the SCF needs to hand back anything at all.
    pub fn any(self) -> bool {
        self.density || self.fock || self.orbitals || self.overlap
    }
}
