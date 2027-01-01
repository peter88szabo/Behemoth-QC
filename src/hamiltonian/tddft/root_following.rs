//! Follow one state or a two-state MECI subspace using transition densities.
//! A fixed initial anchor makes rejected trials and displacement order
//! irrelevant. A unique state must be isolated from unresolved neighbours.
//! A MECI pair can rotate internally but must be isolated as a span.
//! Optional reference files carry the same anchor across separate runs.
use anyhow::{ensure, Result};
use ndarray::Array2;
use std::sync::{Arc, Mutex};

use super::state_overlap::{mixed_ao_overlap, ResponseWavefunction};

#[path = "root_reference.rs"]
mod reference;
#[path = "root_subspace.rs"]
mod subspace;
#[cfg(test)]
#[path = "root_following_tests.rs"]
mod workflow_tests;

/// Shared state belongs to one geometry workflow, never a global variable.
pub type SharedRootFollowing = Arc<Mutex<RootFollowing>>;

/// Positive-metric transition-density matching, with a persistent anchor.
/// `ResponseWavefunction` is used as a container here: amplitudes are X for TDA and X+Y for coupled response.
#[derive(Clone, Debug)]
pub struct RootFollowing {
    anchor: Option<ResponseWavefunction>,
    pair: Option<([usize; 2], bool)>,
    window: Option<usize>,
    files: Option<reference::Files>,
    pub minimum_overlap: f64,
    pub minimum_margin: f64,
    /// Last successful zero-based index and absolute normalized overlap.
    pub last_selection: Option<(usize, f64)>,
    /// Sign of the normalized one-state transition-density overlap with the
    /// anchor. A dipole difference must remove the arbitrary orbital phase.
    pub(crate) phase: f64,
}

impl RootFollowing {
    /// New single-state tracker. Thresholds refer to unit positive-metric
    /// overlaps, independently of the sign choice of the response solver.
    pub fn shared() -> SharedRootFollowing {
        Arc::new(Mutex::new(Self {
            anchor: None,
            minimum_overlap: 0.5,
            minimum_margin: 0.05,
            last_selection: None,
            phase: 1.0,
            pair: None,
            window: None,
            files: None,
        }))
    }

    /// Build a joint tracker for two zero-based initial state labels. Both
    /// evaluators must use this same handle. In energy-order mode the two
    /// reference indices also define the order of the selected pair.
    pub fn intersection(
        first: usize,
        second: usize,
        follow_labels: bool,
    ) -> Result<SharedRootFollowing> {
        ensure!(first != second, "the two MECI labels must be distinct");
        let tracker = Self::shared();
        tracker
            .lock()
            .map_err(|_| anyhow::anyhow!("root-following state poisoned"))?
            .pair = Some(([first.min(second), first.max(second)], follow_labels));
        Ok(tracker)
    }

    /// Attach explicit reference-file controls. Repeated construction of
    /// evaluators for the same workflow (e.g. Opt + Freq) is idempotent.
    /// A shared tracker must never change its electronic model in flight.
    pub fn configure(
        &mut self,
        model: String,
        read: Option<String>,
        write: Option<String>,
    ) -> Result<()> {
        ensure!(
            read.is_none() || write.is_none(),
            "choose either TDDFT follow_read or follow_write"
        );
        let config = reference::Files { model, read, write };
        if let Some(old) = &self.files {
            ensure!(
                old == &config,
                "inconsistent settings on a shared state-following reference"
            );
        } else {
            self.files = Some(config);
        }
        Ok(())
    }

    /// Follow character using the supplied window only. For gradient solves
    /// use `select_response` as it also checks the excitation-energy gaps.
    pub fn select(&mut self, current: ResponseWavefunction, requested: usize) -> Result<usize> {
        let window = current.roots.len();
        self.identify(current, requested, window, None)
    }

    /// A single immutable reference is shared by all trial geometries,
    /// restarts and finite-difference displacements. In a MECI search it
    /// contains two states and both labels are matched in the same solve.
    /// When present, one extra root outside the user window guards its edge.
    fn identify(
        &mut self,
        current: ResponseWavefunction,
        requested: usize,
        window: usize,
        spectrum: Option<(&[f64], f64)>,
    ) -> Result<usize> {
        validate_frame(&current)?;
        ensure!(
            requested < window && window <= current.roots.len(),
            "requested root is outside the solved root window"
        );
        ensure!(
            self.minimum_overlap.is_finite()
                && self.minimum_overlap > 0.0
                && self.minimum_overlap <= 1.0
                && self.minimum_margin.is_finite()
                && self.minimum_margin >= 0.0
                && self.minimum_margin < 1.0,
            "invalid root-following overlap thresholds"
        );
        let (labels, channel) = match self.pair {
            Some((ids, _)) => {
                ensure!(
                    ids.contains(&requested) && ids[1] < window,
                    "MECI requires both roots inside the solved window"
                );
                (ids.to_vec(), usize::from(requested == ids[1]))
            }
            None => (vec![requested], 0),
        };
        if self.anchor.is_none() {
            if let Some(files) = &self.files {
                if let Some(input) = &files.read {
                    let (loaded, prior_window) =
                        reference::read(input, &files.model, &current, &labels, window)?;
                    self.window = Some(prior_window);
                    self.anchor = Some(loaded);
                    println!("  TDDFT reference restored from {input}");
                }
            }
        }
        ensure!(
            self.window.is_none_or(|n| n <= window),
            "state following cannot narrow the original solved root window"
        );
        let mut phase = 1.0;
        let (chosen, score) = if let Some(anchor) = &self.anchor {
            if let Some((_, track_labels)) = self.pair {
                let (pair, score) = subspace::select_pair(
                    anchor,
                    &current,
                    self.minimum_overlap,
                    self.minimum_margin,
                    track_labels,
                )?;
                (pair.to_vec(), score)
            } else {
                let scores = transition_overlaps(anchor, &current)?;
                let k = select_score(&scores, self.minimum_overlap, self.minimum_margin)?;
                phase = scores[k].signum();
                (vec![k], scores[k].abs())
            }
        } else {
            (labels.clone(), 1.0)
        };
        ensure!(chosen.iter().all(|&k|k<window),"reference character moved outside the requested window of {window} roots. Increase @tddft roots");
        if let Some((energies, resolution)) = spectrum {
            ensure!(
                energies.len() == current.roots.len(),
                "inconsistent root and excitation counts in TDDFT tracking"
            );
            subspace::isolated(energies, &chosen, resolution)?;
        }
        if self.anchor.is_none() {
            let mut anchor = current;
            anchor.roots = labels.iter().map(|&i| anchor.roots[i].clone()).collect();
            if anchor.roots.len() == 2 {
                subspace::validate_pair(&anchor)?;
            }
            if let Some(files) = &self.files {
                if let Some(output) = &files.write {
                    reference::write(output, &files.model, &anchor, &labels, window)?;
                    println!("  Saved initial TDDFT reference to {output}");
                }
            }
            self.window = Some(window);
            self.anchor = Some(anchor);
        }
        self.phase = phase;
        self.last_selection = Some((chosen[channel], score));
        Ok(chosen[channel])
    }
}

/// Choose a unique state; a nearly degenerate rotated pair needs a subspace
/// treatment rather than an arbitrary index selected by roundoff.
fn select_score(scores: &[f64], minimum: f64, margin: f64) -> Result<usize> {
    ensure!(
        !scores.is_empty() && scores.iter().all(|v| v.is_finite()),
        "invalid transition-density overlaps"
    );
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].abs().total_cmp(&scores[a].abs()));
    let best = scores[order[0]].abs();
    ensure!(best>=minimum, "root following lost the reference character (best overlap {best:.6}, required {minimum:.6}); increase the solved root window or inspect/restart from a suitable reference");
    if order.len() > 1 {
        let gap = best - scores[order[1]].abs();
        ensure!(gap>margin, "ambiguous root following (overlap margin {gap:.6}, required > {margin:.6}); individual roots cannot be identified reliably");
    }
    Ok(order[0])
}

/// Check shape and normalization assumptions before cross-geometry products.
/// MO coefficients must be orthonormal in each geometry's own AO metric,
/// as supplied by the converged response drivers.
fn validate_frame(frame: &ResponseWavefunction) -> Result<()> {
    let spins = frame.occupied.len();
    ensure!(
        (spins == 1 || spins == 2) && frame.virtuals.len() == spins && !frame.roots.is_empty(),
        "invalid transition-density spin/root dimensions"
    );
    ensure!(
        frame
            .occupied
            .iter()
            .chain(&frame.virtuals)
            .all(|c| c.iter().all(|v| v.is_finite())),
        "non-finite orbitals in transition-density tracking"
    );
    for root in &frame.roots {
        ensure!(
            root.len() == spins,
            "inconsistent transition-density spin blocks"
        );
        let mut norm = 0.0;
        for (s, x) in root.iter().enumerate() {
            ensure!(
                frame.occupied[s].nrows() == frame.virtuals[s].nrows()
                    && x.dim() == (frame.occupied[s].ncols(), frame.virtuals[s].ncols())
                    && x.iter().all(|v| v.is_finite()),
                "invalid transition-density shape/values"
            );
            norm += x.iter().map(|v| v * v).sum::<f64>();
        }
        ensure!(
            (norm - 1.0).abs() < 1e-8,
            "transition density must have unit positive norm, got {norm}"
        );
    }
    Ok(())
}

/// Hilbert-Schmidt overlap of oriented particle-hole transition densities:
/// `sum_s sum_ia,jb A_s[ia] B_s[jb] <i|j'> <a|b'>`.
/// The mixed AO overlap uses the actual Gaussian centers of both geometries,
/// with spherical transformations on the appropriate side. Thus arbitrary MO
/// signs and occupied/virtual rotations cancel. X+Y is a response transition
/// density, not an excited-state wavefunction; this is not a many-body overlap.
pub fn transition_overlaps(
    anchor: &ResponseWavefunction,
    current: &ResponseWavefunction,
) -> Result<Vec<f64>> {
    ensure!(
        anchor.roots.len() == 1,
        "a single-state reference must contain exactly one transition density"
    );
    Ok(overlap_matrix(anchor, current)?.row(0).to_vec())
}

/// Compute all signed overlaps for a one- or two-state reference. Transform
/// each current spin density once, then contract it against every anchor.
/// Check AO dimensions before ndarray products to return a useful restart
/// error instead of panicking on mismatched basis representations.
fn overlap_matrix(
    anchor: &ResponseWavefunction,
    current: &ResponseWavefunction,
) -> Result<Array2<f64>> {
    validate_frame(anchor)?;
    validate_frame(current)?;
    ensure!(
        anchor.occupied.len() == current.occupied.len(),
        "inconsistent spin channels in root following"
    );
    let ao = mixed_ao_overlap(anchor, current)?;
    let mut scores = Array2::<f64>::zeros((anchor.roots.len(), current.roots.len()));
    for spin in 0..anchor.occupied.len() {
        ensure!(
            ao.dim()
                == (
                    anchor.occupied[spin].nrows(),
                    current.occupied[spin].nrows()
                ),
            "incompatible AO dimensions in state following"
        );
        let occupied = anchor.occupied[spin]
            .t()
            .dot(&ao.dot(&current.occupied[spin]));
        let virtuals = anchor.virtuals[spin]
            .t()
            .dot(&ao.dot(&current.virtuals[spin]));
        for (j, root) in current.roots.iter().enumerate() {
            let mapped = occupied.dot(&root[spin]).dot(&virtuals.t());
            for (i, old) in anchor.roots.iter().enumerate() {
                scores[(i, j)] += old[spin]
                    .iter()
                    .zip(mapped.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
            }
        }
    }
    ensure!(
        scores.iter().all(|v| v.is_finite() && v.abs() <= 1.00001),
        "invalid normalized transition overlap"
    );
    Ok(scores)
}

/// Pick a state using the solved excitation energies (Hartree) in addition
/// to the amplitudes. Both gradients use one additional outside state when
/// possible. This checks for a crossing just beyond the requested window.
/// Energies separated by less than twice the solver tolerance (or 1e-9 Eh)
/// are treated as unresolved for a single-state derivative.
pub fn select_response(
    tracker: &SharedRootFollowing,
    frame: ResponseWavefunction,
    requested: usize,
    energies: impl Iterator<Item = f64>,
    options: &super::ExactResponseOptions,
) -> Result<usize> {
    let energies = energies.take(frame.roots.len()).collect::<Vec<_>>();
    let window = options
        .number_of_roots
        .unwrap_or(requested + 1)
        .min(frame.roots.len());
    let resolution = (2.0 * options.gradient_response_tolerance).max(1e-9);
    let mut tracker = tracker
        .lock()
        .map_err(|_| anyhow::anyhow!("root-following state poisoned"))?;
    let root = tracker.identify(frame, requested, window, Some((&energies, resolution)))?;
    let kind = if tracker.pair.is_some() {
        "MECI subspace"
    } else {
        "transition density"
    };
    println!(
        "  State tracking, initial {} -> current {} ({kind} overlap {:.6}, search window {window})",
        requested + 1,
        root + 1,
        tracker.last_selection.unwrap().1
    );
    Ok(root)
}

/// Driver adapter: lock the workflow-local reference, select and report the
/// current energy-order index. Failed matching propagates before a gradient
/// from the wrong electronic state can reach the optimizer.
pub fn select(
    tracker: &SharedRootFollowing,
    frame: ResponseWavefunction,
    requested: usize,
) -> Result<usize> {
    let mut tracker = tracker
        .lock()
        .map_err(|_| anyhow::anyhow!("root-following state poisoned"))?;
    let root = tracker.select(frame, requested)?;
    println!(
        "  Transition-density root following: state {}, initial-reference overlap {:.6}",
        root + 1,
        tracker.last_selection.unwrap().1
    );
    Ok(root)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selection_is_phase_invariant_and_refuses_lost_or_ambiguous_character() {
        assert_eq!(select_score(&[0.01, -0.97, 0.12], 0.5, 0.05).unwrap(), 1);
        assert!(select_score(&[0.1, 0.2], 0.5, 0.05).is_err());
        assert!(select_score(&[0.71, -0.70], 0.5, 0.05).is_err());
        assert!(select_score(&[f64::NAN], 0.5, 0.05).is_err());
    }

    /// Real Gaussian mixed overlaps, with independently rotated occupied and
    /// virtual orbital gauges, must retain state identity after reordering.
    #[test]
    fn gaussian_overlap_tracks_reordered_states_through_orbital_gauge_changes() {
        use crate::hamiltonian::hartree_fock::{
            restricted_hartree_fock, RhfBasisRepresentation, RhfOptions,
        };
        use crate::molecule::Molecule;
        let mut molecule = Molecule::new(
            "\
O 0 0 0
H 0 -.757 .587
H 0 .757 .587",
        )
        .basis("sto-3g");
        let options = RhfOptions {
            verbosity: 0,
            basis_representation: RhfBasisRepresentation::Spherical,
            ..RhfOptions::default()
        };
        let hf = restricted_hartree_fock(&mut molecule, &options).unwrap();
        let (occ, vir) = super::super::state_overlap::split_orbitals(
            &hf.molecular_orbitals,
            hf.occupied_orbitals,
        );
        let mut x = Array2::zeros((occ.ncols(), vir.ncols()));
        x[(0, 0)] = 1.0;
        let mut y = x.clone();
        y[(0, 0)] = 0.0;
        y[(1, 1)] = 1.0;
        let first = ResponseWavefunction::new(
            vec![occ.clone()],
            vec![vir.clone()],
            vec![vec![x.clone()], vec![y.clone()]],
            &molecule,
            true,
        );
        let tracker = RootFollowing::shared();
        assert_eq!(tracker.lock().unwrap().select(first, 0).unwrap(), 0);
        let mut u = Array2::<f64>::eye(occ.ncols());
        let (s, c) = 0.37f64.sin_cos();
        u[(0, 0)] = c;
        u[(1, 1)] = c;
        u[(0, 1)] = -s;
        u[(1, 0)] = s;
        let mut v = Array2::<f64>::eye(vir.ncols());
        v[(0, 0)] = -1.0;
        let roots = vec![vec![u.t().dot(&y).dot(&v)], vec![-u.t().dot(&x).dot(&v)]];
        let current =
            ResponseWavefunction::new(vec![occ.dot(&u)], vec![vir.dot(&v)], roots, &molecule, true);
        assert_eq!(
            tracker.lock().unwrap().select(current.clone(), 0).unwrap(),
            1
        );
        assert!((tracker.lock().unwrap().last_selection.unwrap().1 - 1.0).abs() < 1e-8);
        // Repeating a geometry is independent of the last returned index.
        assert_eq!(tracker.lock().unwrap().select(current, 1).unwrap(), 1);
    }
}
