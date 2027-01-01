//! Start vectors for TDDFT along an MD trajectory: quasi-time-reversible
//! extrapolation of the transition density. See Nottoli et al.,
//! J. Chem. Phys. 164, 154103 (2026), <https://doi.org/10.1063/5.0323068>.
//! The original preprint is <https://doi.org/10.26434/chemrxiv-2026-mqwxc>.
//!
//! At step `n` the followed root's `(X, Y)` is predicted from the `q` previous
//! ones and handed to the Davidson / Stratmann solver as its start vector.
//!
//! ```text
//! descriptor  d = Coulomb matrix (upper triangle, Z_I Z_J / R_IJ, 0.5 Z^2.4)
//! fit         alpha = argmin |(d_n + d_{n-q}) - sum_i alpha_i (d_{n-i} + d_{n-q+i})|^2 + eps^2 |alpha|^2
//! combine     T*_n = -T_{n-q} + sum_{i=1}^{q/2} alpha_i (T_{n-i} + T_{n-q+i})       (QTR, q even)
//! map         T_{i,n} = (C_n^T C_i) T_i (C_i^T C_n),   C = S^{1/2} C~ (Lowdin)      (strategy 1)
//! project     X = vir-occ block, Y^T = occ-vir block (the tangent space at D_n)
//! retract     v = (X/(1-l), Y/(1+l)),  |X|^2/(1-l)^2 - |Y|^2/(1+l)^2 = 1         (strategy 2)
//! ```
//!
//! The paper's equation 21 prints `T_{n-q+1}` where the fit (its eq. 20 and
//! the QTR letter, JPCL 14, 9721 (2023), eq. 3) has `T_{n-q+i}`; the latter
//! is used. Their defaults, also used here: Coulomb descriptor, q = 4,
//! eps = 1e-4. Parallel transport (their strategy 3) changed the iteration
//! count by ~1 % over strategy 2 and is not implemented.
//!
//! Transition densities are stored in the MO basis of their own frame,
//! `T = [[0, Y^T], [X, 0]]` (occupied first), together with that frame's
//! Lowdin coefficients, so a frame can be mapped into any later one. The
//! MO-basis `T` is not smooth along a trajectory (orbitals reorder, change
//! sign); the Lowdin-basis one is, which is why the map goes through it.

use anyhow::{ensure, Result};
use ndarray::{s, Array1, Array2};

/// Coulomb-matrix descriptor: upper triangle (diagonal included) of
/// `M_II = 0.5 Z_I^2.4`, `M_IJ = Z_I Z_J / R_IJ` (bohr).
pub fn coulomb_matrix_descriptor(charges: &[f64], positions_bohr: &[[f64; 3]]) -> Vec<f64> {
    let n = charges.len();
    let mut descriptor = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        descriptor.push(0.5 * charges[i].powf(2.4));
        for j in i + 1..n {
            let distance = (0..3).map(|k| (positions_bohr[i][k] - positions_bohr[j][k]).powi(2)).sum::<f64>().sqrt();
            descriptor.push(charges[i] * charges[j] / distance);
        }
    }
    descriptor
}

/// QTR coefficients from `q` previous descriptors (`history[0]` the oldest,
/// `history[q-1]` the newest) and the current one: `q/2` values (q even).
pub fn qtr_coefficients(history: &[Vec<f64>], current: &[f64], epsilon: f64) -> Result<Vec<f64>> {
    let q = history.len();
    ensure!(q >= 2 && q % 2 == 0, "QTR extrapolation needs an even number (>= 2) of previous frames, got {q}");
    ensure!(history.iter().all(|d| d.len() == current.len()), "descriptors of different length");
    let half = q / 2;
    // d_{n-i} is history[q - i]; d_{n-q} is history[0]; d_{n-q+i} is history[i].
    let target: Vec<f64> = current.iter().zip(&history[0]).map(|(a, b)| a + b).collect();
    let columns: Vec<Vec<f64>> =
        (1..=half).map(|i| history[q - i].iter().zip(&history[i]).map(|(a, b)| a + b).collect()).collect();
    // Normal equations (A^T A + eps^2 I) alpha = A^T b, a q/2 x q/2 system.
    let mut matrix = vec![vec![0.0; half]; half];
    let mut rhs = vec![0.0; half];
    for i in 0..half {
        rhs[i] = columns[i].iter().zip(&target).map(|(a, b)| a * b).sum();
        for j in 0..half {
            matrix[i][j] = columns[i].iter().zip(&columns[j]).map(|(a, b)| a * b).sum();
        }
        matrix[i][i] += epsilon * epsilon;
    }
    // Gaussian elimination with partial pivoting (q/2 is 1-3).
    for k in 0..half {
        let pivot = (k..half).max_by(|&a, &b| matrix[a][k].abs().total_cmp(&matrix[b][k].abs())).unwrap_or(k);
        matrix.swap(k, pivot);
        rhs.swap(k, pivot);
        ensure!(matrix[k][k].abs() > 1.0e-300, "singular QTR fit");
        for r in k + 1..half {
            let factor = matrix[r][k] / matrix[k][k];
            for c in k..half {
                matrix[r][c] -= factor * matrix[k][c];
            }
            rhs[r] -= factor * rhs[k];
        }
    }
    let mut alpha = vec![0.0; half];
    for r in (0..half).rev() {
        let partial: f64 = (r + 1..half).map(|c| matrix[r][c] * alpha[c]).sum();
        alpha[r] = (rhs[r] - partial) / matrix[r][r];
    }
    Ok(alpha)
}

/// `-T_{n-q} + sum_i alpha_i (T_{n-i} + T_{n-q+i})` for quantities already
/// expressed in the current frame (`frames[0]` the oldest).
pub fn qtr_combine(frames: &[Array2<f64>], alpha: &[f64]) -> Array2<f64> {
    let q = frames.len();
    let mut result = -&frames[0];
    for (index, &a) in alpha.iter().enumerate() {
        let i = index + 1;
        result.scaled_add(a, &frames[q - i]);
        result.scaled_add(a, &frames[i]);
    }
    result
}

/// `S^{1/2}` of a symmetric positive-definite overlap.
pub fn overlap_square_root(overlap: &Array2<f64>) -> Result<Array2<f64>> {
    use crate::numeric::linalg::{Backend, LinAlg};
    let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(overlap)?;
    ensure!(values.iter().all(|&v| v > 0.0), "overlap matrix is not positive definite");
    let roots = values.mapv(f64::sqrt);
    Ok(vectors.dot(&Array2::from_diag(&roots)).dot(&vectors.t()))
}

/// One stored frame: the MO-basis transition density of the followed root
/// per spin, `T = [[0, Y^T], [X, 0]]` with the occupied orbitals first, and
/// the Lowdin coefficients `C = S^{1/2} C~` of that frame per spin.
#[derive(Clone, Debug)]
pub struct TransitionFrame {
    pub transition: Vec<Array2<f64>>,
    pub lowdin: Vec<Array2<f64>>,
    pub occupied: Vec<usize>,
}

/// `T = [[0, Y^T], [X, 0]]` from `X`, `Y` given as `(n_virtual, n_occupied)`.
pub fn transition_from_amplitudes(x: &Array2<f64>, y: &Array2<f64>) -> Array2<f64> {
    let (virtuals, occupied) = x.dim();
    let n = occupied + virtuals;
    let mut t = Array2::<f64>::zeros((n, n));
    t.slice_mut(s![occupied.., ..occupied]).assign(x);
    t.slice_mut(s![..occupied, occupied..]).assign(&y.t());
    t
}

/// `(X, Y)` from the occupied-virtual blocks of an MO-basis `T`: the
/// orthogonal projection onto the tangent space at this frame (strategy 1).
pub fn amplitudes_from_transition(t: &Array2<f64>, occupied: usize) -> (Array2<f64>, Array2<f64>) {
    let x = t.slice(s![occupied.., ..occupied]).to_owned();
    let y = t.slice(s![..occupied, occupied..]).t().to_owned();
    (x, y)
}

/// A stored frame's `T` (spin `spin`) in the MO basis of the frame with
/// Lowdin coefficients `target`: `(C_n^T C_i) T_i (C_i^T C_n)`.
pub fn map_to_frame(frame: &TransitionFrame, spin: usize, target: &Array2<f64>) -> Array2<f64> {
    let overlap = target.t().dot(&frame.lowdin[spin]); // C_n^T C_i
    overlap.dot(&frame.transition[spin]).dot(&overlap.t())
}

/// The point on `{|X|^2 - |Y|^2 = 1}` closest to `(X, Y)` (strategy 2),
/// summed over spins: `X/(1-l)`, `Y/(1+l)` with `l` the root in `(-1, 1)` of
/// `a/(1-l)^2 - b/(1+l)^2 = 1`, which is unique there because the left side
/// rises monotonically from -inf to +inf. For TDA (`Y = 0`) this is the
/// normalisation of `X`. `None` when the norm cannot be made positive.
pub fn retract_to_hyperboloid(x: &mut [Array2<f64>], y: &mut [Array2<f64>]) -> Option<f64> {
    let a: f64 = x.iter().map(|m| m.iter().map(|v| v * v).sum::<f64>()).sum();
    let b: f64 = y.iter().map(|m| m.iter().map(|v| v * v).sum::<f64>()).sum();
    if a <= 0.0 {
        return None;
    }
    let f = |l: f64| a / (1.0 - l).powi(2) - b / (1.0 + l).powi(2) - 1.0;
    let (mut low, mut high) = (-1.0 + 1.0e-15, 1.0 - 1.0e-15);
    let mut l = 0.0_f64;
    for _ in 0..200 {
        let value = f(l);
        if value.abs() < 1.0e-15 {
            break;
        }
        if value > 0.0 {
            high = l;
        } else {
            low = l;
        }
        let derivative = 2.0 * a / (1.0 - l).powi(3) + 2.0 * b / (1.0 + l).powi(3);
        let newton = l - value / derivative;
        l = if newton > low && newton < high { newton } else { 0.5 * (low + high) };
        if high - low < 1.0e-16 {
            break;
        }
    }
    for m in x.iter_mut() {
        m.mapv_inplace(|v| v / (1.0 - l));
    }
    for m in y.iter_mut() {
        m.mapv_inplace(|v| v / (1.0 + l));
    }
    Some(l)
}

/// The metric overlap `sum_s (X_s . X'_s - Y_s . Y'_s)` of two amplitude
/// sets in the same frame: about +1 for the same state with the same phase,
/// -1 for a flipped phase (the paper's eq. 23).
pub fn metric_overlap(x: &[Array2<f64>], y: &[Array2<f64>], x2: &[Array2<f64>], y2: &[Array2<f64>]) -> f64 {
    let dot = |a: &Array2<f64>, b: &Array2<f64>| a.iter().zip(b.iter()).map(|(p, q)| p * q).sum::<f64>();
    x.iter().zip(x2).map(|(a, b)| dot(a, b)).sum::<f64>() - y.iter().zip(y2).map(|(a, b)| dot(a, b)).sum::<f64>()
}

/// Predicts `(X, Y)` per spin at the frame with Lowdin coefficients
/// `current` (per spin) from `frames` (oldest first) and QTR `alpha`:
/// map, combine, project (strategy 1), retract (strategy 2).
pub fn predict(frames: &[TransitionFrame], alpha: &[f64], current: &[Array2<f64>], occupied: &[usize]) -> Option<(Vec<Array2<f64>>, Vec<Array2<f64>>)> {
    let spins = current.len();
    let mut xs = Vec::with_capacity(spins);
    let mut ys = Vec::with_capacity(spins);
    for spin in 0..spins {
        let mapped: Vec<Array2<f64>> = frames.iter().map(|frame| map_to_frame(frame, spin, &current[spin])).collect();
        let combined = qtr_combine(&mapped, alpha);
        let (x, y) = amplitudes_from_transition(&combined, occupied[spin]);
        xs.push(x);
        ys.push(y);
    }
    retract_to_hyperboloid(&mut xs, &mut ys)?;
    Some((xs, ys))
}

/// Unused helper kept for diagnostics: the norm `sum |X|^2 - |Y|^2`.
pub fn hyperboloid_norm(x: &[Array2<f64>], y: &[Array2<f64>]) -> f64 {
    let square = |m: &Array2<f64>| m.iter().map(|v| v * v).sum::<f64>();
    x.iter().map(square).sum::<f64>() - y.iter().map(square).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quantity that is exactly linear in the descriptor along a straight
    /// line is reproduced exactly; the QTR fit finds the line.
    #[test]
    fn qtr_reproduces_a_linear_trajectory() {
        let descriptor = |t: f64| vec![1.0 + 0.3 * t, 2.0 - 0.1 * t, 0.5 + 0.05 * t];
        let history: Vec<Vec<f64>> = (0..4).map(|k| descriptor(k as f64)).collect();
        let alpha = qtr_coefficients(&history, &descriptor(4.0), 1.0e-8).unwrap();
        let frames: Vec<Array2<f64>> = (0..4).map(|k| Array2::from_elem((2, 2), 3.0 + 0.7 * k as f64)).collect();
        let predicted = qtr_combine(&frames, &alpha);
        assert!((predicted[(0, 0)] - (3.0 + 0.7 * 4.0)).abs() < 1.0e-6, "{}", predicted[(0, 0)]);
    }

    /// The retraction lands on the hyperboloid and moves a point already on
    /// it nowhere.
    #[test]
    fn retraction_lands_on_the_hyperboloid() {
        let mut x = vec![Array2::from_shape_vec((2, 2), vec![0.9, 0.3, -0.2, 0.1]).unwrap()];
        let mut y = vec![Array2::from_shape_vec((2, 2), vec![0.1, 0.05, 0.0, -0.02]).unwrap()];
        retract_to_hyperboloid(&mut x, &mut y).unwrap();
        assert!((hyperboloid_norm(&x, &y) - 1.0).abs() < 1.0e-12);
        let (x0, y0) = (x.clone(), y.clone());
        let l = retract_to_hyperboloid(&mut x, &mut y).unwrap();
        assert!(l.abs() < 1.0e-12);
        assert!((&x[0] - &x0[0]).iter().all(|v| v.abs() < 1.0e-12) && (&y[0] - &y0[0]).iter().all(|v| v.abs() < 1.0e-12));
    }

    /// Mapping between two frames with the same Lowdin coefficients is the
    /// identity; with permuted orbitals it follows the permutation.
    #[test]
    fn mapping_follows_an_orbital_reordering() {
        let x = Array2::from_shape_vec((2, 1), vec![0.8, 0.6]).unwrap();
        let y = Array2::zeros((2, 1));
        let lowdin = Array2::<f64>::eye(3);
        let frame = TransitionFrame { transition: vec![transition_from_amplitudes(&x, &y)], lowdin: vec![lowdin.clone()], occupied: vec![1] };
        let same = map_to_frame(&frame, 0, &lowdin);
        assert_eq!(amplitudes_from_transition(&same, 1).0, x);
        // swap the two virtual orbitals in the target frame
        let mut swapped = Array2::<f64>::zeros((3, 3));
        swapped[(0, 0)] = 1.0;
        swapped[(1, 2)] = 1.0;
        swapped[(2, 1)] = 1.0;
        let moved = map_to_frame(&frame, 0, &swapped);
        let (x_moved, _) = amplitudes_from_transition(&moved, 1);
        assert!((x_moved[(0, 0)] - 0.6).abs() < 1e-14 && (x_moved[(1, 0)] - 0.8).abs() < 1e-14);
    }
}

/// What happened to the followed root at one MD step, for the per-step line.
#[derive(Clone, Copy, Debug)]
pub struct StepReport {
    pub extrapolated: bool,
    /// `|metric overlap|` of the followed root with its prediction (1 = same
    /// state), `None` without a prediction.
    pub overlap: Option<f64>,
    /// The history was cleared: the followed root changed character.
    pub restarted: bool,
}

/// The transition densities of the last `depth` MD steps, carried on the
/// molecule (like the SCF guess history) so that the excited-state driver can
/// predict the next start vectors and record the converged ones.
#[derive(Debug)]
pub struct TransitionGuessHistory {
    /// `q`, even.
    pub depth: usize,
    /// Tikhonov `eps` of the QTR fit.
    pub epsilon: f64,
    /// Use the prediction as start vectors (`false`: track and report only,
    /// the reference for measuring the gain).
    pub extrapolate: bool,
    /// `|overlap|` below which the followed root counts as a different state.
    pub character_threshold: f64,
    descriptors: std::collections::VecDeque<Vec<f64>>,
    /// Per stored step: one frame per root `0..=followed`.
    frames: std::collections::VecDeque<Vec<TransitionFrame>>,
    /// The prediction made for the step in progress, per root, `(X, Y)` per spin.
    pending: Option<Vec<(Vec<Array2<f64>>, Vec<Array2<f64>>)>>,
}

pub type SharedTransitionGuessHistory = std::sync::Arc<std::sync::Mutex<TransitionGuessHistory>>;

impl TransitionGuessHistory {
    pub fn new(depth: usize, epsilon: f64, extrapolate: bool) -> Self {
        Self {
            depth,
            epsilon,
            extrapolate,
            character_threshold: 0.5,
            descriptors: Default::default(),
            frames: Default::default(),
            pending: None,
        }
    }

    pub fn shared(self) -> SharedTransitionGuessHistory {
        std::sync::Arc::new(std::sync::Mutex::new(self))
    }

    /// Predicted `(X, Y)` per spin for roots `0..roots` at this frame, or
    /// `None` until `depth` steps are stored (or when a fit fails). Kept
    /// internally for [`Self::record`] whether or not it is used as a guess.
    pub fn predict(&mut self, descriptor: &[f64], lowdin: &[Array2<f64>], occupied: &[usize], roots: usize) -> Option<Vec<(Vec<Array2<f64>>, Vec<Array2<f64>>)>> {
        self.pending = None;
        if self.frames.len() < self.depth || self.frames.iter().any(|step| step.len() < roots) {
            return None;
        }
        let history: Vec<Vec<f64>> = self.descriptors.iter().cloned().collect();
        let alpha = qtr_coefficients(&history, descriptor, self.epsilon).ok()?;
        let mut predictions = Vec::with_capacity(roots);
        for root in 0..roots {
            let frames: Vec<TransitionFrame> = self.frames.iter().map(|step| step[root].clone()).collect();
            predictions.push(predict(&frames, &alpha, lowdin, occupied)?);
        }
        self.pending = Some(predictions.clone());
        Some(predictions)
    }

    /// Stores the converged `(X, Y)` per spin of roots `0..=followed`,
    /// aligning each root's phase with its prediction (or with the previous
    /// step mapped into this frame); clears the history first when the
    /// followed root's overlap shows a change of character.
    pub fn record(
        &mut self,
        descriptor: Vec<f64>,
        lowdin: Vec<Array2<f64>>,
        occupied: Vec<usize>,
        mut roots: Vec<(Vec<Array2<f64>>, Vec<Array2<f64>>)>,
        followed: usize,
    ) -> StepReport {
        let extrapolated = self.pending.is_some() && self.extrapolate;
        // References in this frame: the prediction, else the previous step mapped here.
        let references: Option<Vec<(Vec<Array2<f64>>, Vec<Array2<f64>>)>> = self.pending.take().or_else(|| {
            self.frames.back().map(|step| {
                step.iter()
                    .map(|frame| {
                        let mut xs = Vec::new();
                        let mut ys = Vec::new();
                        for spin in 0..lowdin.len() {
                            let (x, y) = amplitudes_from_transition(&map_to_frame(frame, spin, &lowdin[spin]), occupied[spin]);
                            xs.push(x);
                            ys.push(y);
                        }
                        (xs, ys)
                    })
                    .collect()
            })
        });
        let mut overlap = None;
        let mut restarted = false;
        if let Some(references) = references {
            for (index, (x, y)) in roots.iter_mut().enumerate() {
                let Some((rx, ry)) = references.get(index) else { continue };
                let raw = metric_overlap(x, y, rx, ry);
                let scale = (hyperboloid_norm(x, y) * hyperboloid_norm(rx, ry)).abs().sqrt().max(f64::MIN_POSITIVE);
                if raw < 0.0 {
                    x.iter_mut().for_each(|m| m.mapv_inplace(|v| -v));
                    y.iter_mut().for_each(|m| m.mapv_inplace(|v| -v));
                }
                if index == followed {
                    let value = raw.abs() / scale;
                    overlap = Some(value);
                    if value < self.character_threshold {
                        restarted = true;
                    }
                }
            }
        }
        if restarted {
            self.frames.clear();
            self.descriptors.clear();
        }
        let frames: Vec<TransitionFrame> = roots
            .into_iter()
            .map(|(xs, ys)| TransitionFrame {
                transition: xs.iter().zip(&ys).map(|(x, y)| transition_from_amplitudes(x, y)).collect(),
                lowdin: lowdin.clone(),
                occupied: occupied.clone(),
            })
            .collect();
        self.frames.push_back(frames);
        self.descriptors.push_back(descriptor);
        while self.frames.len() > self.depth {
            self.frames.pop_front();
            self.descriptors.pop_front();
        }
        StepReport { extrapolated, overlap, restarted }
    }
}

/// The descriptor and the Lowdin coefficients `S^{1/2} C~` of the current
/// geometry (one spin).
pub fn current_frame(molecule: &crate::molecule::Molecule, overlap: &Array2<f64>, coefficients: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>)> {
    let charges: Vec<f64> = molecule.atom.iter().map(|atom| atom.nproton as f64).collect();
    let positions: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
    let descriptor = coulomb_matrix_descriptor(&charges, &positions);
    Ok((descriptor, overlap_square_root(overlap)?.dot(coefficients)))
}

/// Start-vector columns in the solver layout (`i * n_virtual + a`, spins
/// concatenated): `X` per root for TDA, `X+Y` and `X-Y` per root otherwise.
pub fn start_vectors(predicted: &[(Vec<Array2<f64>>, Vec<Array2<f64>>)], tamm_dancoff: bool) -> Array2<f64> {
    let flatten = |blocks: &[Array2<f64>]| -> Vec<f64> { blocks.iter().flat_map(|m| m.t().iter().copied().collect::<Vec<_>>()).collect() };
    let mut columns: Vec<Vec<f64>> = Vec::new();
    for (x, y) in predicted {
        if tamm_dancoff {
            columns.push(flatten(x));
        } else {
            let plus: Vec<Array2<f64>> = x.iter().zip(y).map(|(a, b)| a + b).collect();
            let minus: Vec<Array2<f64>> = x.iter().zip(y).map(|(a, b)| a - b).collect();
            columns.push(flatten(&plus));
            columns.push(flatten(&minus));
        }
    }
    let rows = columns.first().map_or(0, Vec::len);
    Array2::from_shape_fn((rows, columns.len()), |(r, c)| columns[c][r])
}

/// Excitation energy below which excited-state MD warns of a crossing with
/// the ground state.
pub const CROSSING_WARNING_EV: f64 = 0.5;

/// The per-step line of excited-state MD.
pub fn print_step(root: usize, excitation_energy: f64, iterations: usize, seconds: f64, report: &StepReport) {
    const HARTREE_TO_EV: f64 = 27.211_386_245_988;
    println!(
        "  TDDFT root {}: omega = {:.6} eV, {iterations} iterations, {seconds:.3} s, start {}{}{}",
        root + 1,
        excitation_energy * HARTREE_TO_EV,
        if report.extrapolated { "extrapolated (QTR)" } else { "gap unit vectors" },
        report.overlap.map_or(String::new(), |o| format!(
            ", |overlap| with {} {o:.4}",
            if report.extrapolated { "prediction" } else { "previous step" }
        )),
        if report.restarted { "  -- character changed: extrapolation history restarted" } else { "" }
    );
    if excitation_energy * HARTREE_TO_EV < CROSSING_WARNING_EV {
        println!(
            "  WARNING: omega = {:.3} eV < {CROSSING_WARNING_EV} eV: the trajectory is approaching a crossing with the ground \
             state, where adiabatic TDDFT (and the ground-state SCF) break down; energy conservation and the forces \
             are no longer reliable (NH2 D1: dE jumps from 5e-5 to 1e-3 Eh below 0.3 eV)",
            excitation_energy * HARTREE_TO_EV
        );
    }
}
