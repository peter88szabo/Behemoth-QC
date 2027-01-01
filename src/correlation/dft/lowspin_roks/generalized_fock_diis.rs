//! Algorithm I: Kowalczyk's unified generalized-Fock SCF with DIIS.
//!
//! Reference: T. Kowalczyk, T. Tsuchimochi, P.-T. Chen, L. Top, T. Van
//! Voorhis, "Excitation energies and Stokes shifts from a restricted
//! open-shell Kohn-Sham approach", J. Chem. Phys. 138, 164101 (2013),
//! doi:10.1063/1.4801790.
//!
//! # What this solver does that SGM does not
//!
//! SGM ([`super::sgm`]) treats the ROKS orbital gradient as an object to
//! zero, with no reference to any particular SCF operator. This solver
//! instead builds one Hermitian generalized Kohn-Sham matrix per iteration
//! whose stationarity is *equivalent* to the ROKS orbital gradient vanishing,
//! and diagonalizes it with ordinary DIIS-accelerated SCF machinery. When it
//! converges it is far cheaper per iteration (one diagonalization, no
//! finite-difference Hessian-vector products), but it depends on choosing a
//! plausible operator and on tracking which eigenvector belongs to which
//! occupation class from one iteration to the next -- neither of which SGM
//! needs. This is exactly why the implementation notes recommend SGM as the
//! correctness reference and this solver as the production fast path,
//! validated by agreement between the two.
//!
//! # The block operator (Eq. 12 of the notes)
//!
//! In the MO basis ordered by occupation class, the block for two *different*
//! occupied classes `A != B` is `F_A - F_B`; the block between an occupied
//! class and the virtual space is just `F_A`; a class's own diagonal block is
//! `F_A` directly (not a difference); and the virtual-virtual block is the
//! arbitrary but conventional choice `F_c` (any Hermitian choice there is
//! equally valid, since virtual-virtual rotations are redundant and do not
//! affect the energy).
//!
//! Building this by a single "difference of two operators" formula per matrix
//! *element* is a trap: naively using `G(class of row) - G(class of column)`
//! is antisymmetric under swapping which index is queried first, which
//! cannot be right for a matrix that must be Hermitian. The construction
//! actually used here fills entire class-by-class blocks at once (each block
//! is a well-defined symmetric-matrix slice, not a per-element formula), which
//! is symmetric by construction and needs no post-hoc symmetrization.
//!
//! # Why DIIS needs the AO basis
//!
//! Extrapolating matrices only makes sense when their matrix elements refer to
//! the *same* basis vectors from one iteration to the next. The orbitals
//! themselves change every iteration, so a "current MO basis" operator from
//! iteration `i` and one from iteration `i+1` are not comparable term by term.
//! The one basis that never changes is the fixed AO basis, so every operator
//! is back-transformed there (Eq. 11, `F_eff^AO = S C F^S C^T S`) before it
//! enters the DIIS history, using the AO Fock's flattened elements as the
//! extrapolated vector and this module's own exact orbital gradient (whose
//! indexing is fixed by the shell classes, not by the current orbitals) as
//! the DIIS error vector -- exactly the substitution the notes recommend
//! ("numerically, the orbital gradient is the clearer residual to store in
//! DIIS").
//!
//! # State tracking: why Aufbau ordering is wrong here
//!
//! Diagonalizing the extrapolated operator returns eigenvectors in eigenvalue
//! order, which has no reason to match the fixed closed/open/virtual slot
//! order this module relies on throughout. Eigenvectors are instead assigned
//! to slots by maximum overlap with a reference orbital set (IMOM: the
//! initial target orbitals, fixed for the whole run; MOM: the previous
//! iteration's orbitals) using a greedy largest-overlap-first matching. This
//! is an approximation to the optimal (Hungarian) assignment the notes
//! recommend for closely spaced candidates; it is documented as such rather
//! than silently presented as exact.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};

use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::solver::diis::Diis;

use super::evaluator::{determinant, RoksEvaluation};
use super::spec::{RoksStateSpec, ShellClass};

/// Which reference orbitals new eigenvectors are matched against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateTracking {
    /// Always match against the initial target orbitals. Slower to drift
    /// into an unrelated state than MOM, but can oscillate if the true
    /// solution has moved far from the initial guess.
    Imom,
    /// Match against the immediately preceding iteration's orbitals. Cheaper
    /// to follow a moving solution, but can drift step by step into the
    /// ground state without any single step looking unreasonable.
    Mom,
}

/// Tunable parameters for the generalized-Fock DIIS solver.
#[derive(Clone, Copy, Debug)]
pub struct GfDiisOptions {
    pub max_iterations: usize,
    /// Convergence threshold on the largest nonredundant orbital-gradient
    /// component -- the same quantity SGM converges, so the two solvers can
    /// be compared on equal terms.
    pub gradient_tolerance: f64,
    /// Convergence threshold on `Delta = ||g||^2`, checked in addition to
    /// `gradient_tolerance`, exactly as for SGM.
    pub square_gradient_tolerance: f64,
    /// Number of (operator, error) pairs retained for Pulay DIIS.
    pub diis_history: usize,
    /// Diagonal level shift added to the open-virtual blocks while shifts are
    /// active, in Hartree. Pushes virtuals away from the open-shell orbitals
    /// so the diagonalization does not confuse them early on.
    pub level_shift_open_virtual: f64,
    /// Diagonal level shift added to the closed-open blocks while shifts are
    /// active, in Hartree.
    pub level_shift_closed_open: f64,
    /// Diagonal level shift added between the different open-shell classes
    /// while shifts are active, in Hartree. Separates the open orbitals from
    /// each other, guarding against the artificial open-open mixing the
    /// implementation notes warn about.
    pub level_shift_open_open: f64,
    /// Once the maximum unshifted orbital-gradient component drops below
    /// this threshold, level shifts are set to zero for all subsequent
    /// iterations ("remove level shifts and reconverge"). A solution is only
    /// ever reported as converged once this has happened and the *unshifted*
    /// gradient itself meets `gradient_tolerance`.
    pub shift_removal_gradient_threshold: f64,
    /// Whether to use IMOM (fixed initial reference) or MOM (previous
    /// iterate) for state tracking.
    pub state_tracking: StateTracking,
    /// Floor applied to the AO overlap's eigenvalues when building the
    /// Lowdin orthogonalizer for the generalized eigenproblem.
    pub overlap_eigenvalue_floor: f64,
}

/// Number of iterations back the DIIS stagnation guard compares against.
const DIIS_STAGNATION_WINDOW: usize = 4;
/// Minimum relative decrease in `Delta = ||g||^2` required over that window
/// before the guard concludes DIIS has stalled and clears its history.
const DIIS_STAGNATION_RELATIVE_IMPROVEMENT: f64 = 0.01;

impl Default for GfDiisOptions {
    fn default() -> Self {
        // `gradient_tolerance`/`square_gradient_tolerance` match the O2
        // validation's settings (`IMPLEMENTATION_AND_VALIDATION_REPORT.md`),
        // not the tighter 1e-5/1e-9 a first pass used: that bar converges
        // cleanly on the noise-free surrogate but is not reliably reachable
        // on a real molecule's grid-quadrature energy landscape, where the
        // solver can plateau just above it.
        Self {
            max_iterations: 100,
            gradient_tolerance: 5.0e-5,
            square_gradient_tolerance: 5.0e-8,
            diis_history: 8,
            level_shift_open_virtual: 0.2,
            level_shift_closed_open: 0.2,
            level_shift_open_open: 0.1,
            shift_removal_gradient_threshold: 1.0e-2,
            state_tracking: StateTracking::Imom,
            overlap_eigenvalue_floor: 1.0e-10,
        }
    }
}

/// One recorded GFDIIS iteration.
#[derive(Clone, Copy, Debug)]
pub struct GfDiisIteration {
    pub iteration: usize,
    pub energy: f64,
    pub max_abs_gradient: f64,
    pub square_gradient: f64,
    pub shifts_active: bool,
    /// Largest singular assignment ambiguity in the greedy state-tracking
    /// match: the *second*-largest overlap candidate for whichever slot had
    /// the smallest gap between its best and second-best candidate. Large
    /// values (approaching the best overlap) signal an unreliable assignment.
    pub assignment_margin: f64,
}

/// Outcome of a generalized-Fock DIIS optimization.
#[derive(Clone, Debug)]
pub struct GfDiisSolution {
    pub orbitals: Array2<f64>,
    pub evaluation: RoksEvaluation,
    pub converged: bool,
    pub iterations: usize,
    pub history: Vec<GfDiisIteration>,
}

/// Per-orbital class label used only to group indices for the block build;
/// distinct from [`ShellClass`] only in giving the virtual space no `usize`
/// payload to carry.
fn class_groups(spec: &RoksStateSpec, orbital_count: usize) -> Vec<(Vec<usize>, Option<usize>)> {
    let classes = spec.shell_classes(orbital_count);
    // Built with explicit per-group operator indices, NOT `vec![value; n]`:
    // that macro clones one initial tuple, which previously left every open
    // class's operator index frozen at the closed class's `Some(0)` instead
    // of its own `Some(1 + k)` -- a real bug (every open-class block silently
    // used the closed shell operator) caught only by cross-checking this
    // module's own block operator against `evaluator::orbital_gradient` at a
    // point where the block claimed to be diagonal but the (independently
    // validated) exact gradient was not zero.
    let mut groups: Vec<(Vec<usize>, Option<usize>)> = Vec::with_capacity(2 + spec.open);
    groups.push((Vec::new(), Some(0)));
    for open in 0..spec.open {
        groups.push((Vec::new(), Some(1 + open)));
    }
    groups.push((Vec::new(), None));
    let last = groups.len() - 1;
    for (orbital, class) in classes.iter().enumerate() {
        match class {
            ShellClass::Closed => groups[0].0.push(orbital),
            ShellClass::Open(index) => groups[1 + index].0.push(orbital),
            ShellClass::Virtual => groups[last].0.push(orbital),
        }
    }
    groups
}

/// Builds Kowalczyk's block generalized-Fock operator (Eq. 12) directly in the
/// *current* MO basis (columns ordered exactly as `orbitals`', i.e. by
/// [`RoksStateSpec::shell_classes`]), with optional level shifts.
///
/// Exposed separately from [`generalized_fock_ao`]'s AO back-transform
/// because this MO-basis block is the quantity the exact orbital gradient is
/// actually derived against (`g_pq = -2 * block[(p, q)]` for every
/// nonredundant cross-class pair `(p, q)`, current orbital indices on both
/// sides) -- the AO-transformed operator's matrix elements are not indexed by
/// current orbital number at all once `orbitals != I`, so that relationship
/// can only be checked correctly against *this* function's return value, not
/// against `generalized_fock_ao`'s.
fn assemble_block_operator_mo(
    orbitals: &Array2<f64>,
    focks_ao: &[Array2<f64>],
    spec: &RoksStateSpec,
    shifts: Option<(f64, f64, f64)>,
) -> Array2<f64> {
    let orbital_count = orbitals.len_of(Axis(1));
    let mo_focks = focks_ao
        .iter()
        .map(|fock| orbitals.t().dot(fock).dot(orbitals))
        .collect::<Vec<_>>();
    let groups = class_groups(spec, orbital_count);

    let mut block = Array2::<f64>::zeros((orbital_count, orbital_count));
    // Same-class diagonal blocks: direct, no subtraction. Virtual-virtual
    // conventionally borrows the closed operator (index 0); any Hermitian
    // choice is equally valid there since it only fixes an otherwise
    // redundant rotation.
    for (indices, operator) in &groups {
        let operator_index = operator.unwrap_or(0);
        for &p in indices {
            for &q in indices {
                block[(p, q)] = mo_focks[operator_index][(p, q)];
            }
        }
    }
    // Cross-class blocks: G(A) - G(B) if both occupied, G(A) (or G(B)) if
    // exactly one is virtual. Each block is filled once and mirrored, which
    // is what makes the result symmetric by construction.
    for i in 0..groups.len() {
        for j in (i + 1)..groups.len() {
            let (indices_i, operator_i) = &groups[i];
            let (indices_j, operator_j) = &groups[j];
            if indices_i.is_empty() || indices_j.is_empty() {
                continue;
            }
            for &p in indices_i {
                for &q in indices_j {
                    let value = match (operator_i, operator_j) {
                        (Some(oi), Some(oj)) => mo_focks[*oi][(p, q)] - mo_focks[*oj][(p, q)],
                        (Some(oi), None) => mo_focks[*oi][(p, q)],
                        (None, Some(oj)) => mo_focks[*oj][(p, q)],
                        (None, None) => unreachable!(
                            "both groups virtual would collide with the same-class case"
                        ),
                    };
                    block[(p, q)] = value;
                    block[(q, p)] = value;
                }
            }
        }
    }

    if let Some((closed_open, open_virtual, open_open)) = shifts {
        // Additive level shifts on the *diagonal* (same-class) blocks only,
        // one constant per class. Adding `lambda_A` to every diagonal entry
        // of class A's own block is exactly `lambda_A * P_A`, with `P_A`
        // built from the *current* orbitals of class A -- a projector, and
        // hence diagonal, in the current MO basis. That separates classes
        // energetically for the diagonalization without perturbing any
        // operator's off-diagonal structure, so it does not introduce
        // spurious coupling between classes the way shifting the
        // *off*-diagonal cross-class blocks would (an earlier, incorrect
        // version of this function did exactly that, and diverged: adding a
        // constant to a coupling block increases coupling, it does not
        // separate anything).
        //
        // Open class `k` is shifted by `closed_open + open_open * k`, so
        // successive open classes are also separated from each other, not
        // just from the closed shell; virtual is shifted by
        // `closed_open + open_virtual`, comfortably above every open class.
        let last = groups.len() - 1;
        for (index, (indices, _)) in groups.iter().enumerate() {
            let shift = if index == 0 {
                0.0 // closed: the reference level.
            } else if index == last {
                closed_open + open_virtual // virtual.
            } else {
                closed_open + open_open * (index as f64 - 1.0) // open class index-1.
            };
            if shift == 0.0 {
                continue;
            }
            for &p in indices {
                block[(p, p)] += shift;
            }
        }
    }

    block
}

/// Builds the block operator in the current MO basis ([`assemble_block_operator_mo`])
/// and back-transforms it to the fixed AO basis (Eq. 11: `F_eff^AO = S C F^S
/// C^T S`) so it can be extrapolated by ordinary DIIS.
fn generalized_fock_ao(
    orbitals: &Array2<f64>,
    overlap: &Array2<f64>,
    focks_ao: &[Array2<f64>],
    spec: &RoksStateSpec,
    shifts: Option<(f64, f64, f64)>,
) -> Array2<f64> {
    let block = assemble_block_operator_mo(orbitals, focks_ao, spec, shifts);
    let sc = overlap.dot(orbitals);
    sc.dot(&block).dot(&sc.t())
}

/// Greedy largest-overlap-first assignment of new eigenvectors to reference
/// orbital slots, in the AO metric.
///
/// This is a documented approximation to the optimal (Hungarian) assignment:
/// it repeatedly takes the single largest remaining `|overlap|` entry, locks
/// in that (eigenvector, slot) pair, and removes both from further
/// consideration. It agrees with the optimal assignment whenever the true
/// matching is reasonably well separated, which is the common case once a
/// calculation is close to a state; it is not guaranteed optimal when several
/// candidates are nearly degenerate, which is exactly the regime the
/// implementation notes flag as needing Hungarian assignment for full
/// robustness.
///
/// Returns `(reordered orbitals, smallest best/second-best overlap margin)`.
fn assign_by_overlap(
    candidates: &Array2<f64>,
    reference: &Array2<f64>,
    overlap: &Array2<f64>,
) -> (Array2<f64>, f64) {
    let orbital_count = candidates.len_of(Axis(1));
    // overlaps[(i, j)] = <candidate_i | S | reference_j>.
    let overlaps = candidates.t().dot(overlap).dot(reference);

    let mut available_rows = (0..orbital_count).collect::<Vec<_>>();
    let mut slot_source = vec![usize::MAX; orbital_count];
    let mut slot_sign = vec![1.0f64; orbital_count];
    let mut margin = f64::INFINITY;

    let mut remaining_columns = (0..orbital_count).collect::<Vec<_>>();
    while !remaining_columns.is_empty() {
        let mut best = (0usize, 0usize, f64::NEG_INFINITY);
        for &row in &available_rows {
            for &column in &remaining_columns {
                let value = overlaps[(row, column)].abs();
                if value > best.2 {
                    best = (row, column, value);
                }
            }
        }
        let (row, column, best_value) = best;
        // Track how close the runner-up was, for this specific slot, as a
        // diagnostic of assignment reliability.
        let mut second_best = f64::NEG_INFINITY;
        for &candidate_row in &available_rows {
            if candidate_row == row {
                continue;
            }
            let value = overlaps[(candidate_row, column)].abs();
            if value > second_best {
                second_best = value;
            }
        }
        if second_best.is_finite() {
            margin = margin.min(best_value - second_best);
        }
        slot_source[column] = row;
        slot_sign[column] = overlaps[(row, column)].signum();
        available_rows.retain(|&r| r != row);
        remaining_columns.retain(|&c| c != column);
    }

    let mut reordered = Array2::<f64>::zeros((candidates.len_of(Axis(0)), orbital_count));
    for slot in 0..orbital_count {
        let source = slot_source[slot];
        let sign = if slot_sign[slot] == 0.0 {
            1.0
        } else {
            slot_sign[slot]
        };
        for row in 0..reordered.len_of(Axis(0)) {
            reordered[(row, slot)] = sign * candidates[(row, source)];
        }
    }
    if !margin.is_finite() {
        margin = 0.0;
    }
    (reordered, margin)
}

/// Runs the generalized-Fock DIIS solver.
///
/// `evaluate` has the same contract as for SGM: given orbitals, it returns
/// the ROKS energy, AO-basis shell operators, and exact orbital gradient.
pub fn solve_generalized_fock_diis<E>(
    initial_orbitals: Array2<f64>,
    overlap: &Array2<f64>,
    spec: &RoksStateSpec,
    options: &GfDiisOptions,
    mut evaluate: E,
) -> Result<GfDiisSolution>
where
    E: FnMut(&Array2<f64>) -> Result<RoksEvaluation>,
{
    let orbital_count = initial_orbitals.len_of(Axis(1));
    if orbital_count != overlap.len_of(Axis(0)) {
        bail!("orbital matrix and overlap matrix have inconsistent dimensions");
    }
    let linalg =
        LinAlg::new(Backend::Auto).context("failed to initialize linear algebra backend")?;
    let orthogonalizer = lowdin_orthogonalizer(overlap, options.overlap_eigenvalue_floor)
        .context("failed to construct the Lowdin orthogonalizer for GFDIIS")?;

    let reference_orbitals = initial_orbitals.clone();
    let mut orbitals = initial_orbitals;
    let mut evaluation = evaluate(&orbitals).context("initial ROKS evaluation failed")?;
    let mut diis = Diis::new(options.diis_history);
    let mut history = Vec::new();
    let mut iterations = 0;
    let mut shifts_active = true;

    for iteration in 0..options.max_iterations {
        iterations = iteration;
        let max_gradient = evaluation.max_abs_gradient();
        let delta = evaluation.square_gradient();

        if max_gradient < options.shift_removal_gradient_threshold {
            shifts_active = false;
        }
        // Only ever declared converged once shifts are off: a shifted
        // solution is meaningful only if the *unshifted* gradient itself
        // already meets tolerance, which is exactly what this checks since
        // `evaluation` here is always the unshifted physical gradient.
        let converged = !shifts_active
            && max_gradient < options.gradient_tolerance
            && delta < options.square_gradient_tolerance;
        history.push(GfDiisIteration {
            iteration,
            energy: evaluation.energy,
            max_abs_gradient: max_gradient,
            square_gradient: delta,
            shifts_active,
            assignment_margin: 0.0,
        });
        if converged {
            return Ok(GfDiisSolution {
                orbitals,
                evaluation,
                converged: true,
                iterations: iteration,
                history,
            });
        }

        let shifts = shifts_active.then(|| {
            (
                options.level_shift_closed_open,
                options.level_shift_open_virtual,
                options.level_shift_open_open,
            )
        });
        let fock_ao =
            generalized_fock_ao(&orbitals, overlap, &evaluation.shell_focks, spec, shifts);

        // DIIS stagnation guard: the extrapolation subspace can converge to
        // a fixed point of *itself* that is not a true stationary point --
        // observed directly on the diagonal test surrogate, where plain DIIS
        // drove Delta from 7e-2 down to 5e-4 and then sat there unchanged for
        // 30 further iterations. Once Delta stops improving meaningfully
        // over a short window, clear the history and let the next several
        // iterations rebuild it from the current point; this is the
        // standard "DIIS restart" remedy for extrapolation-space stagnation.
        if iteration >= DIIS_STAGNATION_WINDOW {
            let previous = history[iteration - DIIS_STAGNATION_WINDOW].square_gradient;
            if delta >= previous * (1.0 - DIIS_STAGNATION_RELATIVE_IMPROVEMENT) {
                diis.clear();
            }
        }

        diis.push(
            fock_ao.iter().copied().collect::<Vec<_>>(),
            evaluation.gradient_vector(),
        );
        let extrapolated = diis
            .extrapolate()
            .map(|flat| Array2::from_shape_vec((orbital_count, orbital_count), flat))
            .transpose()
            .context("DIIS extrapolation returned an inconsistent shape")?
            .unwrap_or_else(|| fock_ao.clone());

        let (_eigenvalues, candidates) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &extrapolated, &orthogonalizer, 1)
                .context("failed to diagonalize the extrapolated generalized-Fock operator")?;

        let reference = match options.state_tracking {
            StateTracking::Imom => &reference_orbitals,
            StateTracking::Mom => &orbitals,
        };
        let (reordered, margin) = assign_by_overlap(&candidates, reference, overlap);
        if let Some(last) = history.last_mut() {
            last.assignment_margin = margin;
        }

        orbitals = reordered;
        evaluation = evaluate(&orbitals).context("ROKS evaluation failed mid-iteration")?;
    }

    let max_gradient = evaluation.max_abs_gradient();
    let delta = evaluation.square_gradient();
    let converged = !shifts_active
        && max_gradient < options.gradient_tolerance
        && delta < options.square_gradient_tolerance;
    Ok(GfDiisSolution {
        orbitals,
        evaluation,
        converged,
        iterations,
        history,
    })
}

/// The ground-state overlap diagnostic (Eq. `state-overlap` of the
/// implementation notes), for a closed-shell reference `c0` and a converged
/// mixed-determinant pair of spin orbital sets.
///
/// `alpha_orbitals`/`beta_orbitals` should be the occupied columns (closed
/// plus the appropriate open orbital) of one representative mixed
/// determinant. A large absolute value signals collapse toward the ground
/// state or excessive open-open mixing.
pub fn ground_state_overlap(
    alpha_occupied: &Array2<f64>,
    beta_occupied: &Array2<f64>,
    reference_occupied: &Array2<f64>,
    overlap: &Array2<f64>,
) -> Result<f64> {
    let alpha_block = alpha_occupied.t().dot(overlap).dot(reference_occupied);
    let beta_block = beta_occupied.t().dot(overlap).dot(reference_occupied);
    let alpha_det = determinant(&alpha_block)?;
    let beta_det = determinant(&beta_block)?;
    Ok(2.0f64.sqrt() * alpha_det * beta_det)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::lowspin_roks::sgm::{minimize_square_gradient, SgmOptions};
    use crate::correlation::dft::lowspin_roks::test_surrogate::{
        givens, orthonormality_error, SurrogateFunctional,
    };

    fn identity_overlap(dimension: usize) -> Array2<f64> {
        Array2::<f64>::eye(dimension)
    }

    #[test]
    fn each_open_class_uses_its_own_operator_not_the_closed_one() {
        // Permanent regression test for a real, previously-shipped bug:
        // `class_groups` built its group list with `vec![value; n]`, which
        // clones one initial tuple -- every open class's operator index
        // silently stayed at the closed class's `Some(0)` instead of its own
        // `Some(1 + k)`. The bug was invisible from the block operator's
        // *shape* (still square, still symmetric, still "looked" block
        // structured) and even let a real run plateau at a stable-looking
        // but wrong fixed point; it was only caught by cross-checking this
        // module's own block operator against the independently validated
        // `evaluator::orbital_gradient` at a point where they must agree by
        // construction (Eq. 12-13 of the notes: the block operator is
        // diagonal in the current MO basis if and only if the exact orbital
        // gradient is zero there).
        //
        // This test pins that agreement directly: at a hand-built point
        // where the two open orbitals see genuinely different operators
        // (distinguishable by construction below), the block operator's
        // off-diagonal entry between two orbitals of *different* classes
        // must match `-gradient/2` for that pair exactly, for every
        // nonredundant pair -- not merely produce *some* symmetric matrix.
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        // A generic point, not the stationary one, so every class's operator
        // genuinely differs from every other's contribution at this point.
        let orbitals = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 1, 2, 0.15))
            .dot(&givens(dimension, 2, 3, -0.12));
        let evaluation = surrogate.evaluate(&orbitals).unwrap();
        // Checked against the *MO-basis* block directly, not the AO
        // back-transform: `g_pq = -2 * block[(p, q)]` is a relationship
        // between the current-MO-indexed gradient and the current-MO-indexed
        // block operator, and only coincides with the AO-transformed
        // operator's matrix elements at `orbitals == I`. Comparing against
        // the AO-transformed operator instead (as an earlier version of this
        // test did) would silently stop testing anything once `orbitals !=
        // I`, which is exactly the regime this bug lived in.
        let block_mo = assemble_block_operator_mo(&orbitals, &evaluation.shell_focks, &spec, None);
        let classes = spec.shell_classes(dimension);
        for entry in &evaluation.orbital_gradient {
            if classes[entry.p] == classes[entry.q] {
                continue; // same-class pairs are redundant and excluded already.
            }
            let expected = -0.5 * entry.value;
            let got = block_mo[(entry.p, entry.q)];
            assert!(
                (got - expected).abs() < 1.0e-10,
                "pair ({},{}) [classes {:?}/{:?}]: block={got:.8}, expected -g/2={expected:.8}",
                entry.p,
                entry.q,
                classes[entry.p],
                classes[entry.q]
            );
        }
    }

    #[test]
    fn gfdiis_converges_to_the_known_stationary_point_of_the_diagonal_surrogate() {
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let overlap = identity_overlap(dimension);
        let start = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 1, 2, 0.15))
            .dot(&givens(dimension, 2, 3, -0.12))
            .dot(&givens(dimension, 3, 4, 0.10));

        let options = GfDiisOptions {
            max_iterations: 100,
            gradient_tolerance: 1.0e-7,
            square_gradient_tolerance: 1.0e-13,
            ..GfDiisOptions::default()
        };
        let solution = solve_generalized_fock_diis(start, &overlap, &spec, &options, |c| {
            surrogate.evaluate(c)
        })
        .unwrap();
        assert!(
            solution.converged,
            "GFDIIS did not converge: max|g|={:.3e} Delta={:.3e} after {} iterations",
            solution.evaluation.max_abs_gradient(),
            solution.evaluation.square_gradient(),
            solution.iterations
        );
        assert!(
            orthonormality_error(&solution.orbitals) < 1.0e-10,
            "orbitals drifted from orthonormality: {}",
            orthonormality_error(&solution.orbitals)
        );
        // Same exact stationary energy as the SGM test on this fixture.
        assert!(
            (solution.evaluation.energy - (-0.5)).abs() < 1.0e-7,
            "converged to E={:.10}, expected the exact stationary value -0.5",
            solution.evaluation.energy
        );
    }

    #[test]
    fn gfdiis_and_sgm_agree_on_the_diagonal_surrogate_from_the_same_start() {
        // Validation item 4 of the implementation notes: independent solvers
        // must converge to the same energy, density (here: orbitals up to
        // sign/degenerate-subspace rotation), and zero-gradient point from
        // the same root-specific guess.
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let overlap = identity_overlap(dimension);
        let start = Array2::<f64>::eye(dimension)
            .dot(&givens(dimension, 1, 2, 0.15))
            .dot(&givens(dimension, 2, 3, -0.12))
            .dot(&givens(dimension, 3, 4, 0.10));

        let gfdiis_options = GfDiisOptions {
            max_iterations: 100,
            gradient_tolerance: 1.0e-8,
            square_gradient_tolerance: 1.0e-15,
            ..GfDiisOptions::default()
        };
        let gfdiis =
            solve_generalized_fock_diis(start.clone(), &overlap, &spec, &gfdiis_options, |c| {
                surrogate.evaluate(c)
            })
            .unwrap();
        assert!(gfdiis.converged);

        let sgm_options = SgmOptions {
            max_iterations: 400,
            gradient_tolerance: 1.0e-7,
            square_gradient_tolerance: 1.0e-13,
            ..SgmOptions::default()
        };
        let sgm = minimize_square_gradient(start, &spec, &sgm_options, |c| surrogate.evaluate(c))
            .unwrap();
        assert!(sgm.converged);

        assert!(
            (gfdiis.evaluation.energy - sgm.evaluation.energy).abs() < 1.0e-6,
            "GFDIIS E={:.10} vs SGM E={:.10}",
            gfdiis.evaluation.energy,
            sgm.evaluation.energy
        );
    }

    #[test]
    fn shifts_are_removed_before_convergence_is_reported() {
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::diagonal(spec.clone(), dimension);
        let overlap = identity_overlap(dimension);
        let start = Array2::<f64>::eye(dimension).dot(&givens(dimension, 2, 3, 0.2));
        let options = GfDiisOptions {
            max_iterations: 100,
            gradient_tolerance: 1.0e-7,
            square_gradient_tolerance: 1.0e-13,
            ..GfDiisOptions::default()
        };
        let solution = solve_generalized_fock_diis(start, &overlap, &spec, &options, |c| {
            surrogate.evaluate(c)
        })
        .unwrap();
        assert!(solution.converged);
        assert!(
            !solution.history.last().unwrap().shifts_active,
            "the final recorded iteration must have shifts removed"
        );
    }

    #[test]
    fn assign_by_overlap_recovers_a_permutation_exactly() {
        let dimension = 5;
        let reference = Array2::<f64>::eye(dimension);
        // A permuted, sign-flipped version of the reference: the assignment
        // must recover the original ordering regardless.
        let mut permuted = Array2::<f64>::zeros((dimension, dimension));
        let permutation = [2usize, 0, 3, 1, 4];
        for (slot, &source) in permutation.iter().enumerate() {
            permuted[(source, slot)] = if slot % 2 == 0 { 1.0 } else { -1.0 };
        }
        let overlap = identity_overlap(dimension);
        let (reordered, margin) = assign_by_overlap(&permuted, &reference, &overlap);
        let deviation = (&reordered - &reference)
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f64::max);
        assert!(
            deviation < 1.0e-12,
            "assignment did not recover the identity: {deviation}"
        );
        assert!(
            margin > 0.9,
            "margin should be large for a well-separated permutation: {margin}"
        );
    }

    #[test]
    fn determinant_matches_a_hand_computed_3x3_value() {
        let matrix = ndarray::arr2(&[[2.0, 0.0, 1.0], [1.0, 3.0, 2.0], [0.0, 1.0, 1.0]]);
        // det = 2*(3*1-2*1) - 0 + 1*(1*1-3*0) = 2*1 + 1*1 = 3
        assert!((determinant(&matrix).unwrap() - 3.0).abs() < 1.0e-12);
    }
}
