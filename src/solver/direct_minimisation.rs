//! Direct energy minimisation over orbital rotations, for any spin structure.
//!
//! ```text
//! C_s(kappa) = C_s exp(kappa_s),   kappa_s^T = -kappa_s,   minimise E({kappa_s})
//! ```
//!
//! # One engine for every SCF type
//!
//! Restricted and unrestricted differ only in how many orbital sets there are
//! and what the occupations are: one set at two electrons per orbital, or two
//! sets at one. The gradient is the same expression either way,
//!
//! ```text
//! G_s(p,q) = 2 (n_s(q) - n_s(p)) F_s(p,q)
//! ```
//!
//! and the restricted limit falls out of the unrestricted one -- identical
//! alpha and beta orbitals give `2 F + 2 F = 4 F`, the closed-shell result. So
//! nothing here branches on the method. RHF, UHF, RKS, UKS and the
//! restricted-open-shell cases hand over a list of channels and get the same
//! algorithm.
//!
//! A restricted caller passes a one-element list. That costs one loop over one
//! element, which is nothing beside an exchange-correlation quadrature, so the
//! generality is free.
//!
//! # Why this exists next to DIIS rather than instead of it
//!
//! An SCF iteration is a *fixed-point* search: diagonalise, rebuild, repeat.
//! DIIS accelerates that fixed point but has no notion of the energy going
//! down, so it can oscillate between two densities or stall with the gradient
//! pinned. Direct minimisation seeks a downhill step, using the gradient to
//! resolve changes at the precision limit of the computed total energy.
//!
//! It pays for that with a line search: each trial is a full Fock build, so an
//! iteration costs several times a DIIS iteration. On an ordinary molecule DIIS
//! wins easily. **This is a fallback, not a default** -- the arrangement every
//! production code settles on.
//!
//! # The gradient is free
//!
//! For a single determinant the orbital gradient is already in the Fock matrix.
//! Occupied-occupied and virtual-virtual rotations get exactly zero, which is
//! the statement that they are redundant. No response equations are involved --
//! unlike a non-variational correlated method, where a whole Lambda apparatus
//! exists to supply what the Fock matrix gives here for nothing.

use anyhow::{bail, ensure, Result};
use ndarray::Array2;

use super::orbital_rotation::{antisymmetrise, matrix_exponential, rotate_active_orbitals};

/// Sufficient-decrease constant of the Armijo condition.
///
/// A resolved step must realise at least this fraction of the decrease
/// its slope predicts. The conventional 1e-4 admits modest decreases.
/// For changes below arithmetic resolution we also check descent and
/// curvature directly with the derivative at the trial orbitals.
const ARMIJO_DECREASE: f64 = 1.0e-4;

/// Curvature constant of the Wolfe condition.
///
/// The slope at the trial point must have flattened to at least this fraction
/// of the slope at the start of the step. If it has not, the step landed while
/// the energy was still falling steeply and a longer one would do better.
const WOLFE_CURVATURE: f64 = 0.9;

/// Largest orbital gradient at which a point counts as converged once no step
/// lowers the energy any more.
const ROUNDING_GRADIENT: f64 = 1.0e-5;

/// Bounds on the step scale carried from one iteration into the next.
const MIN_CARRIED_SCALE: f64 = 1.0e-3;
const MAX_CARRIED_SCALE: f64 = 4.0;

/// Gradient at which a rescue that re-seeds an SCF hands the orbitals back,
/// if one is used at all.
///
/// The idea is that below some gradient DIIS is back in the right basin and
/// finishes in a handful of iterations, each costing one Fock build where a
/// minimiser iteration costs one plus a line search.
///
/// **It was measured and it does not pay.** On the stretched Isoprene-OH
/// C-O bond, handing back at `1e-3` saved 31 Fock builds inside the rescue and
/// cost 20 extra DIIS iterations outside it -- and DIIS went transiently 2 Eh
/// uphill on the way, which is the behaviour the rescue exists to prevent.
/// Total cost went from 183 builds to 172, a 6% gain bought with a real chance
/// of ending up somewhere worse.
pub const HANDBACK_GRADIENT: f64 = 1.0e-3;

/// What the SCF rescues actually use: no handback.
///
/// Set this to `Some(HANDBACK_GRADIENT)` to re-enable it. The machinery behind
/// it stays live and tested -- including the escalation that resumes the
/// minimisation when DIIS still cannot finish -- because the trade-off is
/// molecule-dependent and this is a one-line switch, not a rewrite.
pub const RESCUE_HANDBACK: Option<f64> = None;

/// Controls a direct orbital-rotation minimisation.
#[derive(Clone, Debug)]
pub struct DirectMinimisationOptions {
    /// Convergence threshold on the largest absolute gradient element.
    pub gradient_threshold: f64,
    /// Maximum macro-iterations.
    pub max_iterations: usize,
    /// Number of (step, gradient-change) pairs L-BFGS retains.
    pub history: usize,
    /// Smallest curvature the diagonal preconditioner will divide by.
    ///
    /// The preconditioner is the orbital-energy difference, which vanishes for
    /// a degenerate pair; without a floor the step there is limited only by the
    /// trust radius.
    pub curvature_floor: f64,
    /// Largest rotation angle allowed in one macro-iteration, in radians.
    pub trust_radius: f64,
    /// Backtracking halvings, and doubling expansions, attempted per iteration.
    pub line_search_steps: usize,
    /// Smallest energy decrease a line search can be expected to resolve.
    ///
    /// A quasi-Newton step predicts a decrease of about `-g . kappa`.
    /// Below this absolute limit (Hartree) the line search may use gradient
    /// information to resolve a change within floating-point noise. If no
    /// step can be found and the predicted gain is below this limit, the
    /// minimizer can still stop above its gradient target. A restricted SCF
    /// rescue must independently verify the returned determinant.
    pub energy_resolution: f64,
    /// Gradient at which the minimiser hands the orbitals back to DIIS.
    ///
    /// Direct minimisation is the right tool for escaping an oscillation and
    /// the wrong one for the last three digits: every one of its iterations
    /// costs a Fock build, where a DIIS iteration costs one too but converges
    /// quadratically once it is in the right basin. A caller that re-seeds an
    /// SCF with these orbitals therefore wants to stop early and let DIIS
    /// finish; a caller that assembles a result from them directly does not,
    /// and leaves this `None`.
    ///
    /// The threshold alone is not a safe test. A stalled SCF sits in a region
    /// that is *both* flat and low-gradient -- that is what a stall is -- so a
    /// gradient test alone fires within a few iterations of entry, before the
    /// minimiser has gone anywhere, and hands DIIS back the point it was
    /// already stuck on. Measured on a stretched C-O bond, doing that cost
    /// 8.8 mEh: the run converged tidily onto the wrong solution.
    ///
    /// So a handback also requires [`Self::handback_minimum_gain`] of energy to
    /// have been banked since the minimisation started. Escaping an oscillation
    /// shows up as a *drop*, not as a gradient level.
    pub handback_threshold: Option<f64>,
    /// Energy a run must have gained since entry before it may hand back.
    ///
    /// Ignored when [`Self::handback_threshold`] is `None`. Failing this test
    /// costs only time -- the minimisation runs to convergence instead, which
    /// is what it would have done anyway.
    pub handback_minimum_gain: f64,
    /// Zero is silent; one prints the banner and the iteration table.
    pub verbosity: u8,
}

impl Default for DirectMinimisationOptions {
    fn default() -> Self {
        Self {
            gradient_threshold: 1.0e-6,
            max_iterations: 200,
            history: 20,
            curvature_floor: 0.1,
            trust_radius: 0.25,
            line_search_steps: 12,
            energy_resolution: 1.0e-11,
            handback_threshold: None,
            handback_minimum_gain: 1.0e-4,
            verbosity: 0,
        }
    }
}

/// A converged (or exhausted) direct minimisation.
#[derive(Clone, Debug)]
pub struct DirectMinimisationSolution {
    /// One coefficient matrix per spin channel, in the order supplied.
    pub orbitals: Vec<Array2<f64>>,
    pub energy: f64,
    /// Largest absolute orbital-gradient element at exit, over all channels.
    pub gradient_norm: f64,
    pub iterations: usize,
    pub converged: bool,
    /// True when the run stopped at [`DirectMinimisationOptions::handback_threshold`]
    /// rather than at the convergence threshold, so the caller still owes the
    /// orbitals to an SCF before the result means anything.
    pub handed_back: bool,
    /// Energy evaluations performed, line-search trials included. Each is a
    /// full Fock build, so this is the honest cost of the run.
    pub energy_evaluations: usize,
}

/// The orbital-rotation gradient of one spin channel.
///
/// `fock_mo` is that channel's Fock or Kohn-Sham matrix in its own molecular
/// orbital basis, and `occupations` its occupation numbers -- two per orbital
/// for a closed shell, one for a spin channel of an unrestricted determinant.
pub fn orbital_gradient_from_fock(fock_mo: &Array2<f64>, occupations: &[f64]) -> Array2<f64> {
    let orbitals = occupations.len();
    Array2::from_shape_fn((orbitals, orbitals), |(p, q)| {
        2.0 * (occupations[q] - occupations[p]) * fock_mo[(p, q)]
    })
}

/// Closed-shell occupations: two electrons per occupied orbital, one channel.
pub fn closed_shell_occupations(orbitals: usize, occupied: usize) -> Vec<Vec<f64>> {
    vec![(0..orbitals)
        .map(|p| if p < occupied { 2.0 } else { 0.0 })
        .collect()]
}

/// Unrestricted occupations: one electron per occupied orbital, two channels.
pub fn unrestricted_occupations(orbitals: usize, alpha: usize, beta: usize) -> Vec<Vec<f64>> {
    [alpha, beta]
        .iter()
        .map(|&count| {
            (0..orbitals)
                .map(|p| if p < count { 1.0 } else { 0.0 })
                .collect()
        })
        .collect()
}

/// Restricted-open-shell blocks: one rotation, two spin populations.
///
/// Alpha fills the closed and open shells, beta only the closed shell, and both
/// live on the same set of spatial orbitals -- which is exactly what "restricted
/// open shell" means. Orbitals are ordered closed, then open, then virtual.
pub fn restricted_open_shell_blocks(
    orbitals: usize,
    closed: usize,
    open: usize,
) -> Vec<RotationBlock> {
    let occupied = |count: usize| -> Vec<f64> {
        (0..orbitals)
            .map(|p| if p < count { 1.0 } else { 0.0 })
            .collect()
    };
    vec![
        RotationBlock {
            occupations: occupied(closed + open),
            rotation: 0,
        },
        RotationBlock {
            occupations: occupied(closed),
            rotation: 0,
        },
    ]
}

/// Announces that the fallback has taken over, in the SCF output stream.
///
/// Printed where the SCF iteration table was, so a reader cannot miss that the
/// numbers below it came from a different algorithm than the ones above. A
/// result that silently switched method is a result nobody can compare.
pub fn print_fallback_banner(reason: &str, channels: usize) {
    println!();
    println!("  ==========================================================");
    println!("   SCF-rescue switched on");
    println!("  ==========================================================");
    println!("   {reason}");
    println!("   Switching from DIIS to direct energy minimisation over orbital");
    println!("   rotations, {channels} spin channel(s), starting from the orbitals");
    println!("   the SCF reached. Near numerical precision we also check the slope.");
    println!("  ----------------------------------------------------------");
}

/// Announces the outcome of the fallback.
///
/// A run that handed back says so. The two endings mean different things --
/// one is a converged wave function, the other is a good guess that the SCF
/// still has to finish -- and an output that called them both "converged"
/// would be claiming something it has not shown.
pub fn print_fallback_outcome(
    energy: f64,
    gradient_norm: f64,
    iterations: usize,
    evaluations: usize,
    handed_back: bool,
) {
    println!("  ----------------------------------------------------------");
    if handed_back {
        println!("   SCF-rescue handed back to DIIS E = {energy:.12} Eh");
    } else {
        println!("   SCF-rescue converged           E = {energy:.12} Eh");
    }
    println!(
        "   |g| = {gradient_norm:.3e}   {iterations} iterations   {evaluations} energy evaluations"
    );
    println!("  ==========================================================");
    println!();
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right.iter()).map(|(a, b)| a * b).sum()
}

/// Energy derivative in Hartree per unit line-search scale for C exp(s K).
///
/// `orbital_gradient_from_fock` gives the derivative with respect to each
/// independent upper-triangle rotation, but the flattened arrays store both
/// G_pq = -G_qp and K_pq = -K_qp. Their full dot product therefore counts each
/// independent rotation twice: dE/ds = sum_(p<q) G_pq K_pq = (G:K)/2.
/// This factor belongs in physical slopes and predicted energy decreases;
/// ordinary vector dot products used by the L-BFGS recursion stay unchanged.
pub(super) fn orbital_directional_derivative(gradient: &[f64], direction: &[f64]) -> f64 {
    0.5 * dot(gradient, direction)
}

/// The flat orbital gradient and its diagonal curvature estimate, summed over
/// every block.
///
/// Blocks sharing a rotation add into the same slots. That sum is the whole of
/// the restricted-open-shell coupling: nothing here knows about closed, open or
/// virtual shells, and the cancellations that make a rotation redundant happen
/// in the arithmetic rather than in a case analysis that could disagree with
/// itself.
///
/// This is separated from the iteration because the line search needs it too.
/// Two matrix products per block is microseconds beside the quadrature that
/// produced the Fock matrices, so a trial point's gradient -- and with it the
/// slope along the search direction -- is effectively free once the trial has
/// been evaluated at all.
fn accumulate_gradient(
    coefficients: &[Array2<f64>],
    fock: &[Array2<f64>],
    blocks: &[RotationBlock],
    widths: &[usize],
    offsets: &[usize],
    parameters: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut flat_gradient = vec![0.0f64; parameters];
    let mut curvature = vec![0.0f64; parameters];
    for (block_index, block) in blocks.iter().enumerate() {
        let rotation = block.rotation;
        let width = widths[rotation];
        let orbitals = &coefficients[rotation];
        let fock_mo = orbitals.t().dot(&fock[block_index].dot(orbitals));
        let gradient = orbital_gradient_from_fock(&fock_mo, &block.occupations);
        for p in 0..width {
            for q in 0..width {
                let index = offsets[rotation] + p * width + q;
                flat_gradient[index] += gradient[(p, q)];
                curvature[index] += 2.0
                    * ((fock_mo[(q, q)] - fock_mo[(p, p)])
                        * (block.occupations[q] - block.occupations[p]))
                        .abs();
            }
        }
    }
    (flat_gradient, curvature)
}

/// One spin population and the rotation that moves it.
///
/// A *rotation* is a set of orbitals being varied. A *block* is one spin
/// population living on some rotation, with its own Fock matrix. The two are
/// not the same count, and that is what makes one engine cover every SCF type:
///
/// | method | rotations | blocks | mapping |
/// |---|---|---|---|
/// | RHF, RKS | 1 | 1 | block 0 on rotation 0 |
/// | UHF, UKS | 2 | 2 | one block each |
/// | ROHF, ROKS | **1** | **2** | both blocks on rotation 0 |
///
/// The restricted-open-shell case is the interesting one. Alpha and beta share
/// a single set of spatial orbitals, so there is one rotation, but they have
/// different occupations and different Fock matrices, so there are two blocks.
/// The gradient of the shared rotation is their **sum**:
///
/// ```text
/// g(p,q) = 2 [ (na_q - na_p) Fa(p,q) + (nb_q - nb_p) Fb(p,q) ]
/// ```
///
/// which reproduces the standard restricted-open-shell shell structure without
/// anything being written down per shell: a closed-virtual pair picks up
/// `-2(Fa + Fb)`, closed-open picks up `-2 Fb`, and open-virtual `-2 Fa`.
/// Closed-closed, open-open and virtual-virtual cancel to exactly zero, which
/// is the statement that those rotations are redundant.
#[derive(Clone, Debug)]
pub struct RotationBlock {
    /// Occupation numbers of this spin population, one per orbital.
    pub occupations: Vec<f64>,
    /// Index of the rotation whose orbitals carry this population.
    pub rotation: usize,
}

/// Minimises a single-determinant energy over independent orbital rotations.
///
/// One rotation per spin channel, which covers restricted and unrestricted.
/// See [`minimise_over_coupled_rotations`] for the general form that also
/// covers restricted-open-shell, where two spin populations share one rotation.
pub fn minimise_over_orbital_rotations<E>(
    initial_orbitals: Vec<Array2<f64>>,
    occupations: &[Vec<f64>],
    options: &DirectMinimisationOptions,
    evaluate: E,
) -> Result<DirectMinimisationSolution>
where
    E: FnMut(&[Array2<f64>]) -> Result<(f64, Vec<Array2<f64>>)>,
{
    let blocks: Vec<RotationBlock> = occupations
        .iter()
        .enumerate()
        .map(|(rotation, occupations)| RotationBlock {
            occupations: occupations.clone(),
            rotation,
        })
        .collect();
    minimise_over_coupled_rotations(initial_orbitals, &blocks, options, evaluate)
}

/// Minimises a single-determinant energy over orbital rotations, allowing
/// several spin populations to share one rotation.
///
/// `evaluate` receives one coefficient matrix per **rotation** and returns the
/// total energy together with one Fock/Kohn-Sham matrix per **block**, in the
/// atomic-orbital basis. The gradient is formed here, so a caller supplies only
/// what it already builds.
pub fn minimise_over_coupled_rotations<E>(
    initial_orbitals: Vec<Array2<f64>>,
    blocks: &[RotationBlock],
    options: &DirectMinimisationOptions,
    mut evaluate: E,
) -> Result<DirectMinimisationSolution>
where
    E: FnMut(&[Array2<f64>]) -> Result<(f64, Vec<Array2<f64>>)>,
{
    let rotations = initial_orbitals.len();
    ensure!(
        rotations > 0 && !blocks.is_empty(),
        "direct minimisation needs at least one rotation and one spin block"
    );
    for (index, block) in blocks.iter().enumerate() {
        ensure!(
            block.rotation < rotations,
            "spin block {index} names rotation {} of {rotations}",
            block.rotation
        );
        ensure!(
            initial_orbitals[block.rotation].ncols() == block.occupations.len(),
            "spin block {index} has {} occupations but its rotation has {} orbitals",
            block.occupations.len(),
            initial_orbitals[block.rotation].ncols()
        );
    }
    ensure!(
        options.trust_radius > 0.0 && options.curvature_floor > 0.0,
        "the direct-minimisation trust radius and curvature floor must be positive"
    );

    // Each rotation contributes its own square block to one parameter vector, so
    // L-BFGS sees a single space and every rotation shares one history.
    let widths: Vec<usize> = initial_orbitals.iter().map(|c| c.ncols()).collect();
    let mut offsets = Vec::with_capacity(rotations);
    let mut running = 0usize;
    for width in &widths {
        offsets.push(running);
        running += width * width;
    }
    let parameters = running;

    let mut coefficients = initial_orbitals;
    let mut evaluations = 0usize;
    let (mut energy, mut fock) = evaluate(&coefficients)?;
    evaluations += 1;
    ensure!(
        fock.len() == blocks.len(),
        "the evaluator returned {} Fock matrices for {} spin blocks",
        fock.len(),
        blocks.len()
    );

    let mut history: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();
    let mut previous_gradient: Option<Vec<f64>> = None;
    let mut pending_step: Option<Vec<f64>> = None;
    let entry_energy = energy;
    let mut norm = f64::INFINITY;
    let mut iterations = 0usize;
    let mut converged = false;
    let mut handed_back = false;
    // The step length the previous iteration settled on. Restarting the search
    // at 1.0 every time re-derives it from scratch; carrying it over means the
    // common case costs one Fock build, not three.
    let mut carried_scale = 1.0f64;

    if options.verbosity > 0 {
        println!("   |  it |              energy |       |g| |");
    }

    while iterations < options.max_iterations {
        iterations += 1;

        let (flat_gradient, mut curvature) = accumulate_gradient(
            &coefficients,
            &fock,
            blocks,
            &widths,
            &offsets,
            parameters,
        );
        norm = flat_gradient.iter().fold(0.0f64, |acc, g| acc.max(g.abs()));
        for value in curvature.iter_mut() {
            *value = value.max(options.curvature_floor);
        }

        if options.verbosity > 0 {
            println!("   | {iterations:>3} | {energy:>19.12} | {norm:>9.3e} |");
        }
        if !norm.is_finite() {
            bail!("the orbital gradient became non-finite at iteration {iterations}");
        }
        if norm < options.gradient_threshold {
            converged = true;
            break;
        }
        // Hand back to DIIS once the oscillation has been left behind: a
        // gradient that has settled, *and* a real energy gain to show that the
        // settling happened somewhere new. Without the second test this fires
        // in the flat, low-gradient region a stall lives in and returns the
        // caller the point it was already stuck on.
        if let Some(threshold) = options.handback_threshold {
            let gained = entry_energy - energy;
            if norm < threshold && gained > options.handback_minimum_gain {
                converged = true;
                handed_back = true;
                if options.verbosity > 0 {
                    println!(
                        "   handing back to DIIS at |g| = {norm:.3e} after gaining \
                         {gained:.3e} Eh"
                    );
                }
                break;
            }
        }

        // Close the L-BFGS pair from the previous iteration.
        if let (Some(step_vector), Some(old)) = (pending_step.take(), previous_gradient.as_ref()) {
            let change: Vec<f64> = flat_gradient
                .iter()
                .zip(old.iter())
                .map(|(new, previous)| new - previous)
                .collect();
            let curvature_product = dot(&step_vector, &change);
            // Secant curvature is s^T y, with y the gradient change in
            // Hartree per radian. Its magnitude shrinks quadratically as the
            // orbital step approaches zero. An absolute 1e-12 cutoff discards
            // accurate curvature precisely near convergence and leaves the
            // minimizer using stale L-BFGS pairs. Compare against ||s|| ||y||
            // instead: the dimensionless cosine must be positive and larger
            // than sqrt(machine epsilon), independent of the step's scale.
            let curvature_scale =
                dot(&step_vector, &step_vector).sqrt() * dot(&change, &change).sqrt();
            if curvature_product > f64::EPSILON.sqrt() * curvature_scale
                && curvature_product.recip().is_finite()
            {
                history.push((step_vector, change, 1.0 / curvature_product));
                if history.len() > options.history {
                    history.remove(0);
                }
            }
        }

        // L-BFGS two-loop recursion over the preconditioner.
        let mut direction_vector = flat_gradient.clone();
        let mut alphas = vec![0.0f64; history.len()];
        for (index, (step_vector, change, rho)) in history.iter().enumerate().rev() {
            let alpha = rho * dot(step_vector, &direction_vector);
            alphas[index] = alpha;
            for (target, value) in direction_vector.iter_mut().zip(change.iter()) {
                *target -= alpha * value;
            }
        }
        for (value, curve) in direction_vector.iter_mut().zip(curvature.iter()) {
            *value /= curve;
        }
        for (index, (step_vector, change, rho)) in history.iter().enumerate() {
            let beta = rho * dot(change, &direction_vector);
            let scale = alphas[index] - beta;
            for (target, value) in direction_vector.iter_mut().zip(step_vector.iter()) {
                *target += scale * value;
            }
        }
        for value in direction_vector.iter_mut() {
            *value = -*value;
        }

        // The L-BFGS model is built from a floored preconditioner and a history
        // that a trust-radius truncation has already distorted, so it can
        // occasionally propose a direction that points uphill. Detect that from
        // the slope and fall back to preconditioned steepest descent, which
        // cannot: dividing a gradient by a positive curvature keeps its sign.
        if dot(&flat_gradient, &direction_vector) >= 0.0 {
            history.clear();
            direction_vector = flat_gradient
                .iter()
                .zip(curvature.iter())
                .map(|(g, curve)| -g / curve)
                .collect();
        }

        // One trust radius across every channel, so the step is bounded as a
        // whole rather than per spin.
        let largest = direction_vector
            .iter()
            .fold(0.0f64, |acc, v| acc.max(v.abs()));
        if largest > options.trust_radius {
            let shrink = options.trust_radius / largest;
            for value in direction_vector.iter_mut() {
                *value *= shrink;
            }
        }

        // Directional derivative of the energy along the step, negative for a
        // descent direction. Both Wolfe tests are stated against it.
        let slope = orbital_directional_derivative(&flat_gradient, &direction_vector);

        let directions: Vec<Array2<f64>> = (0..rotations)
            .map(|channel| {
                let width = widths[channel];
                let slice = &direction_vector[offsets[channel]..offsets[channel] + width * width];
                antisymmetrise(
                    &Array2::from_shape_vec((width, width), slice.to_vec())
                        .expect("the channel block is square"),
                )
            })
            .collect();

        // Line search on the Wolfe conditions.
        //
        // Two measurements decide every trial, and both are already paid for.
        // The *energy* says whether the step went far enough down (Armijo); the
        // *slope at the trial point* says whether it went far enough at all
        // (curvature). The slope is free because the evaluator returns the Fock
        // matrices at the trial point, and the orbital gradient is two matrix
        // products away from them.
        //
        // That slope is exact, not an estimate. Along a fixed generator
        // `exp((s + e) kappa) = exp(s kappa) exp(e kappa)`, so stepping further
        // from the trial point is again a rotation by the same `kappa`, and its
        // gradient is the one the trial's own Fock matrices give.
        //
        // The previous version had no slope, so it could only find out that a
        // step was long enough by doubling it and paying a Fock build to watch
        // that fail -- once per iteration, every iteration. Measuring instead
        // of probing is where most of the saving is.
        let mut trial = |scale: f64| -> Option<(f64, Vec<Array2<f64>>, Vec<Array2<f64>>)> {
            let moved: Vec<Array2<f64>> = (0..rotations)
                .map(|channel| {
                    let rotation = matrix_exponential(&(&directions[channel] * scale));
                    rotate_active_orbitals(&coefficients[channel], 0..widths[channel], &rotation)
                })
                .collect();
            evaluate(&moved)
                .ok()
                .map(|(trial_energy, trial_fock)| (trial_energy, trial_fock, moved))
        };

        // Contract until the step delivers the decrease its slope promises.
        //
        // The search starts where the previous iteration settled rather than at
        // 1.0 every time, which is what lets the common case cost a single Fock
        // build. Starting one doubling higher to help a shrunken step recover
        // was measured and was worse: 296 builds against 273 over six water
        // cases, because the extra halvings cost more than the longer steps
        // saved.
        let mut scale = carried_scale;
        let mut accepted = None;

        // A Fock contraction can round an actually downhill energy change
        // up by a few last-place units. Repeatedly halving such a step can
        // discard a trial that already meets the orbital gradient target.
        // Bound *both* the linear prediction and any rise by eight relative
        // rounding units (one Hartree scale near zero) and by the caller's
        // absolute energy resolution. The small allowance covers rounding
        // in two independently reduced energies. It is not an SCF tolerance.
        let noise = (8.0 * f64::EPSILON * energy.abs().max(1.0)).min(options.energy_resolution);
        let downhill_at_roundoff =
            |scale: f64, trial_energy: f64, trial_fock: &[Array2<f64>], moved: &[Array2<f64>]| {
                let predicted = -scale * slope;
                if !(predicted > 0.0 && predicted <= noise && trial_energy - energy <= noise) {
                    return false;
                }
                // On a locally convex line, a nonpositive final slope bounds
                // the integrated change from above by zero. Also require the
                // Wolfe curvature test and a smaller gradient in *all* blocks
                // taken together. This branch only accepts a step. Termination
                // still uses the normal convergence checks at the next point.
                let (g, _) = accumulate_gradient(
                    moved, trial_fock, blocks, &widths, &offsets, parameters,
                );
                let end_slope = orbital_directional_derivative(&g, &direction_vector);
                end_slope >= WOLFE_CURVATURE * slope
                    && end_slope <= 0.0
                    && g.iter().all(|value| value.abs() < norm)
            };
        for _ in 0..options.line_search_steps {
            evaluations += 1;
            if let Some((trial_energy, trial_fock, moved)) = trial(scale) {
                if trial_energy <= energy + ARMIJO_DECREASE * scale * slope
                    || downhill_at_roundoff(scale, trial_energy, &trial_fock, &moved)
                {
                    accepted = Some((trial_energy, trial_fock, moved, scale));
                    break;
                }
            }
            scale *= 0.5;
        }

        // Expand while the slope says the step is still short. The test costs
        // two matrix products, so the expansion stops without ever spending a
        // Fock build to discover that it should.
        if let Some((mut best_energy, mut best_fock, mut best_orbitals, mut best_scale)) =
            accepted.take()
        {
            for _ in 0..options.line_search_steps {
                let (trial_gradient, _) = accumulate_gradient(
                    &best_orbitals,
                    &best_fock,
                    blocks,
                    &widths,
                    &offsets,
                    parameters,
                );
                if orbital_directional_derivative(&trial_gradient, &direction_vector)
                    >= WOLFE_CURVATURE * slope
                {
                    // The energy has stopped falling steeply here. This is the
                    // step, and no Fock build was spent proving it.
                    break;
                }
                let longer = best_scale * 2.0;
                evaluations += 1;
                match trial(longer) {
                    Some((trial_energy, trial_fock, moved))
                        if trial_energy <= energy + ARMIJO_DECREASE * longer * slope
                            && trial_energy < best_energy =>
                    {
                        best_energy = trial_energy;
                        best_fock = trial_fock;
                        best_orbitals = moved;
                        best_scale = longer;
                    }
                    _ => break,
                }
            }
            carried_scale = best_scale.clamp(MIN_CARRIED_SCALE, MAX_CARRIED_SCALE);
            accepted = Some((best_energy, best_fock, best_orbitals, best_scale));
        }

        match accepted {
            Some((new_energy, new_fock, new_orbitals, taken_scale)) => {
                let mut taken = vec![0.0f64; parameters];
                for channel in 0..rotations {
                    for (index, value) in directions[channel].iter().enumerate() {
                        taken[offsets[channel] + index] = value * taken_scale;
                    }
                }
                pending_step = Some(taken);
                previous_gradient = Some(flat_gradient);
                energy = new_energy;
                fock = new_fock;
                coefficients = new_orbitals;
            }
            None => {
                // No downhill step exists along this direction. Distinguish the
                // two reasons, because they mean opposite things.
                let predicted_decrease = -slope;
                if predicted_decrease < options.energy_resolution || norm < ROUNDING_GRADIENT {
                    // The step was predicted to gain less than the energy can
                    // resolve. This is convergence, not a stall. The noise of
                    // the energy grows with its size and with the quadrature
                    // grid, so a small gradient is accepted as well.
                    converged = true;
                    if options.verbosity > 0 {
                        println!(
                            "   converged at the energy resolution: |g| = {norm:.3e}, \
                             predicted gain {predicted_decrease:.3e}"
                        );
                    }
                } else if options.verbosity > 0 {
                    println!(
                        "   no energy-lowering step found at |g| = {norm:.3e} although \
                         {predicted_decrease:.3e} was predicted"
                    );
                }
                break;
            }
        }
    }

    Ok(DirectMinimisationSolution {
        orbitals: coefficients,
        energy,
        gradient_norm: norm,
        iterations,
        converged,
        handed_back,
        energy_evaluations: evaluations,
    })
}

/// Restores canonical orbitals and orbital energies after a minimisation.
///
/// Direct minimisation returns orbitals that make the energy stationary but are
/// **not** canonical: the Fock matrix is block-diagonal in them, not diagonal.
/// Rotating within the occupied block and within the virtual block separately
/// is redundant -- it cannot change a single determinant's energy -- so
/// diagonalising those two blocks recovers canonical orbitals and their
/// eigenvalues at no cost in energy.
///
/// Downstream this matters more than it looks. Orbital energies are what a
/// post-SCF method's denominators are built from, what Koopmans arguments read,
/// and what an output table prints. Returning stationary-but-non-canonical
/// orbitals without saying so would give every one of those a quietly wrong
/// number.
pub fn canonicalise(
    orbitals: &Array2<f64>,
    fock_ao: &Array2<f64>,
    occupied: usize,
) -> Result<(Vec<f64>, Array2<f64>)> {
    use crate::numeric::linalg::{Backend, LinAlg};

    let count = orbitals.ncols();
    ensure!(
        occupied <= count,
        "canonicalisation was given {occupied} occupied orbitals of {count}"
    );
    let linalg = LinAlg::new(Backend::Auto)?;
    let fock_mo = orbitals.t().dot(&fock_ao.dot(orbitals));
    canonicalise_in_mo_basis(&linalg, orbitals, &fock_mo, occupied)
}

/// Rotate each occupation block of the physical MO Fock matrix (Hartree).
/// The caller supplies S-orthonormal columns and a validated occupation.
/// Reusing CᵀFC lets the restricted fixed-point check diagonalise the full
/// matrix and the two blocks without repeating the AO transformation.
pub(super) fn canonicalise_in_mo_basis(
    linalg: &crate::numeric::linalg::LinAlg,
    orbitals: &Array2<f64>,
    fock_mo: &Array2<f64>,
    occupied: usize,
) -> Result<(Vec<f64>, Array2<f64>)> {
    let count = orbitals.ncols();
    let mut energies = vec![0.0f64; count];
    let mut rotated = orbitals.clone();

    for (start, end) in [(0usize, occupied), (occupied, count)] {
        if end <= start {
            continue;
        }
        let block = fock_mo.slice(ndarray::s![start..end, start..end]).to_owned();
        let (values, vectors) = linalg.eigh_divide_conquer(&block)?;
        let columns = orbitals.slice(ndarray::s![.., start..end]).to_owned();
        let updated = columns.dot(&vectors);
        rotated
            .slice_mut(ndarray::s![.., start..end])
            .assign(&updated);
        for (offset, value) in values.iter().enumerate() {
            energies[start + offset] = *value;
        }
    }

    Ok((energies, rotated))
}
