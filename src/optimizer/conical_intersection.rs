//! Minimum-energy conical intersections, without derivative couplings.
//!
//! A conical intersection is where two electronic states become degenerate,
//! and it is the central object of photochemistry: an excited molecule that
//! reaches one returns to the ground state in femtoseconds, without emitting.
//! Whether a photoreaction happens at all is usually decided by how easily an
//! intersection can be reached, so locating the lowest point on the
//! intersection seam -- the minimum-energy conical intersection, MECI -- is
//! what explains a quantum yield.
//!
//! # Why this is not the spin-crossing problem
//!
//! [`super::spin_crossing`] already finds where two surfaces meet, and for
//! states of *different* multiplicity that is the whole problem: such states
//! do not interact, the seam has dimension `3N - 7`, and minimising the energy
//! subject to `E_J = E_I` is exact.
//!
//! Same-multiplicity states do interact. Their degeneracy is lifted in **two**
//! directions rather than one -- the gradient difference `g_J - g_I` and the
//! derivative coupling `h_IJ` -- so the seam has dimension `3N - 8` and the
//! two lifting directions span the *branching plane*. An optimiser that knows
//! only about the energy gap is blind to the second direction.
//!
//! # The penalty function
//!
//! Levine, Coe and Martinez (*J. Phys. Chem. B* **112**, 405 (2008)) avoid
//! needing `h_IJ` at all. Instead of constraining the gap, they minimise
//!
//! ```text
//! F = (E_I + E_J)/2  +  sigma * (E_J - E_I)^2 / [(E_J - E_I) + alpha]
//! ```
//!
//! The first term pushes both states down; the second penalises the gap. The
//! quotient is what makes it work: for a large gap it behaves like
//! `sigma * (E_J - E_I)`, a bounded force that cannot blow up, while for a
//! small gap it becomes `sigma * (E_J - E_I)^2 / alpha`, whose *gradient*
//! vanishes linearly with the gap. So the penalty is smooth at the
//! degeneracy, where the individual state gradients are not, and an ordinary
//! minimiser can be used unchanged.
//!
//! As `sigma -> infinity` the minimum of `F` approaches the true MECI. It is
//! not reached at any finite `sigma`, which is why [`converge_to_intersection`]
//! escalates it rather than taking a single value.
//!
//! The derivative is exact and cheap:
//!
//! ```text
//! dF/dx = (g_I + g_J)/2
//!       + sigma * [ d^2 + 2 alpha d ] / (d + alpha)^2 * (g_J - g_I),  d = E_J - E_I
//! ```
//!
//! # What this does and does not give you
//!
//! It gives the geometry and energy of the lowest intersection point. It does
//! **not** give the branching plane, which needs `h_IJ`, so it says where the
//! funnel is but not the shape of the cone around it.
//!
//! # The caveat that matters most
//!
//! For an intersection between the **ground state and an excited state**,
//! linear-response TDDFT is not merely inaccurate but qualitatively wrong: the
//! ground state is the reference rather than a root of the response equation,
//! so the two surfaces are not treated on the same footing and the
//! intersection comes out with the wrong dimensionality entirely (Levine, Ko,
//! Quenneville and Martinez, *Mol. Phys.* **104**, 1039 (2006)). Spin-flip
//! TDDFT or a multireference method is needed there.
//!
//! Intersections *between excited states* -- `S_1/S_2`, `T_1/T_2` -- carry no
//! such defect and are exactly what this is for. [`IntersectionPair`] records
//! which case a run is, and [`ConicalIntersectionResult::ground_state_warning`]
//! says so in the output rather than leaving it to be discovered later.

use anyhow::{bail, ensure, Result};

use super::minimum_cartesian::{minimize_cartesian, CartesianMinimumOptions};
use super::traits::Objective;

/// Which two states are being intersected, so the ground-state caveat can be
/// reported rather than silently ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntersectionPair {
    /// Both states come from the response equation. TDDFT is on solid ground.
    ExcitedExcited,
    /// The lower state is the SCF reference. Linear-response TDDFT describes
    /// this intersection incorrectly; see the module documentation.
    GroundExcited,
}

/// Controls the penalty function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PenaltyOptions {
    /// Smoothing parameter `alpha`, in hartree. Sets the gap below which the
    /// penalty softens; Levine, Coe and Martinez use 0.02 Eh and so does this.
    pub alpha: f64,
    /// Starting penalty strength.
    pub sigma: f64,
    /// Factor by which `sigma` grows between macro-iterations.
    pub sigma_growth: f64,
    /// Largest `sigma` to try before giving up.
    pub sigma_maximum: f64,
    /// Maximum absolute separation of the two states in hartree. In
    /// addition the final inner minimization must have converged. The
    /// default 1e-4 Eh corresponds to approximately 0.003 eV.
    pub gap_tolerance: f64,
    /// Macro-iterations, each one a full minimisation at fixed `sigma`.
    pub maximum_macro_iterations: usize,
}

impl Default for PenaltyOptions {
    fn default() -> Self {
        Self {
            alpha: 0.02,
            sigma: 3.5,
            sigma_growth: 2.0,
            sigma_maximum: 1.0e4,
            gap_tolerance: 1.0e-4,
            maximum_macro_iterations: 12,
        }
    }
}

impl PenaltyOptions {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.alpha > 0.0 && self.alpha.is_finite(),
            "the penalty smoothing alpha must be positive and finite"
        );
        ensure!(
            self.sigma > 0.0 && self.sigma.is_finite(),
            "the penalty strength sigma must be positive and finite"
        );
        ensure!(
            self.sigma_growth.is_finite() && self.sigma_growth > 1.0,
            "sigma must grow between macro-iterations, so sigma_growth must exceed one"
        );
        ensure!(
            self.sigma_maximum.is_finite() && self.sigma_maximum >= self.sigma,
            "sigma_maximum must not be below the starting sigma"
        );
        ensure!(
            self.gap_tolerance.is_finite() && self.gap_tolerance > 0.0,
            "the gap tolerance must be positive and finite"
        );
        ensure!(
            self.maximum_macro_iterations >= 1,
            "at least one macro-iteration is needed"
        );
        Ok(())
    }
}

/// The penalty function as an ordinary optimiser objective.
///
/// Wrapping two state objectives into one is what lets any unconstrained
/// minimiser locate an intersection: the constraint has been folded into the
/// function being minimised, so no optimiser needs to know that two surfaces
/// are involved.
///
/// `lower` and `upper` are evaluated at the same geometry every time. Which is
/// actually lower is *not* assumed -- states can and do swap along the way, and
/// the penalty uses `|E_J - E_I|` so that a swap does not flip the sign of the
/// restoring force and send the optimiser away from the seam.
pub struct PenaltyFunctionObjective<'a, A: Objective, B: Objective> {
    lower: &'a mut A,
    upper: &'a mut B,
    options: PenaltyOptions,
    sigma: f64,
    /// The gap at the most recent evaluation, so the driver can read it
    /// without a further pair of calculations.
    last_gap: f64,
    /// The mean energy at the most recent evaluation.
    last_mean: f64,
    evaluations: usize,
}

impl<'a, A: Objective, B: Objective> PenaltyFunctionObjective<'a, A, B> {
    pub fn new(lower: &'a mut A, upper: &'a mut B, options: PenaltyOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            lower,
            upper,
            sigma: options.sigma,
            options,
            last_gap: f64::NAN,
            last_mean: f64::NAN,
            evaluations: 0,
        })
    }

    /// The energy gap at the last evaluated geometry, in hartree.
    pub fn last_gap(&self) -> f64 {
        self.last_gap
    }

    /// The mean of the two state energies at the last evaluated geometry.
    pub fn last_mean_energy(&self) -> f64 {
        self.last_mean
    }

    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Raises the penalty strength for the next macro-iteration.
    pub fn set_sigma(&mut self, sigma: f64) {
        self.sigma = sigma;
    }

    /// The penalty and its derivative with respect to the gap.
    ///
    /// Separated out because it is pure arithmetic with a known closed form,
    /// which is what the unit tests check.
    fn penalty(&self, gap: f64) -> (f64, f64) {
        let d = gap.abs();
        let denominator = d + self.options.alpha;
        let value = self.sigma * d * d / denominator;
        // d/dd [ d^2 / (d + alpha) ] = (d^2 + 2 alpha d) / (d + alpha)^2
        let derivative =
            self.sigma * (d * d + 2.0 * self.options.alpha * d) / (denominator * denominator);
        (value, derivative)
    }
}

impl<A: Objective, B: Objective> Objective for PenaltyFunctionObjective<'_, A, B> {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        let lower = self.lower.energy(x)?;
        let upper = self.upper.energy(x)?;
        let gap = upper - lower;
        self.last_gap = gap.abs();
        self.last_mean = 0.5 * (lower + upper);
        self.evaluations += 1;
        Ok(self.last_mean + self.penalty(gap).0)
    }

    fn gradient(&mut self, x: &[f64], gradient: &mut [f64]) -> Result<()> {
        let mut scratch = vec![0.0; gradient.len()];
        self.energy_gradient(x, &mut scratch)?;
        gradient.copy_from_slice(&scratch);
        Ok(())
    }

    fn energy_gradient(&mut self, x: &[f64], gradient: &mut [f64]) -> Result<f64> {
        ensure!(
            gradient.len() == x.len(),
            "the penalty gradient buffer is {} long for {} coordinates",
            gradient.len(),
            x.len()
        );
        let mut lower_gradient = vec![0.0; x.len()];
        let mut upper_gradient = vec![0.0; x.len()];
        let lower = self.lower.energy_gradient(x, &mut lower_gradient)?;
        let upper = self.upper.energy_gradient(x, &mut upper_gradient)?;

        let gap = upper - lower;
        self.last_gap = gap.abs();
        self.last_mean = 0.5 * (lower + upper);
        self.evaluations += 1;
        let (penalty, penalty_slope) = self.penalty(gap);

        // The penalty depends on |gap|, so the chain rule carries the sign of
        // the gap. Without it a state swap would reverse the restoring force.
        let direction = if gap >= 0.0 { 1.0 } else { -1.0 };
        for index in 0..x.len() {
            let mean = 0.5 * (lower_gradient[index] + upper_gradient[index]);
            let difference = upper_gradient[index] - lower_gradient[index];
            gradient[index] = mean + penalty_slope * direction * difference;
        }
        ensure!(
            gradient.iter().all(|value| value.is_finite()),
            "the penalty gradient is not finite; the state energies are probably diverging"
        );
        Ok(self.last_mean + penalty)
    }
}

/// One macro-iteration's outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct MacroIteration {
    pub sigma: f64,
    /// Energy gap after minimising at this `sigma`, in hartree.
    pub gap: f64,
    /// Mean of the two state energies, in hartree.
    pub mean_energy: f64,
    /// Whether the inner minimisation converged at this `sigma`.
    pub inner_converged: bool,
}

impl MacroIteration {
    /// The gap in electron-volts, which is how a seam is usually judged.
    pub fn gap_ev(&self) -> f64 {
        self.gap * 27.211_386_245_988
    }
}

/// Final iterate of a penalty-function search, including failed searches.
#[derive(Debug, Clone)]
pub struct ConicalIntersectionResult {
    /// True only when the final geometry passed both the energy gap
    /// criterion and the inner minimizer's convergence test.
    pub converged: bool,
    /// The intersection geometry, flattened Cartesian in bohr.
    pub coordinates: Vec<f64>,
    /// The final energy gap, in hartree. Small is the point.
    pub gap: f64,
    /// The mean of the two state energies at the intersection.
    pub mean_energy: f64,
    pub macro_iterations: Vec<MacroIteration>,
    /// Total state-pair evaluations.
    pub evaluations: usize,
    /// Set when the lower state is the SCF ground state, where linear-response
    /// TDDFT describes the intersection incorrectly.
    pub ground_state_warning: bool,
}

impl ConicalIntersectionResult {
    pub fn gap_ev(&self) -> f64 {
        self.gap * 27.211_386_245_988
    }

    /// The sentence to print when `ground_state_warning` is set.
    pub fn warning_text() -> &'static str {
        "This intersection involves the ground state, which linear-response TDDFT does not \
         describe on the same footing as the excited states: the ground state is the reference \
         rather than a root of the response equation, so the intersection has the wrong \
         dimensionality. Treat the geometry as indicative only, and use spin-flip TDDFT or a \
         multireference method for a quantitative answer."
    }
}

/// Drives the penalty function to an intersection, escalating `sigma`.
///
/// `minimise` performs one unconstrained minimisation of the objective it is
/// given, starting from the coordinates it is given, and returns the optimised
/// coordinates together with whether it converged. Passing it in rather than
/// calling a particular optimiser keeps this free of any one coordinate system
/// -- Cartesian and internal-coordinate minimisers both fit.
///
/// The escalation is the method, not a detail: the minimum of `F` coincides
/// with the true intersection only as `sigma -> infinity`, so one
/// minimisation at a fixed `sigma` lands near the seam but not on it. Each
/// macro-iteration multiplies `sigma` and re-minimises from the previous
/// result, which both tightens the gap and keeps every minimisation
/// well-conditioned.
pub fn converge_to_intersection<A, B, M>(
    start: Vec<f64>,
    lower: &mut A,
    upper: &mut B,
    pair: IntersectionPair,
    options: PenaltyOptions,
    mut minimise: M,
) -> Result<ConicalIntersectionResult>
where
    A: Objective,
    B: Objective,
    M: FnMut(&mut PenaltyFunctionObjective<'_, A, B>, Vec<f64>) -> Result<(Vec<f64>, bool)>,
{
    options.validate()?;
    ensure!(
        !start.is_empty() && start.len() % 3 == 0,
        "a conical-intersection search needs a non-empty 3N coordinate vector"
    );
    ensure!(
        start.iter().all(|value| value.is_finite()),
        "the starting geometry contains a non-finite coordinate"
    );

    let mut coordinates = start;
    let mut macro_iterations = Vec::new();
    let mut evaluations = 0usize;
    let mut sigma = options.sigma;
    let mut converged = false;
    let mut gap = f64::NAN;
    let mut mean_energy = f64::NAN;

    for _ in 0..options.maximum_macro_iterations {
        let (optimised, inner_converged, iteration_gap, iteration_mean, used) = {
            let mut objective = PenaltyFunctionObjective::new(lower, upper, options)?;
            objective.set_sigma(sigma);
            let (optimised, inner_converged) = minimise(&mut objective, coordinates.clone())?;
            ensure!(
                optimised.len() == coordinates.len() && optimised.iter().all(|x| x.is_finite()),
                "the inner minimizer returned an invalid geometry"
            );
            // Read the gap at the geometry actually returned, not at whatever
            // trial step the minimiser happened to evaluate last.
            let mut scratch = vec![0.0; optimised.len()];
            let energy = objective.energy_gradient(&optimised, &mut scratch)?;
            ensure!(energy.is_finite(), "non-finite intersection penalty energy");
            (
                optimised,
                inner_converged,
                objective.last_gap(),
                objective.last_mean_energy(),
                objective.evaluations(),
            )
        };
        coordinates = optimised;
        evaluations += used;
        gap = iteration_gap;
        mean_energy = iteration_mean;
        macro_iterations.push(MacroIteration {
            sigma,
            gap,
            mean_energy,
            inner_converged,
        });

        // The gap constrains the direction across the seam. It says
        // nothing about the energy gradient along it. If a cycle limit
        // intervenes with the target gap already attained, spend the next
        // macro-iteration relaxing the same objective. Raising sigma here
        // would merely stiffen the transverse direction. The finite macro
        // budget still bounds the number of retries, even at sigma_maximum.
        if gap <= options.gap_tolerance {
            if inner_converged {
                converged = true;
                break;
            }
            continue;
        }
        if sigma >= options.sigma_maximum {
            break;
        }
        sigma = (sigma * options.sigma_growth).min(options.sigma_maximum);
    }

    if macro_iterations.is_empty() {
        bail!("the conical-intersection search ran no macro-iterations");
    }

    Ok(ConicalIntersectionResult {
        converged,
        coordinates,
        gap,
        mean_energy,
        macro_iterations,
        evaluations,
        ground_state_warning: pair == IntersectionPair::GroundExcited,
    })
}

/// Locates a minimum-energy conical intersection with the Cartesian
/// minimiser.
///
/// The convenience form of [`converge_to_intersection`], and the one to reach
/// for first: it supplies the inner minimisation so a caller needs only the
/// two state objectives, exactly as [`super::spin_crossing::optimize_spin_crossing`]
/// needs only two spin states.
///
/// `minimum_options` controls each inner minimisation. Its default tolerances
/// are tighter than a seam search needs for the early, low-`sigma`
/// macro-iterations, so the cycle limit is what usually ends those; that is
/// intended, since an exact minimum at a small `sigma` is not a useful place
/// to spend gradients when `sigma` is about to change.
pub fn optimize_conical_intersection<A, B>(
    start: Vec<f64>,
    lower: &mut A,
    upper: &mut B,
    pair: IntersectionPair,
    options: PenaltyOptions,
    minimum_options: CartesianMinimumOptions,
) -> Result<ConicalIntersectionResult>
where
    A: Objective,
    B: Objective,
{
    converge_to_intersection(
        start,
        lower,
        upper,
        pair,
        options,
        move |objective, coordinates| {
            let result = minimize_cartesian(coordinates, objective, minimum_options.clone())?;
            Ok((result.x, result.converged))
        },
    )
}
