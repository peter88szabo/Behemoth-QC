//! Is a converged CASSCF solution a minimum? And if not, leave it.
//!
//! Every orbital optimiser here stops where the gradient vanishes, which is a
//! stationary point, not necessarily a minimum. CASSCF surfaces have many:
//! propenal CAS(6,6)/cc-pVDZ has at least nine, and the augmented-Hessian
//! strategy (like PySCF's default CIAH) stops 24 mEh above the one the
//! trust-region Newton step finds, and 32 mEh above the lowest.
//!
//! # Which Hessian
//!
//! The strategies' Hessian products hold the CI fixed. That Hessian is always
//! *stiffer* than the true one: re-optimising the CI after an orbital rotation
//! can only lower the energy further, so
//! `H_relaxed = H_oo - H_oc H_cc^{-1} H_co <= H_oo`. A point where the fixed-CI
//! Hessian is positive definite can still be a saddle of the energy the
//! two-step optimisation actually minimises. The check therefore uses
//! **CI-relaxed** products,
//!
//! ```text
//! H_relaxed v = [ g(C e^{h V}; CI re-solved) - g(C) ] / h
//! ```
//!
//! (forward difference; the exponential's commutator term vanishes at a
//! stationary point), one transform + CI solve + gradient each. The lowest
//! eigenpair comes from Davidson on these products, preconditioned by the
//! analytic diagonal.
//!
//! # Screening with the fixed-CI Hessian ([`StabilityAlgorithm::Screened`])
//!
//! A CI-relaxed product is a CI re-solve (72-86% of its cost, measured);
//! a fixed-CI product is one gradient. The fixed-CI Hessian is screened first,
//! by Davidson on those cheap products, and helps twice:
//!
//! * **A rigorous saddle test.** With fixed CI the energy is
//!   `sum_k w_k <psi_k|H(kappa)|psi_k>`; relaxed, `sum_k w_k E_k(kappa)`. For
//!   weights that do not increase with the root (one state; any equal-weight
//!   average of the lowest roots) Ky Fan's minimum principle makes the relaxed
//!   energy the lower of the two at every `kappa`, equal with equal gradient
//!   at `kappa = 0`, so `H_relaxed <= H_fixed`. A fixed-CI Ritz value clearly
//!   below zero then proves a saddle, and its vector is a direction of
//!   negative relaxed curvature to escape along -- without one relaxed product.
//! * **A starting subspace.** Otherwise its lowest Ritz vectors start the
//!   relaxed Davidson, in place of three unit vectors.
//!
//! A positive lowest relaxed Ritz value can pass the relative test once the
//! residual falls below a tenth of it. For a symmetric Hessian the residual
//! bounds the distance to *some* eigenvalue. An iterative search can still
//! miss a mode outside its starting sector. In particular, a positive Ritz
//! value alone is only an upper bound on the lowest eigenvalue. A search
//! that runs out of space or cannot expand before meeting a stopping test
//! leaves the stability of the stationary point unresolved.
//!
//! # Leaving a saddle
//!
//! With [`StabilityAction::Restart`], a negative lowest eigenvalue moves the
//! orbitals along its eigenvector -- both signs are tried, the lower energy is
//! kept -- and the optimisation restarts from there. CASSCF is variational, so
//! the lower solution reached this way is the better one.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::driver::{ci_options_for, densities_for, solve_for};
use super::generalised_fock::{orbital_gradient_reusing, OrbitalGradientInput};
use super::options::{CasscfOptions, HessianProductScheme};
use super::orbital_hessian_product::FixedDensityHessian;
use super::orbital_subspace::{precondition, small_eigh, HessianSubspace};
use super::result::CasscfResult;
use super::rotation_space::{max_abs, norm, RotationSpace};
use crate::hamiltonian::hartree_fock::RhfResult;
use super::integral_source::CasscfIntegralSource;
use crate::solver::orbital_rotation::matrix_exponential;

/// What to do after convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StabilityAction {
    /// No check: the optimiser's stationary point is returned as it is.
    Off,
    /// Report the lowest CI-relaxed Hessian eigenvalue.
    Report,
    /// Report, and restart from lower orbitals while it is negative. The
    /// default (user decision, 2026-10-01): CASSCF is variational and the
    /// lowest solution is the answer; plain optimisation stopped on saddle
    /// points 0.065 mEh (N2 CAS(12,12)) and 31 mEh (naphthalene CAS(10,10))
    /// above the minimum this reaches.
    #[default]
    Restart,
}

/// How the lowest CI-relaxed eigenvalue is found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StabilityAlgorithm {
    /// Davidson on CI-relaxed products from the three softest unit vectors; a
    /// minimum is confirmed at a residual of `max(1e-3 lambda, 2.5e-5)`. The
    /// only algorithm before 2026-10-01; kept for comparison.
    Plain,
    /// As `Plain`, but a minimum confirmed at a residual of a tenth of the
    /// lowest Ritz value. The default: never slower than `Plain` in the
    /// 2026-10-01 measurements; `Screened` was slower on naphthalene.
    #[default]
    Relative,
    /// Fixed-CI screen first (a proof of a saddle for non-increasing weights,
    /// a starting subspace otherwise), and the `Relative` confirmation. See
    /// the module documentation.
    Screened,
}

/// Screened: residual, relative to a non-negative lowest Ritz value, at which
/// it is accepted as a minimum.
const MINIMUM_RELATIVE_RESIDUAL: f64 = 0.1;
/// Fixed-CI screen: relative residual of its lowest Ritz value.
const FIXED_CI_RELATIVE_RESIDUAL: f64 = 0.05;
/// Fixed-CI Ritz vectors handed to the relaxed Davidson.
const FIXED_CI_START_VECTORS: usize = 3;
/// Fixed-CI products at most: any Ritz value already bounds the lowest
/// eigenvalue from above, so the proof of a saddle needs no converged screen,
/// and a fixed-CI product rebuilds the same integrals a relaxed one does
/// (measured 0.49 s against 0.84 s on naphthalene CAS(10,10)/cc-pVDZ).
const FIXED_CI_MAX_PRODUCTS: usize = 6;

/// Below this the lowest eigenvalue is a genuine negative curvature, not noise
/// of the finite-difference products.
pub const INSTABILITY_THRESHOLD: f64 = -1.0e-4;
/// Largest rotation angle of the displacement off a saddle.
const ESCAPE_ROTATION: f64 = 0.2;
/// Restarts attempted before giving up.
const MAX_RESTARTS: usize = 4;
const FINITE_DIFFERENCE_ROTATION: f64 = 1.0e-4;
/// A Ritz value this many thresholds below zero proves a saddle (with room
/// for the finite-difference noise of the products).
const SADDLE_CERTAINTY: f64 = 2.0;
/// Residual at which a non-negative lowest Ritz value is taken as converged:
/// a quarter of the instability threshold.
const MINIMUM_RESIDUAL: f64 = 0.25 * 1.0e-4;
const MAX_SUBSPACE: usize = 25;

/// Classification of a stationary point at the requested numerical accuracy.
/// Only negative curvature justifies a displacement along the reported mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StabilityOutcome {
    Minimum,
    Saddle,
    Inconclusive,
}

impl StabilityOutcome {
    /// Both report-only and restart workflows keep an unresolved stationary
    /// point. Its estimated mode need not be a downhill direction.
    pub(super) fn should_restart(self, action: StabilityAction) -> bool {
        self == Self::Saddle && action == StabilityAction::Restart
    }
}

/// Why the lowest-mode search stopped. The first two cases can establish a
/// saddle without converging an eigenvector, by the Rayleigh principle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StabilityStop {
    FixedCiBound,
    NegativeCurvature,
    ResidualConverged,
    SubspaceLimit,
    DependentCorrection,
}

impl StabilityStop {
    /// Use the usual curvature threshold (Eh per radian squared) only for
    /// converged estimates. The two early saddle tests already require a
    /// larger margin to allow for noise in finite-difference products.
    pub(super) fn outcome(self, lowest: f64) -> StabilityOutcome {
        match self {
            Self::FixedCiBound | Self::NegativeCurvature => StabilityOutcome::Saddle,
            Self::ResidualConverged if lowest > INSTABILITY_THRESHOLD => StabilityOutcome::Minimum,
            Self::ResidualConverged => StabilityOutcome::Saddle,
            Self::SubspaceLimit | Self::DependentCorrection => StabilityOutcome::Inconclusive,
        }
    }
}

/// Lowest orbital Hessian Ritz estimate and evidence for the classification.
#[derive(Debug, Clone)]
pub struct StabilityReport {
    /// Curvature in Eh per radian squared. This can be an unconverged estimate.
    pub lowest_eigenvalue: f64,
    /// Euclidean norm of `Hv - lambda v` on the unit Ritz vector, in the same
    /// units. For a fixed-CI bound H is the fixed-CI Hessian.
    pub residual_norm: f64,
    pub stop: StabilityStop,
    pub direction: Vec<f64>,
    pub hessian_products: usize,
    /// Compatibility flag. False for both a saddle and an inconclusive search.
    /// Use [`Self::outcome`] to distinguish them.
    pub stable: bool,
    pub seconds: f64,
    /// Of `seconds`: active-space integrals + CI solves, densities, gradients.
    pub ci_seconds: f64,
    pub density_seconds: f64,
    pub gradient_seconds: f64,
    /// Products from the CI linear response (true) or CI re-solves (false).
    pub analytic: bool,
    /// Conjugate-gradient iterations of the CI responses (analytic products).
    pub response_iterations: usize,
    /// Fixed-CI Hessian products of the screen, and their time (of `seconds`).
    pub fixed_ci_products: usize,
    pub fixed_ci_seconds: f64,
    /// `lowest_eigenvalue` is the fixed-CI Ritz value, an upper bound on the
    /// relaxed one: the saddle was proven without relaxed products.
    pub bound: bool,
}

impl StabilityReport {
    /// Interpret the estimate together with the reason the iteration ended.
    pub fn outcome(&self) -> StabilityOutcome {
        self.stop.outcome(self.lowest_eigenvalue)
    }

    /// Identical classification and residual information for library progress
    /// output and the final command-line summary, including quiet runs.
    pub fn summary(&self) -> String {
        let label = match self.outcome() {
            StabilityOutcome::Minimum => "minimum",
            StabilityOutcome::Saddle => "SADDLE POINT",
            StabilityOutcome::Inconclusive => "INCONCLUSIVE (stationary point retained)",
        };
        let reason = match self.stop {
            StabilityStop::FixedCiBound => "fixed-CI upper bound",
            StabilityStop::NegativeCurvature => "negative curvature",
            StabilityStop::ResidualConverged => "residual converged",
            StabilityStop::SubspaceLimit => "subspace limit reached",
            StabilityStop::DependentCorrection => "no independent correction",
        };
        let hessian = if self.bound { "fixed-CI" } else { "CI-relaxed" };
        format!(
            "lowest {hessian} orbital Hessian Ritz value {:+.4e}, residual {:.3e} ({reason}) -> {label}",
            self.lowest_eigenvalue, self.residual_norm
        )
    }
}

/// Whether `H_relaxed <= H_fixed` holds: weights that do not increase along
/// the roots of each block, which are the lowest roots (no root tracking).
fn relaxed_hessian_lies_below_fixed_ci(options: &CasscfOptions) -> bool {
    let non_increasing = |w: &[f64]| w.windows(2).all(|pair| pair[1] <= pair[0] + 1.0e-12);
    !options.root_tracking
        && if options.spin_blocks.is_empty() {
            non_increasing(&options.state_weights)
        } else {
            options.spin_blocks.iter().all(|block| non_increasing(&block.weights))
        }
}

/// The three rotations with the smallest analytic curvature, as unit vectors.
fn softest_unit_vectors(diagonal: &[f64]) -> Vec<Vec<f64>> {
    let mut order: Vec<usize> = (0..diagonal.len()).collect();
    order.sort_by(|&a, &b| diagonal[a].partial_cmp(&diagonal[b]).unwrap_or(std::cmp::Ordering::Equal));
    order
        .iter()
        .take(3)
        .map(|&k| {
            let mut unit = vec![0.0; diagonal.len()];
            unit[k] = 1.0;
            unit
        })
        .collect()
}

/// What the fixed-CI screen found.
struct FixedCiScreen {
    /// Lowest Ritz value; an upper bound on the fixed-CI lowest eigenvalue.
    lowest: f64,
    residual_norm: f64,
    /// Lowest Ritz vectors, ascending.
    vectors: Vec<Vec<f64>>,
    products: usize,
}

/// Davidson on the fixed-CI Hessian: stops as soon as the lowest Ritz value
/// proves negative curvature, or when it is converged to a relative residual.
fn fixed_ci_screen(diagonal: &[f64], apply: &mut super::second_order_step::HessianProduct) -> Result<FixedCiScreen> {
    let mut subspace = HessianSubspace::new();
    for unit in softest_unit_vectors(diagonal) {
        subspace.add(unit, apply)?;
    }
    loop {
        let (values, vectors) = small_eigh(&subspace.reduced_hessian())?;
        let lowest = values[0];
        let (vector, product) = subspace.expand(&vectors.column(0).to_owned());
        let residual: Vec<f64> = product.iter().zip(&vector).map(|(hv, v)| hv - lowest * v).collect();
        let residual_norm = norm(&residual);
        ensure!(lowest.is_finite() && residual_norm.is_finite(), "non-finite fixed-CI stability estimate");
        let negative = lowest < SADDLE_CERTAINTY * INSTABILITY_THRESHOLD;
        let converged = negative || residual_norm < (FIXED_CI_RELATIVE_RESIDUAL * lowest.abs()).max(MINIMUM_RESIDUAL);
        if converged
            || subspace.len() >= FIXED_CI_MAX_PRODUCTS
            || !subspace.add(precondition(&residual, diagonal, lowest), apply)?
        {
            let kept = FIXED_CI_START_VECTORS.min(values.len());
            let ritz = (0..kept).map(|k| subspace.expand(&vectors.column(k).to_owned()).0).collect();
            return Ok(FixedCiScreen { lowest, residual_norm, vectors: ritz, products: subspace.product_count });
        }
    }
}

/// Final Davidson estimate, including the products used in the relaxed search.
pub(super) struct RelaxedMode {
    pub(super) lowest: f64,
    pub(super) residual_norm: f64,
    pub(super) stop: StabilityStop,
    direction: Vec<f64>,
    products: usize,
}

/// Search in the packed, non-redundant orbital rotations. Each call to
/// `apply` supplies a CI-relaxed Hessian product. The analytic diagonal
/// preconditions the residual and does not determine the final curvature.
/// Check the evidence *before* checking the budget, so a mode resolved by
/// the last allowed product is accepted. A negative trial curvature with
/// sufficient margin certifies a saddle even for a poor eigenvector.
pub(super) fn relaxed_mode(
    diagonal: &[f64],
    start_vectors: Vec<Vec<f64>>,
    relative_confirmation: bool,
    max_subspace: usize,
    apply: &mut super::second_order_step::HessianProduct,
) -> Result<RelaxedMode> {
    let mut subspace = HessianSubspace::new();
    for vector in start_vectors.into_iter().take(max_subspace) {
        subspace.add(vector, apply)?;
    }
    ensure!(!subspace.is_empty(), "CASSCF stability has no independent starting direction");
    loop {
        let (values, vectors) = small_eigh(&subspace.reduced_hessian())?;
        let lowest = values[0];
        let (direction, product) = subspace.expand(&vectors.column(0).to_owned());
        let residual: Vec<f64> = product.iter().zip(&direction).map(|(hv, v)| hv - lowest * v).collect();
        let residual_norm = norm(&residual);
        ensure!(lowest.is_finite() && residual_norm.is_finite(), "non-finite CI-relaxed stability estimate");
        let relative_ok = relative_confirmation && lowest > 0.0 && residual_norm < MINIMUM_RELATIVE_RESIDUAL * lowest;
        let stop = if lowest < SADDLE_CERTAINTY * INSTABILITY_THRESHOLD {
            StabilityStop::NegativeCurvature
        } else if relative_ok || residual_norm < (1.0e-3 * lowest.abs()).max(MINIMUM_RESIDUAL) {
            StabilityStop::ResidualConverged
        } else if subspace.len() >= max_subspace {
            StabilityStop::SubspaceLimit
        } else if !subspace.add(precondition(&residual, diagonal, lowest), apply)? {
            StabilityStop::DependentCorrection
        } else {
            continue;
        };
        return Ok(RelaxedMode { lowest, direction, residual_norm, stop, products: subspace.product_count });
    }
}

/// Estimate the lowest CI-relaxed curvature at `result`'s orbitals. The
/// returned stop reason distinguishes an unfinished search from a minimum.
pub fn analyse(
    reference: &RhfResult,
    ao_eris: &dyn CasscfIntegralSource,
    options: &CasscfOptions,
    result: &CasscfResult,
) -> Result<StabilityReport> {
    let start = std::time::Instant::now();
    let ci_options = ci_options_for(options);
    let orbitals = &result.molecular_orbitals;
    let base = solve_for(orbitals, reference, ao_eris, options, &ci_options, None)?;
    let frozen = &base.inactive[..options.frozen_core];
    let space = RotationSpace::with_frozen(orbitals.ncols(), frozen, &base.inactive, &base.active);
    let stage_seconds = std::cell::Cell::new([0.0f64; 3]);
    let add = |stage: usize, since: std::time::Instant| {
        let mut t = stage_seconds.get();
        t[stage] += since.elapsed().as_secs_f64();
        stage_seconds.set(t);
    };
    let relaxed_gradient = |coefficients: &Array2<f64>, previous| -> Result<(Vec<f64>, Vec<f64>)> {
        let t = std::time::Instant::now();
        let solved = solve_for(coefficients, reference, ao_eris, options, &ci_options, previous)?;
        add(0, t);
        let t = std::time::Instant::now();
        let (rdms, _, _) = densities_for(&solved, options)?;
        add(1, t);
        let t = std::time::Instant::now();
        // The CI step already built the inactive Fock and (n v|w x) here.
        let analytic = orbital_gradient_reusing(
            &OrbitalGradientInput {
                molecular_orbitals: coefficients,
                core_hamiltonian: &reference.core_hamiltonian,
                ao_eris,
                inactive: &solved.inactive,
                active: &solved.active,
            },
            solved.integrals.as_ref(),
            &rdms.one_particle,
            &rdms.two_particle,
        )?;
        add(2, t);
        Ok((space.pack(&analytic.gradient), space.pack(&analytic.hessian_diagonal)))
    };
    let (gradient, diagonal) = relaxed_gradient(orbitals, None)?;
    ensure!(!diagonal.is_empty(), "CASSCF stability requires at least one non-redundant orbital rotation");
    ensure!(diagonal.iter().all(|d| d.is_finite()), "non-finite CASSCF orbital Hessian diagonal");
    let (base_rdms, _, _) = densities_for(&base, options)?;
    let screened = options.stability_algorithm == StabilityAlgorithm::Screened;
    let relative_confirmation = options.stability_algorithm != StabilityAlgorithm::Plain;

    // The fixed-CI screen: products that hold gamma and Gamma at the base
    // densities, one gradient each and no CI solve.
    let mut fixed_ci_products = 0;
    let mut fixed_ci_seconds = 0.0;
    let mut start_vectors = softest_unit_vectors(&diagonal);
    if screened {
        let t = std::time::Instant::now();
        let input = OrbitalGradientInput {
            molecular_orbitals: orbitals,
            core_hamiltonian: &reference.core_hamiltonian,
            ao_eris,
            inactive: &base.inactive,
            active: &base.active,
        };
        let local = orbital_gradient_reusing(&input, base.integrals.as_ref(), &base_rdms.one_particle, &base_rdms.two_particle)?;
        let fixed = FixedDensityHessian {
            space: &space,
            molecular_orbitals: orbitals,
            core_hamiltonian: &reference.core_hamiltonian,
            ao_eris,
            inactive: &base.inactive,
            active: &base.active,
            rdms: &base_rdms,
            gradient: &local.gradient,
            scheme: HessianProductScheme::Forward,
        };
        let screen = fixed_ci_screen(&diagonal, &mut |vector: &[f64]| fixed.apply(vector))?;
        fixed_ci_products = screen.products;
        fixed_ci_seconds = t.elapsed().as_secs_f64();
        if screen.lowest < SADDLE_CERTAINTY * INSTABILITY_THRESHOLD && relaxed_hessian_lies_below_fixed_ci(options) {
            let [ci_seconds, density_seconds, gradient_seconds] = stage_seconds.get();
            return Ok(StabilityReport {
                lowest_eigenvalue: screen.lowest,
                residual_norm: screen.residual_norm,
                stop: StabilityStop::FixedCiBound,
                stable: false,
                direction: screen.vectors[0].clone(),
                hessian_products: 0,
                seconds: start.elapsed().as_secs_f64(),
                ci_seconds,
                density_seconds,
                gradient_seconds,
                analytic: false,
                response_iterations: 0,
                fixed_ci_products,
                fixed_ci_seconds,
                bound: true,
            });
        }
        start_vectors = screen.vectors;
    }

    let base_ci = base.ci_vectors.column(0).to_vec();
    let analytic = if options.analytic_relaxed_hessian {
        super::relaxed_hessian_product::RelaxedHessian::new(
            &space,
            reference,
            ao_eris,
            options,
            orbitals,
            &base.inactive,
            &base.active,
            &base_ci,
            &base.determinants,
            &base_rdms,
        )?
    } else {
        None
    };

    let mut apply = |vector: &[f64]| -> Result<Vec<f64>> {
        if let Some(relaxed) = &analytic {
            return relaxed.apply(vector);
        }
        let h = FINITE_DIFFERENCE_ROTATION / max_abs(vector).max(1.0e-300);
        let displaced = orbitals.dot(&matrix_exponential(&(space.unpack(vector) * h)));
        let (moved, _) = relaxed_gradient(&displaced, Some(&base))?;
        Ok(moved.iter().zip(&gradient).map(|(a, b)| (a - b) / h).collect())
    };

    // Davidson for the lowest eigenvalue, started on the softest rotations
    // (plain) or on the fixed-CI screen's lowest Ritz vectors (screened).
    let mode = relaxed_mode(&diagonal, start_vectors, relative_confirmation, MAX_SUBSPACE, &mut apply)?;
    let [mut ci_seconds, mut density_seconds, mut gradient_seconds] = stage_seconds.get();
    if let Some(relaxed) = &analytic {
        let s = relaxed.statistics();
        ci_seconds += s.integral_seconds + s.response_seconds;
        density_seconds += s.density_seconds;
        gradient_seconds += s.gradient_seconds;
    }
    Ok(StabilityReport {
        lowest_eigenvalue: mode.lowest,
        residual_norm: mode.residual_norm,
        stop: mode.stop,
        stable: mode.stop.outcome(mode.lowest) == StabilityOutcome::Minimum,
        direction: mode.direction,
        hessian_products: mode.products,
        seconds: start.elapsed().as_secs_f64(),
        ci_seconds,
        density_seconds,
        gradient_seconds,
        analytic: analytic.is_some(),
        response_iterations: analytic.as_ref().map_or(0, |r| r.statistics().response_iterations),
        fixed_ci_products,
        fixed_ci_seconds,
        bound: false,
    })
}

/// Run `solve` (the plain optimisation), then check and, if asked, restart
/// from below every saddle it stops on.
pub fn optimise_to_a_minimum(
    reference: &RhfResult,
    ao_eris: &dyn CasscfIntegralSource,
    options: &CasscfOptions,
    solve: impl Fn(&RhfResult, &CasscfOptions) -> Result<CasscfResult>,
) -> Result<CasscfResult> {
    let wall = std::time::Instant::now();
    let mut inner = options.clone();
    inner.stability = StabilityAction::Off;
    let mut start = reference.clone();
    let mut result = solve(&start, &inner)?;
    // Timings of the optimisations a restart replaced, and the stability work.
    let mut earlier = super::options::CasscfTimings::default();
    let mut stability_seconds = 0.0;
    let finish = |mut result: CasscfResult, earlier: &super::options::CasscfTimings, stability_seconds: f64| {
        let t = &mut result.timings;
        t.transformation_seconds += earlier.transformation_seconds;
        t.ci_seconds += earlier.ci_seconds;
        t.density_seconds += earlier.density_seconds;
        t.gradient_seconds += earlier.gradient_seconds;
        t.hessian_seconds += earlier.hessian_seconds;
        t.hessian_products += earlier.hessian_products;
        t.energy_evaluations += earlier.energy_evaluations;
        t.root_check_seconds += earlier.root_check_seconds;
        t.stability_seconds = stability_seconds;
        t.wall_seconds = wall.elapsed().as_secs_f64();
        result
    };
    for attempt in 0..=MAX_RESTARTS {
        let report = analyse(reference, ao_eris, &inner, &result)?;
        stability_seconds += report.seconds;
        if options.verbosity > 0 {
            println!(
                "  stability: {} ({} {} products{}{}, {:.2} s: CI {:.2}, densities {:.2}, gradient {:.2}{})",
                report.summary(),
                report.hessian_products,
                if report.analytic { "analytic" } else { "finite-difference" },
                if report.analytic { format!(", {} CI response iterations", report.response_iterations) } else { String::new() },
                if report.fixed_ci_products > 0 { format!(" + {} fixed-CI", report.fixed_ci_products) } else { String::new() },
                report.seconds,
                report.ci_seconds,
                report.density_seconds,
                report.gradient_seconds,
                if report.fixed_ci_products > 0 { format!(", fixed-CI screen {:.2}", report.fixed_ci_seconds) } else { String::new() }
            );
        }
        let restart = report.outcome().should_restart(options.stability);
        let direction = report.direction.clone();
        result.stability = Some(report);
        if !restart || attempt == MAX_RESTARTS {
            return Ok(finish(result, &earlier, stability_seconds));
        }
        // Step off the saddle along the negative mode, whichever way is lower.
        let escape = std::time::Instant::now();
        let ci_options = ci_options_for(&inner);
        let solved = solve_for(&result.molecular_orbitals, reference, ao_eris, &inner, &ci_options, None)?;
        let space = RotationSpace::with_frozen(
            result.molecular_orbitals.ncols(),
            &solved.inactive[..inner.frozen_core],
            &solved.inactive,
            &solved.active,
        );
        let scale = ESCAPE_ROTATION / max_abs(&direction).max(1.0e-300);
        let mut best: Option<(f64, Array2<f64>)> = None;
        for sign in [1.0, -1.0] {
            let kappa = space.unpack(&direction) * (sign * scale);
            let moved = result.molecular_orbitals.dot(&matrix_exponential(&kappa));
            let trial = solve_for(&moved, reference, ao_eris, &inner, &ci_options, Some(&solved))?;
            let (_, energy, _) = densities_for(&trial, &inner)?;
            if best.as_ref().map_or(true, |(e, _)| energy < *e) {
                best = Some((energy, moved));
            }
        }
        let (energy, moved) = best.expect("two trials were made");
        if options.verbosity > 0 {
            println!(
                "  stability: restarting from {energy:.10} Eh, {:.2e} below the saddle",
                result.energy - energy
            );
        }
        stability_seconds += escape.elapsed().as_secs_f64();
        start.molecular_orbitals = moved;
        let previous_energy = result.energy;
        let previous_iterations = result.iterations;
        let t = &result.timings;
        earlier.transformation_seconds += t.transformation_seconds;
        earlier.ci_seconds += t.ci_seconds;
        earlier.density_seconds += t.density_seconds;
        earlier.gradient_seconds += t.gradient_seconds;
        earlier.hessian_seconds += t.hessian_seconds;
        earlier.hessian_products += t.hessian_products;
        earlier.energy_evaluations += t.energy_evaluations;
        earlier.root_check_seconds += t.root_check_seconds;
        let mut restarted = solve(&start, &inner)?;
        restarted.iterations += previous_iterations;
        if restarted.energy > previous_energy + 1.0e-8 {
            // The restart went uphill: it converged above the saddle point it
            // left (another stationary point, reached from the step off the
            // saddle). CASSCF is variational; keep the lower result, whose
            // report already says it is a saddle point.
            if options.verbosity > 0 {
                println!(
                    "  stability: the restart converged to {:.10} Eh, {:.2e} Eh ABOVE the saddle point; keeping the lower saddle-point result",
                    restarted.energy,
                    restarted.energy - previous_energy
                );
            }
            // its own timings were already booked in `earlier`; carry the
            // restart's instead so the totals count both once
            result.timings = restarted.timings;
            result.iterations = restarted.iterations;
            return Ok(finish(result, &earlier, stability_seconds));
        }
        result = restarted;
        if result.energy > previous_energy - 1.0e-8 {
            // The restart came back to the same place; report and stop.
            let report = analyse(reference, ao_eris, &inner, &result)?;
            stability_seconds += report.seconds;
            result.stability = Some(report);
            return Ok(finish(result, &earlier, stability_seconds));
        }
    }
    Ok(finish(result, &earlier, stability_seconds))
}
