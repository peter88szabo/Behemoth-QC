use std::ops::Range;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule_integrals::PackedAoEri;

use super::amplitudes::solve_amplitudes;
use super::integral_set::PccdIntegralSet;
use super::integrals::PccdIntegrals;
use super::integrals_four_centre::FourCentrePccdIntegrals;
use super::inactive_fock::{
    exact_core_screening, factor_core_screening, fitted_core_screening, CoreScreening,
};
use super::integrals_factors::FactorPccdIntegrals;
use crate::integrals::cholesky_eri::CholeskyFactors;
use super::integrals_ri::FittedPccdIntegrals;
use super::options::{PccdOptions, PccdOrbitalSolver};
use super::orbital_trust_region::{optimise_orbitals_trust_region, StepMode};
use super::orbital_gradient::{gradient_norm, orbital_gradient};
use crate::solver::orbital_rotation::{
    antisymmetrise, matrix_exponential, rotate_active_orbitals,
};
use super::output::print_pccd_result;
use super::pccd_timings::PccdTimings;
use super::rdm::response_density_matrices;
use super::result::PccdResult;
use super::z_amplitudes::solve_multipliers;

/// Euclidean inner product of two flattened matrices.
fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right.iter()).map(|(a, b)| a * b).sum()
}

/// Which integral source a run uses.
enum Source<'a> {
    Exact(&'a PackedAoEri),
    Fitted(&'a InCoreRiJk),
    /// Pivoted-Cholesky or whitened RI factors, as CASSCF holds them.
    Factors(&'a CholeskyFactors),
}

impl<'a> Source<'a> {
    fn auxiliary_basis(&self, coefficients: &Array2<f64>) -> Option<String> {
        match self {
            Source::Exact(_) => None,
            Source::Factors(factors) => Some(match &factors.auxiliary_basis {
                Some(name) => format!("{name} (whitened RI factors)"),
                None => format!("Cholesky vectors, threshold {:.0e}", factors.threshold),
            }),
            Source::Fitted(provider) => Some(
                FittedPccdIntegrals::new(
                    provider,
                    coefficients,
                    Array2::zeros((0, 0)),
                    0..0,
                    0,
                    1,
                )
                .auxiliary_basis_name()
                .to_string(),
            ),
        }
    }
}

/// Everything a pCCD run needs that does not change as the orbitals rotate.
pub(super) struct Engine<'a> {
    source: Source<'a>,
    core_hamiltonian: &'a Array2<f64>,
    nuclear_repulsion: f64,
    pub(super) active: Range<usize>,
    pub(super) occupied: usize,
    pub(super) options: &'a PccdOptions,
}

/// One evaluation of the pCCD energy at a given set of orbitals.
pub(super) struct Evaluation {
    pub(super) integrals: PccdIntegralSet,
    /// Nuclear repulsion plus the determinant energy of these orbitals.
    pub(super) reference_energy: f64,
    pub(super) amplitudes: Array2<f64>,
    pub(super) correlation_energy: f64,
    pub(super) total_energy: f64,
    pub(super) iterations: usize,
    pub(super) residual_norm: f64,
}

impl<'a> Engine<'a> {
    /// The frozen core's screening of the active space, at these orbitals.
    ///
    /// Rebuilt at every orbital step because the core orbitals rotate with
    /// everything else when the active space is optimised -- they are not
    /// varied themselves, but they are still expressed in the same
    /// coefficients, and a core Fock frozen at the starting orbitals would
    /// screen the wrong shape.
    pub(super) fn core_screening(&self, coefficients: &Array2<f64>) -> Result<CoreScreening> {
        let frozen = self.active.start;
        match self.source {
            Source::Exact(eris) => {
                exact_core_screening(self.core_hamiltonian, coefficients, frozen, eris)
            }
            Source::Fitted(provider) => {
                fitted_core_screening(self.core_hamiltonian, coefficients, frozen, provider)
            }
            Source::Factors(factors) => {
                factor_core_screening(self.core_hamiltonian, coefficients, frozen, factors)
            }
        }
    }

    /// The effective one-electron Hamiltonian in the active orbital basis.
    ///
    /// With no frozen core this is the bare core Hamiltonian. With one it is
    /// the inactive Fock, so the active orbitals feel the core electrons they
    /// are not correlating. See [`super::inactive_fock`].
    fn one_electron(&self, screening: &CoreScreening, coefficients: &Array2<f64>) -> Array2<f64> {
        let block = coefficients
            .slice(ndarray::s![.., self.active.clone()])
            .to_owned();
        block.t().dot(&screening.fock_ao.dot(&block))
    }

    pub(super) fn integrals<'c>(
        &'c self,
        screening: &CoreScreening,
        coefficients: &'c Array2<f64>,
    ) -> Box<dyn PccdIntegrals + 'c> {
        let one_electron = self.one_electron(screening, coefficients);
        match self.source {
            Source::Exact(ao_eris) => Box::new(FourCentrePccdIntegrals::new(
                ao_eris,
                coefficients,
                one_electron,
                self.active.clone(),
                self.occupied,
                self.options.max_memory_mb,
            )),
            Source::Fitted(provider) => Box::new(FittedPccdIntegrals::new(
                provider,
                coefficients,
                one_electron,
                self.active.clone(),
                self.occupied,
                self.options.max_memory_mb,
            )),
            Source::Factors(factors) => Box::new(FactorPccdIntegrals::new(
                factors,
                coefficients,
                one_electron,
                self.active.clone(),
                self.occupied,
            )),
        }
    }

    /// Builds integrals, solves the amplitudes, returns the total energy.
    pub(super) fn evaluate(&self, coefficients: &Array2<f64>) -> Result<Evaluation> {
        let screening = self.core_screening(coefficients)?;
        let integrals = self
            .integrals(&screening, coefficients)
            .integral_set()
            .context("building the pCCD integrals")?;
        let slices = integrals.slices();
        let symmetry_error = slices.pair_symmetry_error();
        ensure!(
            symmetry_error <= 1.0e-10,
            "the pCCD integral slices give |<ii|aa> - <ia|ai>| = {symmetry_error:.3e}; those \
             are (ia|ia) and (ia|ai), the same integral for real orbitals, so the integral \
             source is not using the convention the amplitude equations were written against"
        );

        let denominators = integrals.pair_denominators();
        let solution = solve_amplitudes(&slices, &denominators, self.options)?;
        ensure!(
            solution.converged,
            "the pCCD amplitude equations did not converge in {} iterations; the largest \
             residual was {:.3e} against a threshold of {:.3e}",
            solution.iterations,
            solution.residual_norm,
            self.options.amplitude_threshold
        );

        // The determinant energy of the *active* orbitals in the inactive Fock,
        // plus the frozen core's own constant. Together these are the energy of
        // the whole closed-shell determinant, which is what the correlation
        // energy is measured from.
        let reference_energy =
            self.nuclear_repulsion + screening.energy + integrals.determinant_energy();
        let total_energy = reference_energy + solution.correlation_energy;

        Ok(Evaluation {
            integrals,
            reference_energy,
            amplitudes: solution.amplitudes,
            correlation_energy: solution.correlation_energy,
            total_energy,
            iterations: solution.iterations,
            residual_norm: solution.residual_norm,
        })
    }
}

/// The active occupied and virtual molecular-orbital ranges for a reference.
fn active_window(reference: &RhfResult, options: &PccdOptions) -> Result<(Range<usize>, usize)> {
    let number_of_orbitals = reference.molecular_orbitals.ncols();
    let occupied_orbitals = reference.occupied_orbitals;

    ensure!(
        reference.converged,
        "pCCD requires a converged Hartree-Fock reference"
    );
    ensure!(
        options.frozen_occupied_orbitals < occupied_orbitals,
        "pCCD was asked to freeze {} of {occupied_orbitals} occupied orbitals, \
         which leaves no correlated pair",
        options.frozen_occupied_orbitals
    );
    ensure!(
        options.frozen_virtual_orbitals < number_of_orbitals - occupied_orbitals,
        "pCCD was asked to freeze {} of {} virtual orbitals, which leaves nothing to excite into",
        options.frozen_virtual_orbitals,
        number_of_orbitals - occupied_orbitals
    );
    ensure!(
        reference.orbital_energies.len() == number_of_orbitals,
        "the reference carries {} orbital energies for {number_of_orbitals} orbitals",
        reference.orbital_energies.len()
    );

    Ok((
        options.frozen_occupied_orbitals..(number_of_orbitals - options.frozen_virtual_orbitals),
        occupied_orbitals - options.frozen_occupied_orbitals,
    ))
}

fn packed_eris(reference: &RhfResult) -> Result<&PackedAoEri> {
    reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "exact pCCD needs the reference's packed AO electron-repulsion integrals, but \
                 this Hartree-Fock result retained none; use the fitted entry point with a \
                 fitting domain rather than having a density-fitted reference silently treated \
                 as exact"
            )
        })
}

fn build_result(
    evaluation: Evaluation,
    multipliers: Array2<f64>,
    coefficients: Array2<f64>,
    auxiliary_basis: Option<String>,
    orbital_optimised: bool,
    orbital_iterations: usize,
    orbital_gradient_norm: f64,
    scf_energy: f64,
    active_occupied: usize,
    active_virtual: usize,
    options: &PccdOptions,
    timings: PccdTimings,
) -> PccdResult {
    PccdResult {
        reference_energy: evaluation.reference_energy,
        scf_energy,
        correlation_energy: evaluation.correlation_energy,
        total_energy: evaluation.total_energy,
        amplitudes: evaluation.amplitudes,
        multipliers,
        orbitals: coefficients,
        converged: true,
        iterations: evaluation.iterations,
        residual_norm: evaluation.residual_norm,
        orbital_optimised,
        orbital_iterations,
        orbital_gradient_norm,
        auxiliary_basis,
        active_occupied,
        active_virtual,
        frozen_occupied: options.frozen_occupied_orbitals,
        frozen_virtual: options.frozen_virtual_orbitals,
        timings,
    }
}

/// Runs pCCD on frozen reference orbitals, exact integrals.
pub fn closed_shell_pccd(reference: &RhfResult, options: &PccdOptions) -> Result<PccdResult> {
    run(reference, Source::Exact(packed_eris(reference)?), options, false)
}

/// Runs pCCD on frozen reference orbitals, density-fitted integrals.
pub fn closed_shell_pccd_fitted(
    reference: &RhfResult,
    provider: &InCoreRiJk,
    options: &PccdOptions,
) -> Result<PccdResult> {
    run(reference, Source::Fitted(provider), options, false)
}

/// Runs orbital-optimised pCCD, exact integrals.
///
/// This is the size-consistent method. See [`optimise_orbitals`].
pub fn closed_shell_oo_pccd(reference: &RhfResult, options: &PccdOptions) -> Result<PccdResult> {
    run(reference, Source::Exact(packed_eris(reference)?), options, true)
}

/// Runs orbital-optimised pCCD on given packed AO integrals (the reference
/// need not hold them; CASSCF builds its own).
pub fn closed_shell_oo_pccd_on_eris(
    reference: &RhfResult,
    eris: &PackedAoEri,
    options: &PccdOptions,
) -> Result<PccdResult> {
    run(reference, Source::Exact(eris), options, true)
}

/// Runs orbital-optimised pCCD on three-index factors (pivoted Cholesky or
/// whitened RI), the integrals a Cholesky or RI CASSCF already holds.
pub fn closed_shell_oo_pccd_on_factors(
    reference: &RhfResult,
    factors: &CholeskyFactors,
    options: &PccdOptions,
) -> Result<PccdResult> {
    run(reference, Source::Factors(factors), options, true)
}

/// Runs orbital-optimised pCCD, density-fitted integrals.
pub fn closed_shell_oo_pccd_fitted(
    reference: &RhfResult,
    provider: &InCoreRiJk,
    options: &PccdOptions,
) -> Result<PccdResult> {
    run(reference, Source::Fitted(provider), options, true)
}

fn run(
    reference: &RhfResult,
    source: Source<'_>,
    options: &PccdOptions,
    optimise: bool,
) -> Result<PccdResult> {
    options.validate()?;
    let (active, occupied) = active_window(reference, options)?;
    let active_virtual = active.len() - occupied;
    let auxiliary_basis = source.auxiliary_basis(&reference.molecular_orbitals);

    let start = Instant::now();
    let engine = Engine {
        source,
        core_hamiltonian: &reference.core_hamiltonian,
        nuclear_repulsion: reference.nuclear_repulsion_energy,
        active: active.clone(),
        occupied,
        options,
    };

    let coefficients = reference.molecular_orbitals.clone();
    let mut timings = PccdTimings::default();

    let (evaluation, orbitals, orbital_iterations, gradient) = if optimise {
        // A frozen core needs no core-active gradient block, because the core
        // is not rotated: PyBEST's documentation is explicit that frozen
        // orbitals "are neither optimized during the orbital optimization, nor
        // are they included in the amplitude equations". The rotation space is
        // the active window either way; the core enters only through the
        // inactive Fock. See [`super::inactive_fock`].
        match options.orbital_solver {
            PccdOrbitalSolver::TrustRegion => {
                optimise_orbitals_trust_region(&engine, coefficients, StepMode::Newton, &mut timings)?
            }
            PccdOrbitalSolver::TrustRegionDescent => {
                optimise_orbitals_trust_region(&engine, coefficients, StepMode::Descent, &mut timings)?
            }
            PccdOrbitalSolver::LineSearch => optimise_orbitals(&engine, coefficients, &mut timings)?,
        }
    } else {
        let amplitude_start = Instant::now();
        let evaluation = engine.evaluate(&coefficients)?;
        timings.amplitudes = amplitude_start.elapsed().as_secs_f64();
        (evaluation, coefficients, 0, f64::NAN)
    };

    // Lambda at the final orbitals: the response densities, occupations and
    // orbital entanglement (`orbital_entanglement.rs`) all need it. One more
    // linear solve of the amplitude equations' size.
    let lambda_start = Instant::now();
    let lambda = solve_multipliers(
        &evaluation.integrals.slices(),
        &evaluation.integrals.pair_denominators(),
        &evaluation.amplitudes,
        options,
    )?;
    ensure!(
        lambda.converged,
        "the pCCD Lambda equations did not converge in {} iterations at the final orbitals; \
         the largest residual was {:.3e}",
        lambda.iterations,
        lambda.residual_norm
    );
    timings.multipliers += lambda_start.elapsed().as_secs_f64();

    timings.total = start.elapsed().as_secs_f64();

    let result = build_result(
        evaluation,
        lambda.multipliers,
        orbitals,
        auxiliary_basis,
        optimise,
        orbital_iterations,
        gradient,
        reference.total_energy,
        occupied,
        active_virtual,
        options,
        timings,
    );

    if options.verbosity > 0 {
        print_pccd_result(&result);
    }
    Ok(result)
}

/// Variational orbital optimisation for pCCD.
///
/// # The step
///
/// The exact orbital gradient is built from the response density matrices, so
/// it is the true derivative of the converged pCCD energy. The step direction
/// divides it by a **diagonal preconditioner**, following PyBEST, which uses a
/// diagonal approximation to the Hessian rather than the exact one -- its own
/// documentation recommends evaluating the exact Hessian "only for small
/// molecules or basis sets", and QuAcK's exact route is `O(N^7)` with a dense
/// `N^2 x N^2` inverse.
///
/// The preconditioner here is the Fock-difference form
/// `H(p,q) ~ 4 |(f_q - f_p)(gamma_p - gamma_q)|`, floored and level-shifted so
/// it is strictly positive. It is deliberately *not* PyBEST's exact diagonal
/// Hessian: a preconditioner only sets the convergence path, while the gradient
/// sets where the optimisation stops, and only the gradient is validated
/// against finite differences. A better preconditioner would reduce the
/// iteration count and change nothing else.
///
/// # Why there is a line search
///
/// The energy is not guaranteed to fall along a quasi-Newton step built from a
/// diagonal approximation, and pCCD is used exactly where the surface is
/// difficult. Backtracking on the true pCCD energy makes every accepted
/// iteration a descent step, which is what lets a crude preconditioner be safe.
fn optimise_orbitals(
    engine: &Engine<'_>,
    mut coefficients: Array2<f64>,
    timings: &mut PccdTimings,
) -> Result<(Evaluation, Array2<f64>, usize, f64)> {
    let options = engine.options;
    let orbitals = engine.active.len();

    let amplitude_start = Instant::now();
    let mut current = engine.evaluate(&coefficients)?;
    timings.amplitudes += amplitude_start.elapsed().as_secs_f64();

    let mut iterations = 0usize;
    let mut norm = f64::INFINITY;

    // L-BFGS history of (step, gradient change, 1 / y.s), most recent last.
    let mut history: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();
    let mut previous_gradient: Option<Vec<f64>> = None;
    let mut pending_step: Option<Vec<f64>> = None;

    while iterations < options.max_orbital_iterations {
        iterations += 1;

        // Lambda multipliers and the response densities they define.
        let lambda_start = Instant::now();
        let slices = current.integrals.slices();
        let denominators = current.integrals.pair_denominators();
        let lambda = solve_multipliers(&slices, &denominators, &current.amplitudes, options)?;
        ensure!(
            lambda.converged,
            "the pCCD Lambda equations did not converge in {} iterations; the largest residual \
             was {:.3e}",
            lambda.iterations,
            lambda.residual_norm
        );
        timings.multipliers += lambda_start.elapsed().as_secs_f64();

        let densities = response_density_matrices(
            &current.amplitudes,
            &lambda.multipliers,
            engine.occupied,
        );

        let gradient_start = Instant::now();
        let screening = engine.core_screening(&coefficients)?;
        let gradient_integrals = engine
            .integrals(&screening, &coefficients)
            .gradient_integrals()
            .context("building the pCCD orbital-gradient integrals")?;
        let gradient = orbital_gradient(&current.integrals, &gradient_integrals, &densities)?;
        timings.orbital_gradient += gradient_start.elapsed().as_secs_f64();

        // Close the L-BFGS pair from the previous iteration, now that the new
        // gradient is available.
        if let (Some(step_vector), Some(old)) = (pending_step.take(), previous_gradient.as_ref()) {
            let change: Vec<f64> = gradient
                .iter()
                .zip(old.iter())
                .map(|(new, previous)| new - previous)
                .collect();
            let curvature_product = dot(&step_vector, &change);
            if curvature_product > 1.0e-12 {
                history.push((step_vector, change, 1.0 / curvature_product));
                if history.len() > options.orbital_history {
                    history.remove(0);
                }
            }
        }

        norm = gradient_norm(&gradient);
        if options.verbosity > 1 {
            println!(
                "  pCCD orbital iteration {iterations:>3}   E = {:>18.12}   |g| = {norm:>10.3e}",
                current.total_energy
            );
            // DIAGNOSTIC (temporary)
            let tmax = current.amplitudes.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let gmin = densities.one_particle.iter().copied().fold(f64::INFINITY, f64::min);
            let gmax = densities.one_particle.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            println!("      DIAG max|t| {tmax:.4e} gamma [{gmin:.3e}, {gmax:.6}] amp_iter {}", current.iterations);
        }
        if norm < options.orbital_threshold {
            break;
        }

        // Quasi-Newton direction: L-BFGS over a floored diagonal preconditioner.
        //
        // The diagonal alone is not enough. Its Fock-difference estimate is
        // close to zero for the nearly flat occupied-occupied and
        // virtual-virtual rotations, so it has to be floored to stop them
        // blowing up early on -- and that same floor then caps how fast they
        // converge later, at a rate of (true curvature / floor). Tuning the
        // floor trades one system against another: relaxing it converges water
        // in STO-3G faster and makes 6-31G wander.
        //
        // L-BFGS removes the trade-off. The floored diagonal is only the
        // initial Hessian; the curvature the floor is hiding is recovered from
        // the (step, gradient-change) history, and no per-system tuning is
        // left. Pairs failing the curvature condition `y.s > 0` are dropped,
        // which is what keeps the approximation positive definite on a surface
        // that is not convex.
        let fock = current.integrals.diagonal_fock();
        let mut curvature = Array2::<f64>::zeros((orbitals, orbitals));
        for p in 0..orbitals {
            for q in 0..orbitals {
                let estimate = 4.0
                    * ((fock[q] - fock[p])
                        * (densities.one_particle[p] - densities.one_particle[q]))
                        .abs();
                curvature[(p, q)] = estimate.max(options.orbital_curvature_floor);
            }
        }

        let flat_gradient: Vec<f64> = gradient.iter().copied().collect();
        let mut q_vector = flat_gradient.clone();
        let mut alphas = vec![0.0f64; history.len()];
        for (index, (step_vector, change, rho)) in history.iter().enumerate().rev() {
            let alpha = rho * dot(step_vector, &q_vector);
            alphas[index] = alpha;
            for (target, value) in q_vector.iter_mut().zip(change.iter()) {
                *target -= alpha * value;
            }
        }
        // Apply the initial Hessian inverse, the floored diagonal.
        for (value, curve) in q_vector.iter_mut().zip(curvature.iter()) {
            *value /= curve;
        }
        for (index, (step_vector, change, rho)) in history.iter().enumerate() {
            let beta = rho * dot(change, &q_vector);
            let scale = alphas[index] - beta;
            for (target, value) in q_vector.iter_mut().zip(step_vector.iter()) {
                *target += scale * value;
            }
        }

        let mut step = Array2::from_shape_vec((orbitals, orbitals), q_vector)
            .expect("the L-BFGS direction has the gradient's shape");
        step *= -1.0;

        let direction = antisymmetrise(&step);

        // Line search on the true pCCD energy, in both directions.
        //
        // Backtracking alone is not enough here. The preconditioner is floored
        // to keep the nearly flat rotations from blowing up, which makes the
        // step for those directions far too *short* rather than too long, and a
        // search that only ever halves from one can never recover the missing
        // length -- the optimisation then converges linearly at a rate set by
        // the floor. Doubling while the energy keeps falling costs one extra
        // evaluation per accepted expansion and removes that dependence.
        let line_search_start = Instant::now();
        let mut evaluate_at = |scale: f64| {
            let rotation = matrix_exponential(&(&direction * scale));
            let trial_coefficients =
                rotate_active_orbitals(&coefficients, engine.active.clone(), &rotation);
            engine
                .evaluate(&trial_coefficients)
                .ok()
                .map(|trial| (trial, trial_coefficients))
        };

        let mut scale = 1.0f64;
        let mut accepted = None;
        for _ in 0..options.orbital_line_search_steps {
            match evaluate_at(scale) {
                Some((trial, trial_coefficients))
                    if trial.total_energy < current.total_energy =>
                {
                    accepted = Some((trial, trial_coefficients, scale));
                    break;
                }
                _ => scale *= 0.5,
            }
        }

        // Expand while doubling keeps lowering the energy.
        if let Some((best, best_coefficients, best_scale)) = accepted.take() {
            let mut best = best;
            let mut best_coefficients = best_coefficients;
            let mut best_scale = best_scale;
            for _ in 0..options.orbital_line_search_steps {
                let longer = best_scale * 2.0;
                match evaluate_at(longer) {
                    Some((trial, trial_coefficients))
                        if trial.total_energy < best.total_energy =>
                    {
                        best = trial;
                        best_coefficients = trial_coefficients;
                        best_scale = longer;
                    }
                    _ => break,
                }
            }
            scale = best_scale;
            accepted = Some((best, best_coefficients, best_scale));
        }
        let accepted = accepted.map(|(trial, coefficients, _)| (trial, coefficients));
        // Every line-search trial is a full amplitude solve, so it belongs in
        // the amplitude timing rather than vanishing into the total.
        timings.amplitudes += line_search_start.elapsed().as_secs_f64();

        // The accepted displacement in parameter space, for the L-BFGS pair.
        let taken: Vec<f64> = (&direction * scale).iter().copied().collect();

        match accepted {
            Some((trial, trial_coefficients)) => {
                current = trial;
                coefficients = trial_coefficients;
                previous_gradient = Some(flat_gradient.clone());
                pending_step = Some(taken);
            }
            None => {
                if options.verbosity > 0 {
                    println!(
                        "  pCCD orbital optimisation stopped: no energy-lowering step found at \
                         |g| = {norm:.3e}"
                    );
                }
                break;
            }
        }
    }

    ensure!(
        norm < options.orbital_threshold,
        "pCCD orbital optimisation did not converge in {iterations} iterations; the largest \
         gradient element was {norm:.3e} against a threshold of {:.3e}",
        options.orbital_threshold
    );

    Ok((current, coefficients, iterations, norm))
}

/// The ported diagonal Hessian against central second differences of the
/// converged pCCD energy, for the listed window pairs `(p, q)`, at the
/// reference orbitals: `(analytic, numerical)` per pair.
#[cfg(test)]
pub(super) fn diagonal_hessian_against_finite_differences(
    reference: &RhfResult,
    options: &PccdOptions,
    displacement: f64,
    pairs: &[(usize, usize)],
) -> Result<Vec<(f64, f64)>> {
    let (active, occupied) = active_window(reference, options)?;
    let engine = Engine {
        source: Source::Exact(packed_eris(reference)?),
        core_hamiltonian: &reference.core_hamiltonian,
        nuclear_repulsion: reference.nuclear_repulsion_energy,
        active: active.clone(),
        occupied,
        options,
    };
    let coefficients = reference.molecular_orbitals.clone();
    let current = engine.evaluate(&coefficients)?;
    let lambda = solve_multipliers(
        &current.integrals.slices(),
        &current.integrals.pair_denominators(),
        &current.amplitudes,
        options,
    )?;
    let densities = response_density_matrices(&current.amplitudes, &lambda.multipliers, occupied);
    let hessian = super::orbital_hessian_diagonal::diagonal_orbital_hessian(&current.integrals, &densities);
    let orbitals = active.len();
    let mut result = Vec::new();
    for &(p, q) in pairs {
        let mut generator = Array2::<f64>::zeros((orbitals, orbitals));
        generator[(p, q)] = 1.0;
        generator[(q, p)] = -1.0;
        let mut energies = [0.0f64; 2];
        for (slot, sign) in [(0usize, 1.0f64), (1, -1.0)] {
            let rotation = matrix_exponential(&(&generator * (sign * displacement)));
            let moved = rotate_active_orbitals(&coefficients, active.clone(), &rotation);
            energies[slot] = engine.evaluate(&moved)?.total_energy;
        }
        let numerical = (energies[0] - 2.0 * current.total_energy + energies[1]) / (displacement * displacement);
        result.push((hessian[(p, q)], numerical));
    }
    Ok(result)
}

/// Analytic and finite-difference orbital gradients at the reference orbitals.
///
/// The finite-difference value differentiates the **converged** pCCD total
/// energy with respect to a single antisymmetric rotation parameter, so it
/// includes the amplitude relaxation that the Lambda multipliers exist to
/// account for. If the response density matrices, the Lambda equations or the
/// gradient contraction are wrong, this disagrees; nothing else in the module
/// tests all three together.
#[cfg(test)]
pub(super) fn gradient_against_finite_differences(
    reference: &RhfResult,
    options: &PccdOptions,
    displacement: f64,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let (active, occupied) = active_window(reference, options)?;
    let engine = Engine {
        source: Source::Exact(packed_eris(reference)?),
        core_hamiltonian: &reference.core_hamiltonian,
        nuclear_repulsion: reference.nuclear_repulsion_energy,
        active: active.clone(),
        occupied,
        options,
    };
    let coefficients = reference.molecular_orbitals.clone();

    // Analytic gradient from the response density matrices.
    let current = engine.evaluate(&coefficients)?;
    let slices = current.integrals.slices();
    let denominators = current.integrals.pair_denominators();
    let lambda = solve_multipliers(&slices, &denominators, &current.amplitudes, options)?;
    ensure!(lambda.converged, "the Lambda equations must converge first");
    let densities =
        response_density_matrices(&current.amplitudes, &lambda.multipliers, occupied);
    let screening = engine.core_screening(&coefficients)?;
    let gradient_integrals = engine
        .integrals(&screening, &coefficients)
        .gradient_integrals()?;
    let analytic = orbital_gradient(&current.integrals, &gradient_integrals, &densities)?;

    // Central differences on one antisymmetric parameter at a time.
    let orbitals = active.len();
    let mut numerical = Array2::<f64>::zeros((orbitals, orbitals));
    for p in 0..orbitals {
        for q in (p + 1)..orbitals {
            let mut generator = Array2::<f64>::zeros((orbitals, orbitals));
            generator[(p, q)] = 1.0;
            generator[(q, p)] = -1.0;

            let mut energies = [0.0f64; 2];
            for (slot, sign) in [(0usize, 1.0f64), (1, -1.0)] {
                let rotation = matrix_exponential(&(&generator * (sign * displacement)));
                let moved = rotate_active_orbitals(&coefficients, active.clone(), &rotation);
                energies[slot] = engine.evaluate(&moved)?.total_energy;
            }
            let derivative = (energies[0] - energies[1]) / (2.0 * displacement);
            numerical[(p, q)] = derivative;
            numerical[(q, p)] = -derivative;
        }
    }

    Ok((analytic, numerical))
}
