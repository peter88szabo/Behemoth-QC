//! The CASSCF macro-iteration.
//!
//! ```text
//! 1. transform integrals to the current orbitals
//! 2. solve the CI problem there
//! 3. build the active-space density matrices
//! 4. build the generalised Fock and the orbital gradient
//! 5. stop if the gradient and the energy change are both small
//! 6. step the orbitals and repeat
//! ```
//!
//! # Two-step, not one-step
//!
//! The CI coefficients are re-converged at every set of orbitals rather than
//! optimised together with them. That costs more iterations than a second-order
//! method near convergence, but it converges from poor starting orbitals far
//! more reliably, and it uses the existing CI solver unchanged — which is most
//! of why this module is small.
//!
//! # The orbital step
//!
//! BFGS on the independent rotation parameters, with a backtracking line
//! search. The independent parameters are the strictly-lower-triangular
//! entries of the antisymmetric `kappa`: the upper triangle is fixed by
//! antisymmetry and the diagonal is zero, so optimising all `n^2` entries
//! would be optimising along directions that do not exist.
//!
//! Rotations *within* a class — inactive-inactive, active-active,
//! virtual-virtual — are excluded. They leave the energy exactly invariant
//! (they only relabel orbitals inside a space the CI already spans), so their
//! gradient is zero and their curvature is zero, and a quasi-Newton method
//! handed an exactly flat direction will happily take an enormous step along
//! it. Removing them from the parameter set is cleaner than trying to damp
//! them afterwards.

use std::time::Instant;

use anyhow::{bail, ensure, Result};
use ndarray::{Array2, Array4};

use super::generalised_fock::{orbital_gradient_reusing, OrbitalGradientInput};
use super::options::{CasscfOptions, CasscfTimings, CiBackend, OrbitalSolver};
use super::orbital_bfgs::DenseBfgs;
use super::orbital_diis::DiisRotation;
use super::orbital_lbfgs::LimitedMemoryBfgs;
use super::orbital_step::OrbitalStep;
use super::rdm::{reduced_density_matrices, ActiveSpaceRdms, WeightedState};
use super::result::CasscfResult;
use super::spin_blocks::{block_densities, solve_blocks_at_orbitals};
use super::transform::{solve_at_orbitals_with, ActiveSpaceAtOrbitals};
use crate::hamiltonian::hartree_fock::RhfResult;
use super::integral_source::CasscfIntegralSource;
use crate::molecule_integrals::PackedAoEri;
use crate::solver::orbital_rotation::matrix_exponential;
use crate::correlation::xtb_correlation_methods::casci::{CasciOptions, SolverMode};

/// Smallest curvature accepted when seeding the inverse Hessian.
///
/// The analytic diagonal can be small or negative for a near-degenerate pair,
/// and `1/d` would then be an enormous first step along a direction the model
/// does not describe.
const MINIMUM_CURVATURE: f64 = 0.1;

/// Builds the requested orbital solver.
fn orbital_solver(options: &CasscfOptions, dimension: usize) -> Box<dyn OrbitalStep> {
    match options.orbital_solver {
        OrbitalSolver::LimitedMemoryBfgs => {
            Box::new(LimitedMemoryBfgs::new(options.orbital_history))
        }
        OrbitalSolver::Bfgs => Box::new(DenseBfgs::new(dimension)),
        OrbitalSolver::Diis => Box::new(DiisRotation::new(dimension, options.orbital_history)),
        // Dispatched to `driver_trust_region` before this is reached.
        other => unreachable!("{other:?} is not a line-search solver"),
    }
}

/// Which orbital class an index belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OrbitalClass {
    Inactive,
    Active,
    Virtual,
}

fn classify(n_mo: usize, inactive: &[usize], active: &[usize]) -> Vec<OrbitalClass> {
    let mut classes = vec![OrbitalClass::Virtual; n_mo];
    for &i in inactive {
        classes[i] = OrbitalClass::Inactive;
    }
    for &u in active {
        classes[u] = OrbitalClass::Active;
    }
    classes
}

/// The rotation parameters that actually change the energy.
fn independent_rotations(classes: &[OrbitalClass]) -> Vec<(usize, usize)> {
    let n = classes.len();
    let mut pairs = Vec::new();
    for p in 0..n {
        for q in 0..p {
            if classes[p] != classes[q] {
                pairs.push((p, q));
            }
        }
    }
    pairs
}

/// Build the antisymmetric generator from packed parameters.
fn generator(pairs: &[(usize, usize)], values: &[f64], n_mo: usize) -> Array2<f64> {
    let mut kappa = Array2::<f64>::zeros((n_mo, n_mo));
    for (&(p, q), &value) in pairs.iter().zip(values) {
        kappa[(p, q)] = value;
        kappa[(q, p)] = -value;
    }
    kappa
}

/// Pick the CI solver mode the requested backend implies.
/// Adaptive CI tolerance: this fraction of the largest orbital gradient ...
pub(super) const ADAPTIVE_CI_FRACTION: f64 = 0.1;
/// ... but never looser than this Davidson residual.
pub(super) const ADAPTIVE_CI_LOOSEST: f64 = 1.0e-4;

pub(super) fn ci_options_for(options: &CasscfOptions) -> CasciOptions {
    let mut ci = options.ci.clone();
    ci.solver = match options.backend {
        CiBackend::Dense => SolverMode::Dense,
        CiBackend::Davidson | CiBackend::LowMemory => SolverMode::Davidson,
    };
    if ci.n_roots < options.state_weights.len() {
        ci.n_roots = options.state_weights.len();
    }
    ci
}

/// Densities and the averaged energy for the requested states.
pub(super) fn densities_for(
    solved: &ActiveSpaceAtOrbitals,
    options: &CasscfOptions,
) -> Result<(ActiveSpaceRdms, f64, Vec<f64>)> {
    if !options.spin_blocks.is_empty() {
        return block_densities(&solved.blocks, &options.spin_blocks, solved.active.len());
    }
    let weights = &options.state_weights;
    ensure!(
        solved.state_energies.len() >= weights.len(),
        "asked for {} weighted states but the CI solver returned {}",
        weights.len(),
        solved.state_energies.len()
    );
    let vectors: Vec<Vec<f64>> = (0..weights.len())
        .map(|root| solved.ci_vectors.column(root).to_vec())
        .collect();
    let states: Vec<WeightedState> = vectors
        .iter()
        .zip(weights)
        .map(|(ci_vector, &weight)| WeightedState {
            ci_vector,
            weight,
        })
        .collect();
    let rdms = reduced_density_matrices(&states, &solved.determinants, solved.active.len())?;
    let energies: Vec<f64> = solved
        .state_energies
        .iter()
        .take(weights.len())
        .copied()
        .collect();
    let averaged = energies
        .iter()
        .zip(weights)
        .map(|(energy, weight)| energy * weight)
        .sum();
    Ok((rdms, averaged, energies))
}

/// Transform and solve the CI at one set of orbitals, in whichever form the
/// options ask for: one spin block, or several ([`super::spin_blocks`]).
pub(super) fn solve_for(
    coefficients: &Array2<f64>,
    reference: &RhfResult,
    ao_eris: &dyn CasscfIntegralSource,
    options: &CasscfOptions,
    ci_options: &CasciOptions,
    previous: Option<&ActiveSpaceAtOrbitals>,
) -> Result<ActiveSpaceAtOrbitals> {
    let low_memory = options.backend == CiBackend::LowMemory;
    let previous = previous.filter(|_| options.ci_warm_start);
    if options.spin_blocks.is_empty() {
        let tracking = options.root_tracking && previous.is_some();
        let mut n_roots = options.state_weights.len().max(ci_options.n_roots);
        if let (true, Some(previous)) = (tracking, previous) {
            n_roots = (n_roots + super::root_tracking::EXTRA_ROOTS).min(ci_dimension(options, previous));
        }
        let mut solved = solve_at_orbitals_with(
            coefficients,
            &reference.core_hamiltonian,
            reference.nuclear_repulsion_energy,
            ao_eris,
            &options.active_space,
            reference.occupied_orbitals,
            ci_options,
            options.max_memory_mb,
            n_roots,
            low_memory,
            options.spin_penalty,
            previous.map(|p| &p.ci_vectors),
            options.fused_integrals,
            options.ci_method(),
        )?;
        if let (true, Some(previous)) = (tracking, previous) {
            let order = super::root_tracking::follow(
                &previous.ci_vectors,
                &solved.ci_vectors,
                options.state_weights.len(),
            );
            super::root_tracking::reorder(&mut solved, &order);
        }
        Ok(solved)
    } else {
        solve_blocks_at_orbitals(
            coefficients,
            &reference.core_hamiltonian,
            reference.nuclear_repulsion_energy,
            ao_eris,
            &options.active_space,
            reference.occupied_orbitals,
            ci_options,
            options.max_memory_mb,
            low_memory,
            &options.spin_blocks,
            options.spin_penalty.map(|p| p.shift),
            previous.map(|p| p.blocks.as_slice()),
            options.fused_integrals,
            options.ci_method(),
        )
    }
}

/// Roots the single-block CI can return: determinants of the sector, or its
/// CSFs of the requested spin.
fn ci_dimension(options: &CasscfOptions, previous: &ActiveSpaceAtOrbitals) -> usize {
    let Some(first) = previous.determinants.first() else { return 0 };
    if options.ci_basis == super::options::CiBasis::Determinants {
        return previous.determinants.len();
    }
    let (n_alpha, n_beta) = (first.alpha_count(), first.beta_count());
    let projection = 0.5 * (n_alpha as f64 - n_beta as f64);
    let spin = options.spin_penalty.and_then(|p| p.target_spin).unwrap_or(projection.abs());
    let twice_spin = (2.0 * spin).round() as usize;
    super::csf_basis::weyl_dimension(previous.active.len(), n_alpha + n_beta, twice_spin)
        .min(previous.determinants.len() as u128) as usize
}

/// The weights must sum to one, over the blocks when there are blocks.
pub(super) fn check_weights(options: &CasscfOptions) -> Result<()> {
    let weight_sum: f64 = if options.spin_blocks.is_empty() {
        options.state_weights.iter().sum()
    } else {
        options.spin_blocks.iter().flat_map(|b| b.weights.iter()).sum()
    };
    ensure!(
        (weight_sum - 1.0).abs() < 1.0e-10,
        "CASSCF state weights sum to {weight_sum}, not 1"
    );
    Ok(())
}

/// Run CASSCF from a converged RHF reference.
///
/// The optimisation, then (if asked) the stability check and restarts, then
/// (by default) canonical and natural orbitals -- each exactly once.
pub fn restricted_casscf(
    reference: &RhfResult,
    ao_eris: &dyn CasscfIntegralSource,
    options: &CasscfOptions,
) -> Result<CasscfResult> {
    // Each optimisation is followed by the final missed-root check
    // (`root_check`), also inside the stability restarts.
    let checked = |start: &RhfResult, inner: &CasscfOptions| {
        super::root_check::optimise_with_root_check(start, ao_eris, inner, |s, o| optimise(s, ao_eris, o))
    };
    let result = if options.stability != super::stability::StabilityAction::Off {
        super::stability::optimise_to_a_minimum(reference, ao_eris, options, checked)?
    } else {
        checked(reference, options)?
    };
    if options.canonicalise {
        super::canonicalise::canonicalise(reference, ao_eris, options, result)
    } else {
        Ok(result)
    }
}

/// The orbital optimisation alone, with whichever solver the options name.
pub(super) fn optimise(
    reference: &RhfResult,
    ao_eris: &dyn CasscfIntegralSource,
    options: &CasscfOptions,
) -> Result<CasscfResult> {
    if options.orbital_solver.owns_iterate() {
        return super::driver_trust_region::trust_region_casscf(reference, ao_eris, options);
    }
    ensure!(
        reference.converged,
        "CASSCF requires a converged RHF reference"
    );
    check_weights(options)?;

    let wall_start = Instant::now();
    let mut timings = CasscfTimings::default();
    let ci_options = ci_options_for(options);
    let mut orbitals = reference.molecular_orbitals.clone();
    let n_mo = orbitals.ncols();
    // The Davidson residual tolerance for the next CI solve; see
    // `CasscfOptions::adaptive_ci_tolerance`.
    let tightest = ci_options.davidson.tolerance;
    let ci_tolerance = std::cell::Cell::new(if options.adaptive_ci_tolerance { ADAPTIVE_CI_LOOSEST.max(tightest) } else { tightest });
    let adapt_ci_tolerance = |max_gradient: f64| {
        if options.adaptive_ci_tolerance {
            ci_tolerance.set((ADAPTIVE_CI_FRACTION * max_gradient).clamp(tightest, ADAPTIVE_CI_LOOSEST.max(tightest)));
        }
    };

    let evaluate = |coefficients: &Array2<f64>,
                    timings: &mut CasscfTimings,
                    previous: Option<&ActiveSpaceAtOrbitals>|
     -> Result<(ActiveSpaceAtOrbitals, ActiveSpaceRdms, f64, Vec<f64>)> {
        // Charged separately: rebuilding the active-space integrals and
        // diagonalising them are different costs with different cures, and
        // billing both to `ci_seconds` hid which one to work on.
        let mut ci_now = ci_options.clone();
        ci_now.davidson.tolerance = ci_tolerance.get();
        let solved = solve_for(coefficients, reference, ao_eris, options, &ci_now, previous)?;
        timings.transformation_seconds += solved.transformation_seconds;
        timings.ci_seconds += solved.ci_seconds;
        timings.energy_evaluations += 1;
        let density_start = Instant::now();
        let (rdms, energy, state_energies) = densities_for(&solved, options)?;
        timings.density_seconds += density_start.elapsed().as_secs_f64();
        Ok((solved, rdms, energy, state_energies))
    };

    let (mut solved, mut rdms, mut energy, mut state_energies) =
        evaluate(&orbitals, &mut timings, None)?;
    let classes = classify(n_mo, &solved.inactive, &solved.active);
    ensure!(
        options.frozen_core <= solved.inactive.len(),
        "cannot freeze {} orbitals: only {} are inactive",
        options.frozen_core,
        solved.inactive.len()
    );
    // Frozen core: the lowest inactive orbitals take part in no rotation.
    let frozen = &solved.inactive[..options.frozen_core];
    let mut pairs = independent_rotations(&classes);
    pairs.retain(|(p, q)| !frozen.contains(p) && !frozen.contains(q));
    ensure!(
        !pairs.is_empty(),
        "no orbital rotations change the energy for this active space"
    );

    // The orbital solver is a strategy, not a fixed algorithm: what differs
    // between them is only how a gradient becomes a direction, and the right
    // one depends on how large the rotation space is. Propenal has 180
    // independent rotations in STO-3G and 1188 in cc-pVDZ, and the dense and
    // limited-memory updates change places between those two.
    let dimension = pairs.len();
    let mut solver = orbital_solver(options, dimension);

    if options.verbosity > 0 {
        println!();
        println!("CASSCF");
        println!(
            "  active space: {} orbitals, {} inactive, {} rotation parameters",
            solved.active.len(),
            solved.inactive.len(),
            pairs.len()
        );
        println!(
            "  CI backend: {:?}, orbital solver: {}, {} state(s)",
            options.backend,
            solver.name(),
            options.state_weights.len()
        );
        println!();
        println!(
            "  cycle            energy            dE       max|g|   \
step   back  capped"
        );
    }

    let mut gradient_vector = vec![0.0; dimension];
    let mut converged = false;
    let mut iterations = 0;
    let mut max_gradient = f64::INFINITY;

    // The gradient is carried between cycles rather than recomputed.
    //
    // BFGS needs the gradient at the point it just stepped to, in order to
    // form `y = g_new - g_old`; the next cycle needs the gradient at the point
    // it starts from, to test convergence and build its direction. Those are
    // the same orbitals and the same density matrices, so evaluating both is
    // evaluating one quantity twice. It was not a small waste: the gradient is
    // the dominant cost of a macro-iteration, so removing the duplicate halves
    // the calculation without changing a single number.
    let mut analytic = {
        let gradient_start = Instant::now();
        let value = orbital_gradient_reusing(
            &OrbitalGradientInput {
                molecular_orbitals: &orbitals,
                core_hamiltonian: &reference.core_hamiltonian,
                ao_eris,
                inactive: &solved.inactive,
                active: &solved.active,
            },
            solved.integrals.as_ref(),
            &rdms.one_particle,
            &rdms.two_particle,
        )?;
        timings.gradient_seconds += gradient_start.elapsed().as_secs_f64();
        value
    };

    for cycle in 1..=options.max_iterations {
        iterations = cycle;
        for (index, &(p, q)) in pairs.iter().enumerate() {
            gradient_vector[index] = analytic.gradient[(p, q)];
        }
        max_gradient = gradient_vector
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        adapt_ci_tolerance(max_gradient);

        if options.verbosity > 0 && cycle == 1 {
            println!(
                "  {:5}  {:18.10}  {:>11}  {:.3e}",
                0, energy, "-", max_gradient
            );
        }
        if max_gradient < options.gradient_threshold {
            converged = true;
            break;
        }

        // The curvature handed to the solver is the analytic orbital-Hessian
        // diagonal at the *current* orbitals, floored to stay positive. It is
        // rebuilt every cycle because it is free -- the gradient already
        // computes every term -- and because a stale one is precisely what made
        // the dense update struggle in a large rotation space.
        let curvature: Vec<f64> = pairs
            .iter()
            .map(|&(p, q)| analytic.hessian_diagonal[(p, q)].max(MINIMUM_CURVATURE))
            .collect();
        let mut direction = solver.direction(&gradient_vector, &curvature);

        // Fall back to steepest descent if the model has stopped being a
        // descent direction at all.
        let slope: f64 = direction
            .iter()
            .zip(&gradient_vector)
            .map(|(step, value)| step * value)
            .sum();
        if !(slope < 0.0) {
            for (target, value) in direction.iter_mut().zip(&gradient_vector) {
                *target = -value;
            }
        }
        let largest = direction
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        // `max_rotation` is a trust radius on the accepted step, not a throttle
        // on the search: the expansion below may lengthen the step up to it,
        // but never past it.
        let trust_scale = if largest > 0.0 {
            options.max_rotation / largest
        } else {
            1.0
        };
        let mut scale = trust_scale.min(1.0);

        // Backtracking until the energy falls, then doubling while it keeps
        // falling.
        //
        // Halving alone cannot recover a step that is too *short*, and a
        // diagonal-preconditioned direction is routinely too short for the
        // nearly flat rotations. pCCD hit the same thing and documents it: a
        // search that only ever halves converges linearly at a rate set by the
        // preconditioner. Each extra trial is a CI solve, which at cc-pVDZ is
        // 4 ms against 79 ms for a gradient, so buying fewer macro-iterations
        // with more line-search evaluations is strongly favourable.
        let capped = largest > options.max_rotation;
        let mut backtracks = 0usize;
        let mut accepted = None;
        let mut step = vec![0.0; dimension];
        for _ in 0..12 {
            for (index, value) in direction.iter().enumerate() {
                step[index] = scale * value;
            }
            let transform_start = Instant::now();
            let kappa = generator(&pairs, &step, n_mo);
            let trial_orbitals = orbitals.dot(&matrix_exponential(&kappa));
            timings.transformation_seconds += transform_start.elapsed().as_secs_f64();
            match evaluate(&trial_orbitals, &mut timings, Some(&solved)) {
                Ok((trial_solved, trial_rdms, trial_energy, trial_states))
                    if trial_energy <= energy =>
                {
                    accepted = Some((
                        trial_orbitals,
                        trial_solved,
                        trial_rdms,
                        trial_energy,
                        trial_states,
                        step.clone(),
                    ));
                    break;
                }
                _ => {
                    backtracks += 1;
                    scale *= 0.5;
                }
            }
        }
        // Expand while doubling keeps lowering the energy and the trust radius
        // still allows it.
        if let Some(best) = accepted.take() {
            let mut best = best;
            let mut best_scale = scale;
            for _ in 0..12 {
                let longer = best_scale * 2.0;
                if longer > trust_scale {
                    break;
                }
                for (index, value) in direction.iter().enumerate() {
                    step[index] = longer * value;
                }
                let transform_start = Instant::now();
                let kappa = generator(&pairs, &step, n_mo);
                let trial_orbitals = orbitals.dot(&matrix_exponential(&kappa));
                timings.transformation_seconds += transform_start.elapsed().as_secs_f64();
                match evaluate(&trial_orbitals, &mut timings, Some(&solved)) {
                    Ok((trial_solved, trial_rdms, trial_energy, trial_states))
                        if trial_energy < best.3 =>
                    {
                        best = (
                            trial_orbitals,
                            trial_solved,
                            trial_rdms,
                            trial_energy,
                            trial_states,
                            step.clone(),
                        );
                        best_scale = longer;
                    }
                    _ => break,
                }
            }
            accepted = Some(best);
        }

        let Some((new_orbitals, new_solved, new_rdms, new_energy, new_states, taken)) = accepted
        else {
            if options.verbosity > 0 {
                println!("  line search could not lower the energy; stopping");
            }
            break;
        };

        let change = new_energy - energy;
        // BFGS update from the gradient at the new point, which is also the
        // gradient the next cycle starts from.
        let next_analytic = {
            let gradient_start = Instant::now();
            let value = orbital_gradient_reusing(
                &OrbitalGradientInput {
                    molecular_orbitals: &new_orbitals,
                    core_hamiltonian: &reference.core_hamiltonian,
                    ao_eris,
                    inactive: &new_solved.inactive,
                    active: &new_solved.active,
                },
                new_solved.integrals.as_ref(),
                &new_rdms.one_particle,
                &new_rdms.two_particle,
            )?;
            timings.gradient_seconds += gradient_start.elapsed().as_secs_f64();
            value
        };
        let next_gradient: Vec<f64> = pairs
            .iter()
            .map(|&(p, q)| next_analytic.gradient[(p, q)])
            .collect();
        let difference: Vec<f64> = next_gradient
            .iter()
            .zip(&gradient_vector)
            .map(|(after, before)| after - before)
            .collect();
        solver.record(&taken, &difference);

        if options.verbosity > 0 {
            let step_norm = taken.iter().fold(0.0_f64, |worst, v| worst.max(v.abs()));
            println!(
                "  {:5}  {:18.10}  {:11.3e}  {:.3e}  {:.2e}  {:4}  {}",
                cycle,
                new_energy,
                change,
                next_gradient
                    .iter()
                    .fold(0.0_f64, |worst, v| worst.max(v.abs())),
                step_norm,
                backtracks,
                if capped { "yes" } else { "no" }
            );
        }
        orbitals = new_orbitals;
        solved = new_solved;
        rdms = new_rdms;
        energy = new_energy;
        state_energies = new_states;
        analytic = next_analytic;

        let next_max = next_gradient
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        if change.abs() < options.energy_threshold && next_max < options.gradient_threshold {
            // Report the gradient at the orbitals being returned, not the one
            // this cycle started from.
            max_gradient = next_max;
            converged = true;
            break;
        }
    }

    if options.verbosity > 0 {
        println!(
            "  {:5}  {:18.10}  {:>11}  {:.3e}   {}",
            iterations,
            energy,
            "final",
            max_gradient,
            if converged { "CONVERGED" } else { "NOT CONVERGED" }
        );
    }
    if !converged && iterations >= options.max_iterations {
        bail!("CASSCF did not converge in {} iterations", options.max_iterations);
    }

    timings.wall_seconds = wall_start.elapsed().as_secs_f64();
    Ok(CasscfResult {
        energy,
        state_spin_squared: solved.spin_squared.iter().take(state_energies.len()).copied().collect(),
        state_energies,
        molecular_orbitals: orbitals,
        inactive_orbitals: solved.inactive.clone(),
        active_orbitals: solved.active.clone(),
        rdms,
        iterations,
        converged,
        max_gradient,
        timings,
        ci_vectors: solved.ci_vectors.clone(),
        determinants: solved.determinants.clone(),
        ci_blocks: solved.blocks.clone(),
        orbital_energies: Vec::new(),
        orbital_occupations: Vec::new(),
        stability: None,
    })
}

/// Unused import guard: `Array4` documents the density shape in the signatures
/// this module calls, and keeping the import makes that visible at a glance.
#[allow(dead_code)]
type DensityShape = Array4<f64>;
