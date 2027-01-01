//! The macro-iteration for orbital strategies that own their iterate.
//!
//! Same two-step structure as [`super::driver`] -- CI converged at every set
//! of orbitals, one gradient per accepted point -- with the line search
//! replaced by a trust region:
//!
//! ```text
//! 1. at the current orbitals: CI, densities, gradient, Hessian diagonal
//! 2. stop if max|g| and the last energy change are both below threshold
//! 3. the strategy proposes s, with model change  m(s) = g.s + s.Hs/2,
//!    using fixed-density Hessian products H x
//! 4. one transform + CI at C exp(s) gives the actual change dE
//! 5. rho = dE / m(s):  accept if the energy fell; grow the radius when
//!    rho > 0.75 and the step was on the boundary, shrink it when rho < 0.25;
//!    on rejection shrink and ask again at the same point
//! ```
//!
//! A step proposed under [`AcceptancePolicy::Unconditional`] skips 5.
//!
//! # Cost model
//!
//! A macro-iteration costs one CI solve per trial, one gradient, and the
//! strategy's Hessian products -- two gradients each for the central scheme,
//! one for the forward one. Rejections reuse the products already made.
//! Fewer macro-iterations is therefore not automatically less wall time; the
//! timings report the products separately so the trade is visible.

use std::time::Instant;

use anyhow::{bail, ensure, Result};
use ndarray::Array2;

use super::driver::{ci_options_for, densities_for, solve_for};
use super::generalised_fock::{orbital_gradient_reusing, OrbitalGradient, OrbitalGradientInput};
use super::options::{CasscfOptions, CasscfTimings, OrbitalSolver};
use super::orbital_augmented_hessian::AugmentedHessian;
use super::orbital_hessian_product::FixedDensityHessian;
use super::orbital_steihaug_cg::SteihaugCg;
use super::orbital_super_ci::SuperCi;
use super::orbital_super_ci_qn::SuperCiQuasiNewton;
use super::orbital_trust_newton::TrustRegionNewton;
use super::rdm::ActiveSpaceRdms;
use super::result::CasscfResult;
use super::rotation_space::{max_abs, norm, RotationSpace};
use super::second_order_step::{AcceptancePolicy, SecondOrderStep, StepContext, StepRequest};
use super::transform::ActiveSpaceAtOrbitals;
use crate::hamiltonian::hartree_fock::RhfResult;
use super::integral_source::CasscfIntegralSource;
use crate::molecule_integrals::PackedAoEri;
use crate::solver::orbital_rotation::matrix_exponential;

/// Rejections tolerated at one point before giving up.
const MAX_REJECTIONS: usize = 10;
/// Energy rises below this are numerical noise near convergence, not failure.
const ENERGY_NOISE: f64 = 1.0e-10;

fn strategy(options: &CasscfOptions, _dimension: usize) -> Result<Box<dyn SecondOrderStep>> {
    Ok(match options.orbital_solver {
        OrbitalSolver::TrustRegionNewton => Box::new(TrustRegionNewton::new()),
        OrbitalSolver::AugmentedHessian => Box::new(AugmentedHessian::new()),
        OrbitalSolver::SteihaugCg => Box::new(SteihaugCg::new()),
        OrbitalSolver::SuperCi => Box::new(SuperCi::new()),
        OrbitalSolver::SuperCiQuasiNewton => Box::new(SuperCiQuasiNewton::new()),
        other => bail!("{other:?} is a line-search solver, not a trust-region one"),
    })
}

/// Everything known at one accepted point.
struct Point {
    orbitals: Array2<f64>,
    solved: ActiveSpaceAtOrbitals,
    rdms: ActiveSpaceRdms,
    energy: f64,
    state_energies: Vec<f64>,
    analytic: OrbitalGradient,
}

/// Run CASSCF with a trust-region orbital strategy.
pub fn trust_region_casscf(
    reference: &RhfResult,
    ao_eris: &dyn CasscfIntegralSource,
    options: &CasscfOptions,
) -> Result<CasscfResult> {
    ensure!(reference.converged, "CASSCF requires a converged RHF reference");
    super::driver::check_weights(options)?;
    let wall_start = Instant::now();
    let mut timings = CasscfTimings::default();
    let ci_options = ci_options_for(options);
    // Davidson residual tolerance for the next CI solve, tied to the gradient
    // (`CasscfOptions::adaptive_ci_tolerance`).
    let tightest = ci_options.davidson.tolerance;
    let loosest = super::driver::ADAPTIVE_CI_LOOSEST.max(tightest);
    let ci_tolerance = std::cell::Cell::new(if options.adaptive_ci_tolerance { loosest } else { tightest });
    let adapt_ci_tolerance = |max_gradient: f64| {
        if options.adaptive_ci_tolerance {
            ci_tolerance.set((super::driver::ADAPTIVE_CI_FRACTION * max_gradient).clamp(tightest, loosest));
        }
    };

    let evaluate = |coefficients: &Array2<f64>, timings: &mut CasscfTimings, previous: Option<&ActiveSpaceAtOrbitals>| -> Result<(ActiveSpaceAtOrbitals, ActiveSpaceRdms, f64, Vec<f64>)> {
        let mut ci_now = ci_options.clone();
        ci_now.davidson.tolerance = ci_tolerance.get();
        let solved = solve_for(coefficients, reference, ao_eris, options, &ci_now, previous)?;
        timings.transformation_seconds += solved.transformation_seconds;
        timings.ci_seconds += solved.ci_seconds;
        timings.energy_evaluations += 1;
        let start = Instant::now();
        let (rdms, energy, states) = densities_for(&solved, options)?;
        timings.density_seconds += start.elapsed().as_secs_f64();
        Ok((solved, rdms, energy, states))
    };
    let gradient_at = |orbitals: &Array2<f64>, solved: &ActiveSpaceAtOrbitals, rdms: &ActiveSpaceRdms, timings: &mut CasscfTimings| -> Result<OrbitalGradient> {
        let start = Instant::now();
        let value = orbital_gradient_reusing(
            &OrbitalGradientInput {
                molecular_orbitals: orbitals,
                core_hamiltonian: &reference.core_hamiltonian,
                ao_eris,
                inactive: &solved.inactive,
                active: &solved.active,
            },
            solved.integrals.as_ref(),
            &rdms.one_particle,
            &rdms.two_particle,
        )?;
        timings.gradient_seconds += start.elapsed().as_secs_f64();
        Ok(value)
    };

    let orbitals = reference.molecular_orbitals.clone();
    let (solved, rdms, energy, state_energies) = evaluate(&orbitals, &mut timings, None)?;
    ensure!(
        options.frozen_core <= solved.inactive.len(),
        "cannot freeze {} orbitals: only {} are inactive",
        options.frozen_core,
        solved.inactive.len()
    );
    let space = RotationSpace::with_frozen(
        orbitals.ncols(),
        &solved.inactive[..options.frozen_core],
        &solved.inactive,
        &solved.active,
    );
    ensure!(space.dimension() > 0, "no orbital rotations change the energy for this active space");
    let analytic = gradient_at(&orbitals, &solved, &rdms, &mut timings)?;
    let mut point = Point { orbitals, solved, rdms, energy, state_energies, analytic };

    let mut solver = strategy(options, space.dimension())?;
    let mut radius = options.trust_radius;
    if options.verbosity > 0 {
        println!();
        println!("CASSCF (trust region)");
        println!(
            "  active space: {} orbitals, {} inactive, {} rotation parameters",
            point.solved.active.len(),
            point.solved.inactive.len(),
            space.dimension()
        );
        println!(
            "  CI backend: {:?}, orbital solver: {}, Hessian products: {:?}, {} state(s)",
            options.backend,
            solver.name(),
            options.hessian_product,
            options.state_weights.len()
        );
        println!();
        println!("  cycle            energy            dE       max|g|      |s|   radius      rho    Hx  rej");
    }

    let mut converged = false;
    let mut iterations = 0;
    let mut max_gradient;
    let mut last_change = f64::INFINITY;
    for cycle in 1..=options.max_iterations {
        iterations = cycle;
        let gradient = space.pack(&point.analytic.gradient);
        let diagonal = space.pack(&point.analytic.hessian_diagonal);
        let combined_fock = &point.analytic.inactive_fock + &point.analytic.active_fock;
        max_gradient = max_abs(&gradient);
        adapt_ci_tolerance(max_gradient);
        if options.verbosity > 0 && cycle == 1 {
            println!("  {:5}  {:18.10}  {:>11}  {:.3e}", 0, point.energy, "-", max_gradient);
        }
        let stationary = max_gradient < options.gradient_threshold;
        if stationary && (cycle == 1 || last_change.abs() < options.energy_threshold) {
            converged = true;
            iterations = cycle - 1;
            break;
        }

        let products_before = timings.hessian_products;
        let mut hessian_seconds = 0.0;
        let mut products = 0usize;
        let mut accepted = None;
        let mut rejections = 0usize;
        let mut last_rho = f64::NAN;
        {
            let product = FixedDensityHessian {
                space: &space,
                molecular_orbitals: &point.orbitals,
                core_hamiltonian: &reference.core_hamiltonian,
                ao_eris,
                inactive: &point.solved.inactive,
                active: &point.solved.active,
                rdms: &point.rdms,
                gradient: &point.analytic.gradient,
                scheme: options.hessian_product,
            };
            let point_ci = point.solved.ci_vectors.column(0).to_vec();
            let relaxed = if options.hessian_product == super::options::HessianProductScheme::Relaxed {
                super::relaxed_hessian_product::RelaxedHessian::new(
                    &space,
                    reference,
                    ao_eris,
                    options,
                    &point.orbitals,
                    &point.solved.inactive,
                    &point.solved.active,
                    &point_ci,
                    &point.solved.determinants,
                    &point.rdms,
                )?
            } else {
                None
            };
            let mut apply = |vector: &[f64]| -> Result<Vec<f64>> {
                let start = Instant::now();
                let value = match &relaxed {
                    Some(relaxed) => relaxed.apply(vector),
                    None => product.apply(vector),
                };
                hessian_seconds += start.elapsed().as_secs_f64();
                products += 1;
                value
            };
            while rejections <= MAX_REJECTIONS {
                let proposal = solver.propose(
                    &StepRequest {
                        gradient: &gradient,
                        diagonal: &diagonal,
                        radius,
                        context: StepContext {
                            space: &space,
                            inactive: &point.solved.inactive,
                            active: &point.solved.active,
                            combined_fock: &combined_fock,
                            rdms: &point.rdms,
                            energy: point.energy,
                        },
                    },
                    &mut apply,
                )?;
                let transform_start = Instant::now();
                let trial_orbitals = point
                    .orbitals
                    .dot(&matrix_exponential(&space.unpack(&proposal.step)));
                timings.transformation_seconds += transform_start.elapsed().as_secs_f64();
                let trial = evaluate(&trial_orbitals, &mut timings, Some(&point.solved))?;
                let actual = trial.2 - point.energy;
                let predicted = proposal.predicted(1.0);
                last_rho = actual / predicted;
                let take = match proposal.policy {
                    AcceptancePolicy::Unconditional => true,
                    AcceptancePolicy::TrustRegion => actual < ENERGY_NOISE.min(predicted.abs()) || actual <= 0.0,
                };
                if take {
                    if proposal.policy == AcceptancePolicy::TrustRegion {
                        if last_rho > 0.75 && proposal.on_boundary {
                            radius = (2.0 * radius).min(options.trust_radius_max);
                        } else if last_rho < 0.25 {
                            radius *= 0.5;
                        }
                    }
                    accepted = Some((trial_orbitals, trial, proposal.step));
                    break;
                }
                rejections += 1;
                radius *= 0.3;
            }
        }
        timings.hessian_seconds += hessian_seconds;
        timings.hessian_products += products;

        let Some((new_orbitals, (new_solved, new_rdms, new_energy, new_states), step)) = accepted else {
            bail!("CASSCF trust region: {MAX_REJECTIONS} rejections at cycle {cycle}, radius {radius:.2e}");
        };
        let new_analytic = gradient_at(&new_orbitals, &new_solved, &new_rdms, &mut timings)?;
        let new_gradient = space.pack(&new_analytic.gradient);
        let difference: Vec<f64> = new_gradient.iter().zip(&gradient).map(|(a, b)| a - b).collect();
        last_change = new_energy - point.energy;
        solver.record(&step, &difference);
        solver.outcome(last_change);
        solver.new_point();
        if options.verbosity > 0 {
            println!(
                "  {:5}  {:18.10}  {:11.3e}  {:.3e}  {:.2e}  {:.2e}  {:7.3}  {:4}  {:3}",
                cycle,
                new_energy,
                last_change,
                max_abs(&new_gradient),
                norm(&step),
                radius,
                last_rho,
                timings.hessian_products - products_before,
                rejections
            );
        }
        point = Point {
            orbitals: new_orbitals,
            solved: new_solved,
            rdms: new_rdms,
            energy: new_energy,
            state_energies: new_states,
            analytic: new_analytic,
        };
    }

    max_gradient = max_abs(&space.pack(&point.analytic.gradient));
    if !converged
        && max_gradient < options.gradient_threshold
        && last_change.abs() < options.energy_threshold
    {
        converged = true;
    }
    if options.verbosity > 0 {
        println!(
            "  {:5}  {:18.10}  {:>11}  {:.3e}   {}   ({} Hessian products, {} energy evaluations)",
            iterations,
            point.energy,
            "final",
            max_gradient,
            if converged { "CONVERGED" } else { "NOT CONVERGED" },
            timings.hessian_products,
            timings.energy_evaluations
        );
    }
    if !converged {
        bail!("CASSCF did not converge in {} iterations", options.max_iterations);
    }
    timings.wall_seconds = wall_start.elapsed().as_secs_f64();
    Ok(CasscfResult {
        energy: point.energy,
        state_spin_squared: point.solved.spin_squared.iter().take(point.state_energies.len()).copied().collect(),
        state_energies: point.state_energies,
        molecular_orbitals: point.orbitals,
        inactive_orbitals: point.solved.inactive.clone(),
        active_orbitals: point.solved.active.clone(),
        rdms: point.rdms,
        iterations,
        converged,
        max_gradient,
        timings,
        ci_vectors: point.solved.ci_vectors.clone(),
        determinants: point.solved.determinants.clone(),
        ci_blocks: point.solved.blocks.clone(),
        orbital_energies: Vec::new(),
        orbital_occupations: Vec::new(),
        stability: None,
    })
}
