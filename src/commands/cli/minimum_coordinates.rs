//! Minimum searches on a validated AO energy and gradient surface.
//!
//! The geometry engines use different result types. Keep their algorithms
//! and histories intact and present the same Cartesian output to the CLI.

use anyhow::Result;
use behemoth::optimizer::{
    geom_opt_internal_bfgs, minimize_cartesian, minimize_internal, CartesianMinimumOptions,
    GeomOptOptions, GeomOptResult, InternalCoordinateMode, InternalMinimumOptions,
};

use super::{AoOptimizerObjective, OptimizationCoordinateChoice};

/// Minimize using one matched objective for every energy and force.
/// The ordinary internal search retains its BFGS defaults. Cartesian
/// and Pulay optimizers inherit the same energy (Eh), Cartesian step
/// (bohr) and Cartesian gradient (Eh/bohr) convergence thresholds. The
/// internal step limit in bohr/radians is separate from step convergence.
/// Return the raw Cartesian gradient, including any residual grid torque,
/// for reporting and external programs, even when the optimizer used
/// projected forces to decide convergence.
pub(crate) fn minimize(
    objective: &mut AoOptimizerObjective,
    coordinates: OptimizationCoordinateChoice,
    opts: GeomOptOptions,
) -> Result<GeomOptResult> {
    let x0 = objective.x0();
    let (x, energy, gradient, converged, cycles, trajectory, trajectory_energies) =
        match coordinates {
            OptimizationCoordinateChoice::Internal => {
                return geom_opt_internal_bfgs(x0, objective.connectivity_model(), objective, opts);
            }
            OptimizationCoordinateChoice::Cartesian => {
                let r = minimize_cartesian(
                    x0,
                    objective,
                    CartesianMinimumOptions {
                        max_cycles: opts.max_cycles,
                        energy_tol: opts.energy_tol,
                        max_step: opts.max_step,
                        rms_step: opts.rms_step,
                        max_gradient: opts.max_gradient,
                        rms_gradient: opts.g_rms_tol,
                        verbosity: opts.verbosity,
                        ..Default::default()
                    },
                )?;
                (
                    r.x,
                    r.energy,
                    r.gradient,
                    r.converged,
                    r.cycles,
                    r.trajectory,
                    r.trajectory_energies,
                )
            }
            OptimizationCoordinateChoice::PulayRedundantInternal => {
                let r = minimize_internal(
                    x0,
                    objective.connectivity_model(),
                    objective,
                    InternalMinimumOptions {
                        coordinate_mode: InternalCoordinateMode::PulayRedundant,
                        max_cycles: opts.max_cycles,
                        energy_tol: opts.energy_tol,
                        max_step: opts.max_step,
                        rms_step: opts.rms_step,
                        max_gradient: opts.max_gradient,
                        rms_gradient: opts.g_rms_tol,
                        max_step_internal: opts.max_step_internal,
                        best_fit_iters: opts.best_fit_iters,
                        verbosity: opts.verbosity,
                        ..Default::default()
                    },
                )?;
                (
                    r.x,
                    r.energy,
                    r.gradient,
                    r.converged,
                    r.cycles,
                    r.trajectory,
                    r.trajectory_energies,
                )
            }
        };
    let grad_rms = (gradient.iter().map(|g| g * g).sum::<f64>() / gradient.len() as f64).sqrt();
    Ok(GeomOptResult {
        x,
        energy,
        gradient,
        grad_rms,
        cycles,
        converged,
        trajectory,
        trajectory_energies,
    })
}
