//! Geometry operations reuse the same electronic driver at every point.
//! Coordinates in the optimizer are Cartesian bohr. Only accepted points are
//! recorded. Rejected line-search geometries must not appear in a trajectory.

use super::{
    geometry::set_coords, Calculation, CalculationResult, Geometry, OptimizationStep, Task,
};
use crate::molecule::Molecule;
use crate::optimizer::{
    follow_irc, geom_opt_internal_bfgs, minimize_cartesian, minimize_internal,
    optimize_transition_state, AnalyticGradientObjective, CartesianMinimumOptions, GeomOptOptions,
    InternalMinimumOptions, IrcOptions, TransitionStateOptions,
};
use anyhow::{ensure, Context, Result};

fn rms(g: &[f64]) -> f64 {
    (g.iter().map(|x| x * x).sum::<f64>() / g.len() as f64).sqrt()
}

impl Calculation {
    pub(super) fn optimize(&self, m: &mut Molecule) -> Result<CalculationResult> {
        self.optimize_with(m, |trial| self.single(trial, Task::Gradient))
    }

    /// Keep a state tracker alive across trial steps. As in the ordinary
    /// job, the callback returns energies in Eh and gradients in Eh/bohr.
    /// Rejected points must not change the fixed reference for the root.
    pub(super) fn optimize_with(
        &self,
        m: &mut Molecule,
        evaluate: impl Fn(&mut Molecule) -> Result<CalculationResult>,
    ) -> Result<CalculationResult> {
        let c = &self.control;
        // Hold the initial angular topology fixed across accepted steps and
        // line searches. An ensuing frequency calculation has its own grid.
        let _grid = crate::correlation::dft::TrajectoryGridFreeze::engage();
        let mut last = None;
        let mut objective = AnalyticGradientObjective::new(m.clone(), |trial| {
            let r = evaluate(trial)?;
            let g = r
                .gradient_hartree_per_bohr
                .clone()
                .context("missing objective gradient")?;
            let energy = r.energy_hartree;
            last = Some(r);
            Ok((energy, g))
        });
        let start = objective.x0();
        let model = objective.connectivity_model();
        if self.task == Task::Irc {
            // The path and the minimum search use the same coordinate
            // selection. Build connectivity from the actual TS geometry.
            use crate::optimizer::irc::IrcCoordinateMode;
            let options = IrcOptions {
                coordinate_mode: if !c.internal_coordinates {
                    IrcCoordinateMode::Cartesian
                } else if c.pulay_redundant {
                    IrcCoordinateMode::PulayRedundant
                } else {
                    IrcCoordinateMode::Internal
                },
                connectivity_model: Some(model),
                masses_amu: Some(objective.masses_amu()),
                verbosity: 0,
                trajectory_file: None,
                trajectory_prefix: None,
                profile_file: None,
                step_forward: c.irc_steps,
                step_backward: c.irc_steps,
                ..Default::default()
            };
            let labels = objective.element_labels();
            let path = follow_irc(&mut objective, labels, start, options)?;
            let mut r = self.single(m, Task::Gradient)?;
            if !path.forward.converged || !path.backward.converged {
                r.warnings.push(format!(
                    "Finite IRC path. Forward {}. Backward {}.",
                    path.forward.message, path.backward.message
                ));
            }
            for p in path.trajectory {
                set_coords(m, &p.q)?;
                r.trajectory.push(OptimizationStep {
                    geometry: Geometry::from_molecule(m),
                    energy_hartree: p.energy,
                    rms_gradient: Some(rms(&p.gradient)),
                });
            }
            return Ok(r);
        }
        // These algorithms share the convergence contract and the
        // sampled trajectory, but have different search directions.
        macro_rules! common {
            ($o:ident) => {{
                $o.max_cycles = c.optimization_steps;
                // Let interactive clients read accepted steps and convergence
                // thresholds from the native optimizer. File output stays
                // disabled at this layer. Only the CLI owns the XYZ files.
                $o.verbosity = c.verbosity;
                if let Some(tol) = c.gradient_tolerance {
                    $o.rms_gradient = tol;
                    $o.max_gradient = 3. * tol;
                }
            }};
        }
        macro_rules! accepted {
            ($opt:expr) => {{
                let r = $opt?;
                ensure!(
                    r.converged,
                    "geometry optimization did not converge after {} cycles ({})",
                    r.cycles,
                    r.message
                );
                (r.x, r.trajectory, r.trajectory_energies)
            }};
        }
        let (end, points, energies) = if self.task == Task::TransitionState {
            let mut o = TransitionStateOptions {
                masses_amu: Some(objective.masses_amu()),
                trajectory_file: None,
                ..Default::default()
            };
            common!(o);
            accepted!(optimize_transition_state(
                start,
                Some(model),
                &mut objective,
                o
            ))
        } else if c.internal_coordinates && !c.pulay_redundant {
            let mut o = GeomOptOptions {
                max_cycles: c.optimization_steps,
                verbosity: c.verbosity,
                ..Default::default()
            };
            if let Some(tol) = c.gradient_tolerance {
                o.g_rms_tol = tol;
                o.max_gradient = 3. * tol;
            }
            let r = geom_opt_internal_bfgs(start, model, &mut objective, o)?;
            ensure!(
                r.converged,
                "geometry optimization did not converge after {} cycles",
                r.cycles
            );
            (r.x, r.trajectory, r.trajectory_energies)
        } else if c.internal_coordinates {
            let mut o = InternalMinimumOptions::default();
            common!(o);
            accepted!(minimize_internal(start, model, &mut objective, o))
        } else {
            let mut o = CartesianMinimumOptions::default();
            common!(o);
            accepted!(minimize_cartesian(start, &mut objective, o))
        };
        drop(objective);
        set_coords(m, &end)?;
        let mut r = match last {
            Some(result) if result.geometry.coordinates_bohr.as_flattened() == end => result,
            _ => evaluate(m)?,
        };
        let norm = rms(&r.flat_gradient()?);
        ensure!(
            points.len() == energies.len(),
            "inconsistent geometry trajectory"
        );
        for (xyz, energy) in points.into_iter().zip(energies) {
            let mut geometry = r.geometry.clone();
            geometry.coordinates_bohr = xyz.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
            r.trajectory.push(OptimizationStep {
                geometry,
                energy_hartree: energy,
                rms_gradient: (xyz == end).then_some(norm),
            });
        }
        Ok(r)
    }
}
