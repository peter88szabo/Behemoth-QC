//! Rigid distance constraints: SHAKE for positions, RATTLE for velocities.
//!
//! Mirrored from the Python implementation in Smite
//! (`src/dynamics/constraints.py`), reduced to the pairwise-distance case,
//! which is what a force field with fixed bond lengths needs. Smite's
//! additional machinery for fully rigid multi-atom bodies -- the rigid-body
//! drift and the mass-metric momentum projection it uses when a group's
//! distance Jacobian is rank deficient, as for a linear or planar body -- is
//! deliberately not carried over: a bond network is not rank deficient, and
//! porting code that nothing here exercises would be untested weight.
//!
//! # Why a model needs this
//!
//! TraPPE-UA fixes every bond length rather than making it a stiff spring.
//! That is not a numerical convenience but part of the model: its parameters
//! were fitted with those bonds rigid, and letting them vibrate adds degrees
//! of freedom the parametrization never had. It also removes the fastest
//! motion in the system, so the timestep can be larger.
//!
//! # The algorithms
//!
//! SHAKE runs after the unconstrained position update. For each violated
//! constraint it applies an impulse along the *old* bond direction, which is
//! what makes the correction consistent with the constraint force being
//! parallel to the constraint gradient at the start of the step:
//!
//! ```text
//! g = -(|r_new|^2 - d^2) / (2 (1/m_i + 1/m_j) r_new . r_old)
//! q_i += g r_old / m_i,   q_j -= g r_old / m_j
//! ```
//!
//! The same impulse divided by the timestep corrects the velocities, so the
//! constraint force appears in them too rather than being silently dropped.
//!
//! RATTLE then removes any relative velocity along each bond, which is the
//! time derivative of the constraint:
//!
//! ```text
//! g = -(r . (v_i - v_j)) / ((1/m_i + 1/m_j) |r|^2)
//! v_i += g r / m_i,   v_j -= g r / m_j
//! ```
//!
//! Both iterate because the corrections couple: fixing one bond disturbs its
//! neighbours. Failing to converge is reported, never ignored.

use anyhow::{bail, ensure, Result};

/// One bond held at a fixed length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceConstraint {
    pub i: usize,
    pub j: usize,
    /// Bohr.
    pub distance: f64,
}

#[derive(Clone, Debug)]
pub struct ConstraintSolver {
    constraints: Vec<DistanceConstraint>,
    position_tolerance: f64,
    velocity_tolerance: f64,
    max_iterations: usize,
}

impl ConstraintSolver {
    pub fn new(constraints: Vec<DistanceConstraint>) -> Result<Self> {
        ensure!(!constraints.is_empty(), "a constraint solver needs at least one distance constraint");
        for c in &constraints {
            ensure!(c.i != c.j, "constraint {}-{} joins an atom to itself", c.i, c.j);
            ensure!(c.distance > 0.0, "constraint {}-{} has non-positive length {}", c.i, c.j, c.distance);
        }
        Ok(Self {
            constraints,
            // Relative to d^2, as Smite measures it.
            position_tolerance: 1.0e-10,
            velocity_tolerance: 1.0e-10,
            max_iterations: 500,
        })
    }

    /// The relative tolerance SHAKE converges its distances to, as a fraction
    /// of `d^2`. Tests compare against this rather than a tighter number of
    /// their own: asking for more than the solver promises tests nothing.
    pub fn position_tolerance(&self) -> f64 {
        self.position_tolerance
    }

    pub fn velocity_tolerance(&self) -> f64 {
        self.velocity_tolerance
    }

    pub fn len(&self) -> usize {
        self.constraints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.constraints.is_empty()
    }

    /// How many degrees of freedom the constraints remove. Each independent
    /// distance constraint removes one, and a bond network has no redundant
    /// ones, so this is simply their count. Temperatures and thermostats must
    /// use it or they will hold the system at the wrong temperature.
    pub fn degrees_of_freedom_removed(&self) -> usize {
        self.constraints.len()
    }

    /// Largest relative violation of any constrained distance.
    pub fn max_position_error(&self, q: &[f64]) -> f64 {
        self.constraints.iter().fold(0.0f64, |worst, c| {
            let d2 = self.squared_separation(q, c);
            worst.max((d2 - c.distance * c.distance).abs() / (c.distance * c.distance))
        })
    }

    /// Largest relative velocity along any constrained bond.
    pub fn max_velocity_error(&self, q: &[f64], v: &[f64]) -> f64 {
        self.constraints.iter().fold(0.0f64, |worst, c| {
            let r = separation(q, c.i, c.j);
            let dv = separation(v, c.i, c.j);
            worst.max((r[0] * dv[0] + r[1] * dv[1] + r[2] * dv[2]).abs() / (c.distance * c.distance))
        })
    }

    fn squared_separation(&self, q: &[f64], c: &DistanceConstraint) -> f64 {
        let d = separation(q, c.i, c.j);
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    }

    /// SHAKE: corrects `q` back onto the constraint surface after an
    /// unconstrained position update, and applies the matching impulse to `v`.
    /// `q_old` is the geometry the step started from.
    pub fn shake(&self, q_old: &[f64], q: &mut [f64], v: &mut [f64], masses: &[f64], dt: f64) -> Result<()> {
        ensure!(dt.is_finite() && dt != 0.0, "SHAKE needs a finite, non-zero timestep");
        for _ in 0..self.max_iterations {
            let mut worst = 0.0f64;
            for c in &self.constraints {
                let d2 = c.distance * c.distance;
                let r_new = separation(q, c.i, c.j);
                let residual = r_new[0] * r_new[0] + r_new[1] * r_new[1] + r_new[2] * r_new[2] - d2;
                let relative = residual.abs() / d2;
                worst = worst.max(relative);
                if relative <= self.position_tolerance {
                    continue;
                }
                let r_old = separation(q_old, c.i, c.j);
                let inverse_mass_sum = 1.0 / masses[c.i] + 1.0 / masses[c.j];
                let projection = r_new[0] * r_old[0] + r_new[1] * r_old[1] + r_new[2] * r_old[2];
                let denominator = 2.0 * inverse_mass_sum * projection;
                // The correction is singular when the bond has rotated by
                // ninety degrees within one step, which means the step is far
                // too long rather than that the geometry is unusual.
                if denominator.abs() <= f64::EPSILON * 2.0 * inverse_mass_sum * c.distance * norm(r_new).max(f64::MIN_POSITIVE) {
                    bail!(
                        "SHAKE: constraint {}-{} became singular; the bond turned too far in one step",
                        c.i, c.j
                    );
                }
                let multiplier = -residual / denominator;
                for k in 0..3 {
                    let impulse = multiplier * r_old[k];
                    q[3 * c.i + k] += impulse / masses[c.i];
                    q[3 * c.j + k] -= impulse / masses[c.j];
                    v[3 * c.i + k] += impulse / (masses[c.i] * dt);
                    v[3 * c.j + k] -= impulse / (masses[c.j] * dt);
                }
            }
            if worst <= self.position_tolerance && self.max_position_error(q) <= self.position_tolerance {
                return Ok(());
            }
        }
        bail!(
            "SHAKE did not converge in {} iterations; largest relative distance error {:.3e}",
            self.max_iterations,
            self.max_position_error(q)
        )
    }

    /// RATTLE: removes the relative velocity along every constrained bond.
    pub fn rattle(&self, q: &[f64], v: &mut [f64], masses: &[f64]) -> Result<()> {
        for _ in 0..self.max_iterations {
            let mut worst = 0.0f64;
            for c in &self.constraints {
                let r = separation(q, c.i, c.j);
                let dv = separation(v, c.i, c.j);
                let residual = r[0] * dv[0] + r[1] * dv[1] + r[2] * dv[2];
                let relative = residual.abs() / (c.distance * c.distance);
                worst = worst.max(relative);
                if relative <= self.velocity_tolerance {
                    continue;
                }
                let inverse_mass_sum = 1.0 / masses[c.i] + 1.0 / masses[c.j];
                let denominator = inverse_mass_sum * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                if denominator <= f64::MIN_POSITIVE {
                    bail!("RATTLE: constraint {}-{} has collapsed to zero length", c.i, c.j);
                }
                let multiplier = -residual / denominator;
                for k in 0..3 {
                    let impulse = multiplier * r[k];
                    v[3 * c.i + k] += impulse / masses[c.i];
                    v[3 * c.j + k] -= impulse / masses[c.j];
                }
            }
            if worst <= self.velocity_tolerance && self.max_velocity_error(q, v) <= self.velocity_tolerance {
                return Ok(());
            }
        }
        bail!(
            "RATTLE did not converge in {} iterations; largest velocity error {:.3e}",
            self.max_iterations,
            self.max_velocity_error(q, v)
        )
    }

    /// Projects a starting geometry onto the constraint surface, for a
    /// structure that is close but not exactly on it.
    pub fn project_positions(&self, q: &mut [f64], masses: &[f64]) -> Result<()> {
        let q_old = q.to_vec();
        let mut discarded = vec![0.0; q.len()];
        self.shake(&q_old, q, &mut discarded, masses, 1.0)
    }
}

fn separation(x: &[f64], i: usize, j: usize) -> [f64; 3] {
    [x[3 * i] - x[3 * j], x[3 * i + 1] - x[3 * j + 1], x[3 * i + 2] - x[3 * j + 2]]
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three sites in a row with two constrained bonds, masses chosen so no
    /// symmetry can hide a mass-weighting error.
    fn propane_like() -> (ConstraintSolver, Vec<f64>, Vec<f64>) {
        let solver = ConstraintSolver::new(vec![
            DistanceConstraint { i: 0, j: 1, distance: 2.9 },
            DistanceConstraint { i: 1, j: 2, distance: 2.9 },
        ])
        .unwrap();
        let q = vec![0.0, 0.0, 0.0, 2.9, 0.0, 0.0, 4.0, 2.68, 0.0];
        let masses = vec![15.035 * 1822.888, 14.027 * 1822.888, 15.035 * 1822.888];
        (solver, q, masses)
    }

    #[test]
    fn shake_restores_every_constrained_distance() {
        let (solver, q0, masses) = propane_like();
        let mut q = q0.clone();
        solver.project_positions(&mut q, &masses).unwrap();
        // Now push it well off the surface and bring it back.
        let before = q.clone();
        let mut trial = q.clone();
        for (k, t) in trial.iter_mut().enumerate() {
            *t += 0.08 * ((k % 4) as f64 - 1.5);
        }
        assert!(solver.max_position_error(&trial) > 1e-3, "the test must actually violate the constraints");
        let mut v = vec![0.0; 9];
        solver.shake(&before, &mut trial, &mut v, &masses, 0.5).unwrap();
        assert!(
            solver.max_position_error(&trial) <= solver.position_tolerance(),
            "after SHAKE the worst error is {:.3e}",
            solver.max_position_error(&trial)
        );
    }

    /// The correction is an internal impulse, so it must not move the centre
    /// of mass: that is the check that catches a wrong mass weighting.
    #[test]
    fn shake_conserves_the_centre_of_mass() {
        let (solver, q0, masses) = propane_like();
        let mut q = q0.clone();
        solver.project_positions(&mut q, &masses).unwrap();
        let com = |x: &[f64]| {
            let total: f64 = masses.iter().sum();
            (0..3)
                .map(|k| (0..3).map(|a| masses[a] * x[3 * a + k]).sum::<f64>() / total)
                .collect::<Vec<_>>()
        };
        let before_com = com(&q);
        let old = q.clone();
        let mut trial = q.clone();
        trial[0] += 0.05;
        trial[4] -= 0.07;
        trial[8] += 0.06;
        let trial_com = com(&trial);
        let mut v = vec![0.0; 9];
        solver.shake(&old, &mut trial, &mut v, &masses, 0.5).unwrap();
        let after_com = com(&trial);
        for k in 0..3 {
            assert!(
                (after_com[k] - trial_com[k]).abs() < 1e-12,
                "SHAKE moved the centre of mass along {k}: {} -> {}",
                trial_com[k], after_com[k]
            );
        }
        let _ = before_com;
    }

    #[test]
    fn rattle_removes_velocity_along_every_bond() {
        let (solver, q0, masses) = propane_like();
        let mut q = q0.clone();
        solver.project_positions(&mut q, &masses).unwrap();
        let mut v = vec![1.0e-3, -2.0e-3, 0.5e-3, -1.5e-3, 1.0e-3, 2.0e-3, 0.7e-3, 1.3e-3, -1.1e-3];
        assert!(solver.max_velocity_error(&q, &v) > 1e-6);
        // Total momentum must be untouched: RATTLE applies internal impulses.
        let momentum = |v: &[f64]| {
            (0..3)
                .map(|k| (0..3).map(|a| masses[a] * v[3 * a + k]).sum::<f64>())
                .collect::<Vec<_>>()
        };
        let before = momentum(&v);
        solver.rattle(&q, &mut v, &masses).unwrap();
        assert!(
            solver.max_velocity_error(&q, &v) <= solver.velocity_tolerance(),
            "after RATTLE the worst velocity error is {:.3e}",
            solver.max_velocity_error(&q, &v)
        );
        let after = momentum(&v);
        let scale = before.iter().fold(1.0f64, |m, p| m.max(p.abs()));
        for k in 0..3 {
            assert!(
                (after[k] - before[k]).abs() / scale < 1e-13,
                "RATTLE changed total momentum along {k}: {} -> {}",
                before[k], after[k]
            );
        }
    }

    #[test]
    fn a_rigid_rotation_is_already_satisfied() {
        // Rotating a satisfied geometry leaves it satisfied, so SHAKE must do
        // nothing and RATTLE must keep a pure rigid rotation's velocities.
        let (solver, q0, masses) = propane_like();
        let mut q = q0.clone();
        solver.project_positions(&mut q, &masses).unwrap();
        let (c, s) = (0.3_f64.cos(), 0.3_f64.sin());
        let rotated: Vec<f64> = (0..3)
            .flat_map(|a| {
                let (x, y, z) = (q[3 * a], q[3 * a + 1], q[3 * a + 2]);
                [c * x - s * y, s * x + c * y, z]
            })
            .collect();
        // A rotation is an isometry, so it must leave every constrained
        // distance exactly as SHAKE left it -- not merely within tolerance.
        assert!(
            (solver.max_position_error(&rotated) - solver.max_position_error(&q)).abs() < 1e-15,
            "rotating a satisfied geometry changed its constraint error"
        );
        assert!(solver.max_position_error(&rotated) <= solver.position_tolerance());
        // Velocities of a rigid rotation about z: v = omega x r.
        let omega = 1.0e-4;
        let mut v: Vec<f64> = (0..3)
            .flat_map(|a| [-omega * rotated[3 * a + 1], omega * rotated[3 * a], 0.0])
            .collect();
        let before = v.clone();
        solver.rattle(&rotated, &mut v, &masses).unwrap();
        for (a, b) in v.iter().zip(&before) {
            assert!((a - b).abs() < 1e-14, "RATTLE altered a rigid rotation");
        }
    }
}

/// Re-exported cell wrapping, so the integrator can keep molecules in the
/// primary cell without depending on the force-field module layout.
pub use crate::forcefield::periodic::PeriodicCell as PeriodicWrap;
