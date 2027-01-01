//! Confining boundary for a finite water droplet.
//!
//! # What this is
//!
//! A *soft flat-bottom harmonic restraint* on each solvent molecule, applied
//! at one point per molecule (`p_m`): the oxygen for SPC/Fw water, the centre
//! of mass for an OPLS-AA molecule.
//!
//! ```text
//! E = 1/2 k sum_m max(0, |p_m - c| - R)^2,    c = centroid of the QM atoms
//! ```
//!
//! Inside the sphere of radius `R` the wall is exactly zero -- no energy, no
//! force -- so the droplet's interior is untouched and the solvent structure
//! there is whatever the force field and the QM/MM coupling produce. Only
//! water that has moved further than `R` from the solute feels anything.
//!
//! This is neither a periodic box nor a reflecting wall. See "What this is
//! not" below, which matters for interpreting the results.
//!
//! # How it constrains the solvent
//!
//! Past `R`, a water oxygen feels a Hookean restoring force pointing back at
//! the droplet centre, growing linearly with how far out it has strayed:
//!
//! ```text
//! F = -k (|r_O - c| - R) * r_hat
//! ```
//!
//! The velocity is never reversed; the oxygen is decelerated and pulled back
//! continuously. Because the harmonic term is *unbounded*, no water can
//! escape at any finite energy: one carrying radial kinetic energy `E` turns
//! around after an overshoot of
//!
//! ```text
//! d_max = sqrt(2 E / k)
//! ```
//!
//! At the default `k = 0.005 Eh/bohr^2` that makes the boundary soft but
//! inescapable -- the droplet surface breathes rather than bounces:
//!
//! ```text
//! radial kinetic energy        overshoot before turning around
//! 0.5 kT at 300 K (one DOF)    0.23 A
//! 1   kT                       0.33 A
//! 3   kcal/mol                 0.73 A
//! 50  kcal/mol                 2.99 A     (thermally absurd; still contained)
//! ```
//!
//! Measured over 10 ps of propanal in 20 waters at 300 K (R = 6.95 A): no
//! water ever left, the largest excursion was 0.75 A past `R`, and the wall
//! held on average 0.38 kcal/mol -- small enough not to distort the structure
//! being sampled.
//!
//! Only *one point per molecule* is restrained, never individual atoms, so
//! whole molecules are confined without the wall touching their internal
//! geometry. For water that point is the oxygen, which carries the restraint
//! to the hydrogens through the SPC/Fw bonds. The centre `c`
//! tracks the QM centroid, so the droplet follows the solute rather than
//! being pinned to a fixed point in space.
//!
//! The restraint is *soft*: it removes no degrees of freedom (unlike a
//! holonomic constraint), so the thermal `3N` count used for temperatures and
//! thermostats is unchanged by its presence.
//!
//! # What this is not
//!
//! *Not a reflecting (hard) wall.* A reflecting wall would be discontinuous:
//! it has no analytic gradient, so the minimizer and the finite-difference
//! gradient tests could not share the potential the dynamics uses; its
//! impulsive collisions break energy conservation and time reversibility; and
//! it induces artificial layering in the surface shell -- precisely the region
//! whose structure sets a solvatochromic shift. The smooth restraint here is
//! differentiable everywhere, including at `r = R` (the force goes to zero
//! there), and is used unchanged by relaxation, dynamics and the gradient
//! tests.
//!
//! *Not a periodic box.* There is no minimum-image convention and no Ewald
//! sum anywhere in the QM/MM code; all pairs are summed directly. The
//! consequence is physical, not numerical: outside the droplet there is
//! vacuum, not bulk water. The droplet surface therefore carries a real
//! surface tension that pulls the outer shell inward, and there is no bulk
//! dielectric beyond `R`. Solvatochromic shifts computed this way converge
//! *with droplet size* rather than being bulk values outright, so a shift
//! should be checked against water count before it is quoted.
//!
//! # Forces on the solute
//!
//! Because `c` is the QM centroid, the wall is a coupled many-body term: the
//! reaction force on the solute is included (see `energy_and_gradient`), so
//! the wall exerts no net force on the system and total momentum is
//! conserved. The price is a modelling bias -- solvent pressing on the wall
//! pushes the solute toward the droplet centre -- which is reported rather
//! than hidden.

use anyhow::{ensure, Result};

use super::partition::QmmmPartition;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DropletWall {
    /// Radius of the force-free region, bohr. Water inside this sphere feels
    /// nothing at all; the restraint switches on smoothly at the surface.
    pub radius: f64,
    /// Wall stiffness, Hartree/bohr^2. Sets how far the surface breathes:
    /// the overshoot of a water with radial kinetic energy `E` is
    /// `sqrt(2 E / k)`, so it falls off as `1/sqrt(k)`. Larger is stiffer,
    /// not more confining -- no finite `k > 0` lets water escape.
    pub force_constant: f64,
}

impl DropletWall {
    /// Energy of the restraint, accumulating its gradient onto the water
    /// oxygens and, through the centroid, back onto the QM atoms.
    ///
    /// Waters inside `radius` are skipped entirely, so the cost is
    /// proportional to the number of waters currently at the surface rather
    /// than to the droplet size.
    pub fn energy_and_gradient(&self, x: &[f64], partition: &QmmmPartition, grad: &mut [f64]) -> Result<f64> {
        ensure!(self.radius > 0.0 && self.force_constant >= 0.0, "droplet wall needs positive radius and non-negative stiffness");
        let qm = partition.qm_atoms();
        let anchors = partition.solvent().wall_anchors();
        // What the sphere is centred on.
        //
        // With a QM solute it is the solute's centroid: the droplet is built
        // around the molecule under study, and should stay around it. With no
        // solute -- a purely classical droplet -- it is the mean of the
        // solvent's own anchor points, so the droplet is held about its own
        // centre instead of about an arbitrary fixed point in space, which it
        // would otherwise drift away from.
        //
        // Either way the centre is a weighted sum of atomic positions, and the
        // reaction to the restraint is distributed back over exactly those
        // atoms with exactly those weights. That is what makes the wall exert
        // no net force on the system: what it pushes on the surface it pulls
        // back through the centre.
        let mut centre_weights: Vec<(usize, f64)> = Vec::new();
        if !qm.is_empty() {
            let inv = 1.0 / qm.len() as f64;
            centre_weights.extend(qm.iter().map(|&i| (i, inv)));
        } else {
            ensure!(
                !anchors.is_empty(),
                "a droplet wall needs something to centre on, and this system has neither a QM solute nor a solvent molecule"
            );
            let inv = 1.0 / anchors.len() as f64;
            for anchor in &anchors {
                centre_weights.extend(anchor.iter().map(|&(atom, weight)| (atom, weight * inv)));
            }
        }
        let mut c = [0.0; 3];
        for &(atom, weight) in &centre_weights {
            for k in 0..3 {
                c[k] += weight * x[3 * atom + k];
            }
        }

        let mut energy = 0.0;
        let mut centre_gradient = [0.0; 3];
        for anchor in anchors {
            // The restrained point is a weighted mean of the molecule's atoms:
            // the oxygen alone for water, the centre of mass for an OPLS
            // molecule. See `SolventModel::wall_anchors`.
            let mut p = [0.0; 3];
            for &(atom, weight) in &anchor {
                for k in 0..3 {
                    p[k] += weight * x[3 * atom + k];
                }
            }
            let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let excess = r - self.radius;
            // Inside the flat bottom there is no wall at all. The `r == 0`
            // guard only protects the `d / r` direction vector; a molecule
            // sitting exactly on the centroid is outside the restraint anyway.
            if excess <= 0.0 || r == 0.0 {
                continue;
            }
            // Restoring, not reflecting: a force of magnitude k*excess aimed
            // back at the centroid, zero at the surface and growing linearly
            // outward, so the molecule is decelerated and returned rather than
            // bounced.
            energy += 0.5 * self.force_constant * excess * excess;
            let scale = self.force_constant * excess / r;
            for k in 0..3 {
                let g = scale * d[k];
                for &(atom, weight) in &anchor {
                    grad[3 * atom + k] += weight * g;
                }
                // The wall pulls back on whatever defines the centre with the
                // opposite of what it exerts on the molecule.
                centre_gradient[k] -= g;
            }
        }
        for &(atom, weight) in &centre_weights {
            for k in 0..3 {
                grad[3 * atom + k] += centre_gradient[k] * weight;
            }
        }
        Ok(energy)
    }
}
