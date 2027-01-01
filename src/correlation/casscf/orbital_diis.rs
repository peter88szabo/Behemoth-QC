//! DIIS extrapolation on the accumulated orbital rotation.
//!
//! The cheapest of the three and the one with the least machinery: take the
//! diagonal-preconditioned steepest-descent step, then extrapolate the
//! accumulated rotation against the gradient history with
//! [`crate::solver::diis`], the same component the SCF uses.
//!
//! # What it is good at, and what it is not
//!
//! DIIS assumes the error vector is approximately linear in the parameters near
//! the solution, which is true close to convergence and false far from it. It
//! is therefore strong in exactly the region where a first-order method is
//! weakest -- the long tail of small gradients -- and unreliable in the early
//! cycles, where the trust radius and the line search have to carry it.
//!
//! Unlike the quasi-Newton solvers it builds no model of the surface, so it
//! costs nothing per cycle beyond the extrapolation itself.
//!
//! # Status: experimental, does not converge
//!
//! On propenal/cc-pVDZ CAS(6,6) this runs out of macro-iterations where both
//! quasi-Newton solvers finish. Two causes were tested. The first was real and
//! is fixed below -- the pair pushed must be a parameter and the error *that
//! parameter produced*, and the first version paired the proposed rotation with
//! the gradient at the current one. It did not fix the convergence.
//!
//! What remains looks structural. DIIS is not a descent method: it raises the
//! energy on individual iterations, which is how extrapolation buys its speed.
//! The driver's line search accepts a step only when the energy falls and
//! otherwise substitutes steepest descent, so the extrapolated step is
//! repeatedly thrown away and what actually runs is preconditioned gradient
//! descent. Making this solver work means letting it own its iterate and skip
//! the line search -- a change to the driver's contract, affecting all three
//! solvers, which has not been made.

use crate::solver::diis::Diis;

use super::orbital_step::OrbitalStep;

/// Preconditioned steepest descent with DIIS extrapolation on `kappa`.
pub struct DiisRotation {
    diis: Diis,
    /// The rotation accumulated so far, which is what DIIS extrapolates.
    accumulated: Vec<f64>,
}

impl DiisRotation {
    pub fn new(dimension: usize, subspace: usize) -> Self {
        Self {
            diis: Diis::new(subspace.max(2)),
            accumulated: vec![0.0; dimension],
        }
    }
}

impl OrbitalStep for DiisRotation {
    fn direction(&mut self, gradient: &[f64], curvature: &[f64]) -> Vec<f64> {
        // The pair pushed must be a parameter and the error *that parameter
        // produced*. `accumulated` is the rotation the orbitals currently
        // carry and `gradient` is the gradient measured at those orbitals, so
        // they belong together. Pushing the proposed next rotation against the
        // current gradient instead pairs each error with a point that never
        // produced it; the extrapolation coefficients are then fitted to a
        // relationship that does not exist, and the optimisation does not
        // converge at all -- it ran out of macro-iterations on propenal in
        // cc-pVDZ while both quasi-Newton solvers finished.
        self.diis.push(self.accumulated.clone(), gradient.to_vec());

        // The preconditioned descent step, which is the whole direction until
        // there is a subspace worth extrapolating over.
        let descent: Vec<f64> = gradient
            .iter()
            .zip(curvature)
            .map(|(value, curve)| -value / curve)
            .collect();
        if self.diis.len() < 2 {
            return descent;
        }

        match self.diis.extrapolate() {
            // The extrapolated rotation is absolute, so reaching it from the
            // current orbitals costs the difference; the descent step is then
            // taken from there, exactly as an SCF DIIS builds the next Fock
            // matrix at the extrapolated density.
            Some(extrapolated) => extrapolated
                .iter()
                .zip(&self.accumulated)
                .zip(&descent)
                .map(|((target, current), step)| target - current + step)
                .collect(),
            None => descent,
        }
    }

    fn record(&mut self, step: &[f64], _gradient_change: &[f64]) {
        for (total, taken) in self.accumulated.iter_mut().zip(step) {
            *total += taken;
        }
    }

    fn name(&self) -> &'static str {
        "DIIS"
    }
}
