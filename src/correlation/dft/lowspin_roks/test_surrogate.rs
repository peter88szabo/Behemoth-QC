//! A closed-form surrogate ROKS functional for testing solvers.
//!
//! Every solver in this module needs to be tested against a functional whose
//! stationary points are known exactly and which costs nothing to evaluate --
//! no grid, no integrals, no SCF. This provides one, and it is shared by every
//! solver's test module so that "all solvers agree at a stationary point"
//! (validation item 4 of the implementation notes) is testable cheaply.
//!
//! # Why the surrogate must be a *consistent* functional
//!
//! It is not enough to invent shell operators and let the evaluator produce
//! some vector from them. SGM approximates `grad Delta = 2 H_L g` by central
//! differences of `g`, which is only valid when `g` really is the gradient of a
//! scalar `L` -- then the Jacobian `dg/dkappa` equals the symmetric Hessian
//! `H_L`. Feed it a `g` that is not any function's gradient and the Jacobian is
//! asymmetric, the Hessian-vector product is wrong, and the solver stalls for
//! reasons that have nothing to do with the solver.
//!
//! So this surrogate uses an energy that is exactly linear in the microstate
//! spin densities,
//!
//! ```text
//!   E_L = Tr[P_L^alpha h_alpha] + Tr[P_L^beta h_beta],
//! ```
//!
//! for fixed symmetric `h_alpha`, `h_beta`. Its generalized Fock matrices are
//! then the constants `F_L^alpha = h_alpha`, `F_L^beta = h_beta`, so the
//! evaluator's shell operators and orbital gradient are the genuine derivatives
//! of a genuine scalar function of the orbitals. That makes both the
//! finite-difference gradient check and the SGM Hessian-vector product
//! meaningful.

use anyhow::Result;
use ndarray::{Array2, Axis};

use super::evaluator::{assemble, microstate_densities, MicrostateBuild, RoksEvaluation};
use super::spec::RoksStateSpec;

/// A fixed-one-electron-operator surrogate for the ROKS energy.
pub(crate) struct SurrogateFunctional {
    pub(crate) spec: RoksStateSpec,
    pub(crate) h_alpha: Array2<f64>,
    pub(crate) h_beta: Array2<f64>,
}

/// Builds a symmetric, non-degenerate test operator with a reproducible
/// spectrum. `seed` distinguishes the alpha and beta operators.
pub(crate) fn test_operator(dimension: usize, seed: f64) -> Array2<f64> {
    let mut matrix = Array2::<f64>::zeros((dimension, dimension));
    for i in 0..dimension {
        for j in 0..=i {
            // A deterministic, spread-out set of values; the exact numbers do
            // not matter, only that the operator is symmetric and has no
            // accidental degeneracies that would make stationary points
            // ambiguous.
            let value = ((i * 7 + j * 3) as f64 * 0.137 + seed).sin()
                + if i == j {
                    2.0 + i as f64 * 0.5 + seed
                } else {
                    0.0
                };
            matrix[(i, j)] = value;
            matrix[(j, i)] = value;
        }
    }
    matrix
}

impl SurrogateFunctional {
    /// A generic surrogate with two unrelated symmetric operators.
    ///
    /// Good for checking that the gradient really is the derivative of the
    /// energy, but its stationary points are at unknown, generally large
    /// rotations, so it is a poor fixture for testing whether a solver
    /// *arrives* anywhere.
    pub(crate) fn new(spec: RoksStateSpec, dimension: usize) -> Self {
        Self {
            spec,
            h_alpha: test_operator(dimension, 0.0),
            h_beta: test_operator(dimension, 0.7),
        }
    }

    /// A surrogate whose stationary point is *exactly* the identity orbital
    /// matrix, by construction.
    ///
    /// Both operators are diagonal in the same basis with distinct spectra.
    /// Every shell operator is then a different linear combination of the two
    /// (the closed shell sees `h_alpha + h_beta`, each open orbital sees its
    /// own combination), but all of them remain diagonal in that basis -- so at
    /// `C = I` every MO-basis shell operator is diagonal, every off-diagonal
    /// element vanishes, and hence `g_pq = 0` for every nonredundant pair.
    ///
    /// This gives solver tests a known answer to converge *to*, rather than
    /// only a direction to descend in. The spectra are kept distinct so the
    /// open-open rotation stays genuinely nonredundant: with `h_alpha ==
    /// h_beta` the energy would collapse to a functional of the total density
    /// alone and that rotation would become redundant, which would hide bugs.
    pub(crate) fn diagonal(spec: RoksStateSpec, dimension: usize) -> Self {
        let mut h_alpha = Array2::<f64>::zeros((dimension, dimension));
        let mut h_beta = Array2::<f64>::zeros((dimension, dimension));
        for index in 0..dimension {
            h_alpha[(index, index)] = -1.0 + 0.8 * index as f64;
            h_beta[(index, index)] = -1.4 + 1.1 * index as f64;
        }
        Self {
            spec,
            h_alpha,
            h_beta,
        }
    }

    /// Evaluates the surrogate energy, shell operators, and orbital gradient.
    pub(crate) fn evaluate(&self, orbitals: &Array2<f64>) -> Result<RoksEvaluation> {
        let mut builds = Vec::with_capacity(self.spec.microstates.len());
        for (index, microstate) in self.spec.microstates.iter().enumerate() {
            let (alpha, beta) = microstate_densities(orbitals, &self.spec, index)?;
            // E_L = Tr[P^a h_a] + Tr[P^b h_b]; linear in the densities, so the
            // generalized Fock matrices are the constant operators themselves.
            let energy = (&alpha * &self.h_alpha).sum() + (&beta * &self.h_beta).sum();
            builds.push(MicrostateBuild {
                weight: microstate.weight,
                electronic_energy: energy,
                alpha_fock: self.h_alpha.clone(),
                beta_fock: self.h_beta.clone(),
            });
            let _ = index;
        }
        assemble(orbitals, &self.spec, builds, 0.0)
    }

    /// Energy only, for finite-difference checks.
    pub(crate) fn energy(&self, orbitals: &Array2<f64>) -> Result<f64> {
        Ok(self.evaluate(orbitals)?.energy)
    }
}

/// A Givens rotation in the `(p, q)` plane, for building test displacements.
pub(crate) fn givens(dimension: usize, p: usize, q: usize, angle: f64) -> Array2<f64> {
    let mut matrix = Array2::<f64>::eye(dimension);
    let (cos, sin) = (angle.cos(), angle.sin());
    matrix[(p, p)] = cos;
    matrix[(q, q)] = cos;
    matrix[(p, q)] = -sin;
    matrix[(q, p)] = sin;
    matrix
}

/// Orthonormality residual `max |C^T C - I|`, for asserting that a solver's
/// orbital updates stay orthogonal.
pub(crate) fn orthonormality_error(orbitals: &Array2<f64>) -> f64 {
    let dimension = orbitals.len_of(Axis(1));
    let product = orbitals.t().dot(orbitals);
    (&product - &Array2::<f64>::eye(dimension))
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::lowspin_roks::evaluator::{
        nonredundant_pairs, rotation_from_step,
    };

    #[test]
    fn the_surrogate_energy_is_invariant_to_closed_closed_rotations() {
        // A redundant rotation must not change the energy; this confirms the
        // surrogate really is a function of the densities only.
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::new(spec, dimension);
        let base = Array2::<f64>::eye(dimension);
        let rotated = base.dot(&givens(dimension, 0, 1, 0.3));
        let e0 = surrogate.energy(&base).unwrap();
        let e1 = surrogate.energy(&rotated).unwrap();
        assert!(
            (e0 - e1).abs() < 1.0e-12,
            "closed-closed rotation changed the energy by {}",
            (e0 - e1).abs()
        );
    }

    #[test]
    fn the_surrogate_energy_changes_under_an_open_open_rotation() {
        // The two open orbitals sit in different spin channels of the mixed
        // determinant, so rotating them is nonredundant even though the total
        // density is preserved. This is the rotation class that can produce an
        // artificial state, so it must be live.
        let dimension = 6;
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let surrogate = SurrogateFunctional::new(spec, dimension);
        let base = Array2::<f64>::eye(dimension);
        let rotated = base.dot(&givens(dimension, 2, 3, 0.3));
        let e0 = surrogate.energy(&base).unwrap();
        let e1 = surrogate.energy(&rotated).unwrap();
        assert!(
            (e0 - e1).abs() > 1.0e-6,
            "open-open rotation left the energy unchanged"
        );
    }

    #[test]
    fn analytic_orbital_gradient_matches_central_finite_differences() {
        // Validation item 3 of the implementation notes, run on the surrogate
        // so it needs no integrals: for every nonredundant shell pair, compare
        // the analytic g_pq against a central difference of E_S along that
        // single rotation.
        let dimension = 6;
        for (closed, open, twice_spin) in [(2usize, 2usize, 0usize), (1, 3, 1), (1, 2, 2)] {
            let spec = RoksStateSpec::new(closed, open, twice_spin, true).unwrap();
            let surrogate = SurrogateFunctional::new(spec.clone(), dimension);
            // Start from a generic, rotated point so no gradient component is
            // zero by symmetry.
            let base = Array2::<f64>::eye(dimension)
                .dot(&givens(dimension, 0, 3, 0.21))
                .dot(&givens(dimension, 1, 4, -0.17))
                .dot(&givens(dimension, 2, 5, 0.13));
            let evaluation = surrogate.evaluate(&base).unwrap();
            let pairs = nonredundant_pairs(&spec, dimension);
            assert_eq!(evaluation.orbital_gradient.len(), pairs.len());

            let h = 1.0e-5;
            for (index, entry) in evaluation.orbital_gradient.iter().enumerate() {
                let mut plus = vec![0.0; pairs.len()];
                let mut minus = vec![0.0; pairs.len()];
                plus[index] = h;
                minus[index] = -h;
                let forward = surrogate
                    .energy(&base.dot(&rotation_from_step(&plus, &pairs, dimension).unwrap()))
                    .unwrap();
                let backward = surrogate
                    .energy(&base.dot(&rotation_from_step(&minus, &pairs, dimension).unwrap()))
                    .unwrap();
                let numeric = (forward - backward) / (2.0 * h);
                assert!(
                    (entry.value - numeric).abs() < 1.0e-6,
                    "N={open} 2S={twice_spin} pair ({},{}) analytic={:.10} numeric={:.10}",
                    entry.p,
                    entry.q,
                    entry.value,
                    numeric
                );
            }
        }
    }

    #[test]
    fn test_operators_are_symmetric() {
        for seed in [0.0, 0.7, 1.3] {
            let operator = test_operator(5, seed);
            let deviation = (&operator - &operator.t())
                .iter()
                .map(|value| value.abs())
                .fold(0.0, f64::max);
            assert!(deviation < 1.0e-15);
        }
    }
}
