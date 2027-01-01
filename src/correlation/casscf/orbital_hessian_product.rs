//! Orbital Hessian times a vector, with the CI densities held fixed.
//!
//! Every second-order orbital strategy -- the augmented Hessian, truncated
//! Newton-CG, super-CI with a quasi-Newton correction -- needs `H x` for a few
//! trial vectors per macro-iteration rather than `H` itself: the full matrix is
//! `n_rot^2` (1188^2 for propenal in cc-pVDZ) and every entry costs integrals.
//!
//! # What is differentiated
//!
//! The "uncoupled" orbital Hessian, the one PySCF's `gen_g_hop` returns as
//! `h_op` and that its two-step driver uses: the second derivative of
//! `E(C exp(kappa); gamma, Gamma)` with the density matrices frozen. The CI
//! response is left out. At the two-step solution that makes the model
//! slightly too stiff along directions that mix orbitals and CI, which costs a
//! little step length and never the direction of descent.
//!
//! # How
//!
//! The analytic gradient already takes the densities as arguments, so
//! `H x` is its directional derivative:
//!
//! ```text
//! (H x) = [ G(C e^{+h X}) - G(C e^{-h X}) ] / (2h)  -  (1/2) [G0, X]
//! ```
//!
//! with `X` the antisymmetric generator of `x` and `G` the *local* gradient
//! (the derivative for a rotation composed on the right of the current
//! orbitals). The commutator is not a finite-difference correction; it is
//! exact, and comes from the exponential parameterisation itself:
//! `e^{kappa + delta} = e^{kappa} e^{delta - [kappa, delta]/2 + ...}`, so the
//! derivative of the energy along `kappa` differs from the local gradient by
//! `-(1/2)<G, [kappa, delta]>`. It vanishes at a stationary point, which is why
//! codes that drop it still converge -- but away from one, dropping it leaves
//! a non-symmetric "Hessian", and an augmented-Hessian or CG solver built on a
//! symmetric model then misbehaves.
//!
//! A central difference costs two gradients, about what an analytic `h_op`
//! costs in AO-direct form (PySCF's needs `ppaa`/`papa`, which we do not keep).
//! The error is `O(h^2)`; `h` is chosen so the largest rotation in `h X` is
//! [`FINITE_DIFFERENCE_ROTATION`].

use anyhow::Result;
use ndarray::Array2;

use super::generalised_fock::{orbital_gradient, OrbitalGradientInput};
use super::options::HessianProductScheme;
use super::rdm::ActiveSpaceRdms;
use super::rotation_space::{max_abs, RotationSpace};
use super::integral_source::CasscfIntegralSource;
use crate::molecule_integrals::PackedAoEri;
use crate::solver::orbital_rotation::matrix_exponential;

/// Largest single rotation in a finite-difference displacement.
///
/// Truncation error scales as its square and roundoff as `eps_machine / h`
/// times the gradient's magnitude; 1e-4 puts both near 1e-8 relative.
pub const FINITE_DIFFERENCE_ROTATION: f64 = 1.0e-4;

/// Everything `H x` needs at one set of orbitals.
pub struct FixedDensityHessian<'a> {
    pub space: &'a RotationSpace,
    pub molecular_orbitals: &'a Array2<f64>,
    pub core_hamiltonian: &'a Array2<f64>,
    pub ao_eris: &'a dyn CasscfIntegralSource,
    pub inactive: &'a [usize],
    pub active: &'a [usize],
    pub rdms: &'a ActiveSpaceRdms,
    /// The full local gradient matrix at these orbitals.
    pub gradient: &'a Array2<f64>,
    pub scheme: HessianProductScheme,
}

impl FixedDensityHessian<'_> {
    fn local_gradient(&self, coefficients: &Array2<f64>) -> Result<Array2<f64>> {
        Ok(orbital_gradient(
            &OrbitalGradientInput {
                molecular_orbitals: coefficients,
                core_hamiltonian: self.core_hamiltonian,
                ao_eris: self.ao_eris,
                inactive: self.inactive,
                active: self.active,
            },
            &self.rdms.one_particle,
            &self.rdms.two_particle,
        )?
        .gradient)
    }

    /// `H x` in the packed parameters.
    pub fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let largest = max_abs(vector);
        if largest == 0.0 {
            return Ok(vec![0.0; vector.len()]);
        }
        let h = FINITE_DIFFERENCE_ROTATION / largest;
        let generator = self.space.unpack(vector);
        let plus = self
            .molecular_orbitals
            .dot(&matrix_exponential(&(&generator * h)));
        let difference = match self.scheme {
            HessianProductScheme::Central => {
                let minus = self
                    .molecular_orbitals
                    .dot(&matrix_exponential(&(&generator * -h)));
                (self.local_gradient(&plus)? - self.local_gradient(&minus)?) / (2.0 * h)
            }
            // `Relaxed` is served by the CI-relaxed product where it applies;
            // where it does not (several states), this forward product stands in.
            HessianProductScheme::Forward | HessianProductScheme::Relaxed => (self.local_gradient(&plus)? - self.gradient) / h,
        };
        // - (1/2) [G0, X]
        let commutator = self.gradient.dot(&generator) - generator.dot(self.gradient);
        let product = difference - commutator * 0.5;
        Ok(self.space.pack(&product))
    }
}
