//! The exchange-correlation pieces an excited-state gradient needs, behind one
//! interface.
//!
//! Furche's equations touch the functional in four places, and only four:
//!
//! | piece | where it enters |
//! |---|---|
//! | the kernel | `(A+-B)`, so the response solve |
//! | `g^xc` | Eqs. (21) and (24), so the Lagrangian and `W` |
//! | `V_xc^(xi) P` | Eq. (25) |
//! | `f_xc^(xi) (X+Y)(X+Y)` | Eq. (25) |
//!
//! Everything else in the assembly -- the response solve, the Z vector, the
//! two-particle density, the derivative-integral contractions -- is identical
//! whatever the functional is. This trait is that boundary, so the driver is
//! written once and a new rung of the ladder is one implementation rather than
//! a second copy of the driver.
//!
//! Three implementations: the local LDA family, the semilocal GGA family
//! (which includes global hybrids, whose exact-exchange fraction is handled by
//! the two-electron term rather than here), and the tau-dependent meta-GGA
//! family. Adding a rung means one implementation of this trait, not a second
//! copy of the driver.

use anyhow::Result;
use ndarray::Array2;

use crate::correlation::dft::functionals::{
    GgaFunctional, GgaThirdDerivativeFunctional, LdaThirdDerivativeFunctional,
    MggaThirdDerivativeFunctional,
};
use crate::correlation::dft::PreparedUnrestrictedGgaKernelAction;
use crate::correlation::dft::{
    unrestricted_kernel_geometric_gradient, unrestricted_lda_kernel_geometric_gradient,
    unrestricted_lda_potential_geometric_gradient, unrestricted_mgga_kernel_geometric_gradient,
    unrestricted_mgga_potential_geometric_gradient, unrestricted_potential_geometric_gradient,
    BeckePartition, MolecularGrid, PreparedGgaXcIntegrator, PreparedMggaXcIntegrator,
    PreparedXcIntegrator,
};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

/// What the excited-state gradient needs from an exchange-correlation
/// functional.
///
/// The ground-state densities are held by the implementor, because every one
/// of these is evaluated at the same fixed reference density and passing it
/// four times would make it possible to pass four different ones.
///
/// `Send + Sync` because the response solver's third-derivative hook is shared
/// across Rayon workers; both implementations hold only shared references to
/// immutable data, so it costs nothing.
pub(crate) trait ExcitedStateXc: Send + Sync {
    /// The kernel applied to a spin-resolved AO density direction.
    fn apply_kernel(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)>;

    /// `g^xc` contracted twice with a spin-resolved transition density.
    fn apply_third_derivative(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)>;

    /// The full geometric derivative of `sum_s trace(P_s V_xc,s)`.
    fn potential_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        difference: [&Array2<f64>; 2],
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>>;

    /// The geometric derivative of the kernel contracted twice with the
    /// transition density.
    fn kernel_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        transition: [&Array2<f64>; 2],
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>>;

    /// True when the functional supplies the third derivatives at all.
    fn supports_third_derivatives(&self) -> bool;
}

/// The semilocal GGA family, global hybrids included.
pub(crate) struct GgaExcitedStateXc<'a, F: GgaThirdDerivativeFunctional + GgaFunctional> {
    pub integrator: &'a PreparedGgaXcIntegrator<F>,
    /// The alpha and beta densities, the functional and its second derivatives,
    /// evaluated once for the whole response solve and contracted in parallel
    /// across grid batches. Without it every operator application in the Casida
    /// solve and the Z-vector equation rebuilt all of that serially, which on
    /// an open-shell excited-state gradient was the dominant cost.
    pub prepared: PreparedUnrestrictedGgaKernelAction<'a, F>,
    pub functional: &'a F,
    pub alpha_density: &'a Array2<f64>,
    pub beta_density: &'a Array2<f64>,
}

impl<F: GgaThirdDerivativeFunctional + GgaFunctional> ExcitedStateXc for GgaExcitedStateXc<'_, F> {
    fn apply_kernel(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        self.prepared.apply(alpha, beta)
    }

    fn apply_third_derivative(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        self.integrator.apply_unrestricted_third_derivative(
            self.alpha_density,
            self.beta_density,
            alpha,
            beta,
        )
    }

    fn potential_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        difference: [&Array2<f64>; 2],
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        unrestricted_potential_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            [self.alpha_density, self.beta_density],
            difference,
            molecule.atom.len(),
            Some(partition),
        )
    }

    fn kernel_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        transition: [&Array2<f64>; 2],
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        unrestricted_kernel_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            [self.alpha_density, self.beta_density],
            transition,
            molecule.atom.len(),
            Some(partition),
        )
    }

    fn supports_third_derivatives(&self) -> bool {
        self.functional.supports_third_derivatives()
    }
}

/// The local LDA family.
pub(crate) struct LdaExcitedStateXc<'a, F: LdaThirdDerivativeFunctional> {
    pub integrator: &'a PreparedXcIntegrator<F>,
    pub functional: &'a F,
    pub alpha_density: &'a Array2<f64>,
    pub beta_density: &'a Array2<f64>,
}

impl<F: LdaThirdDerivativeFunctional> ExcitedStateXc for LdaExcitedStateXc<'_, F> {
    fn apply_kernel(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        self.integrator
            .apply_unrestricted_kernel(self.alpha_density, self.beta_density, alpha, beta)
    }

    fn apply_third_derivative(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        self.integrator.apply_unrestricted_third_derivative(
            self.alpha_density,
            self.beta_density,
            alpha,
            beta,
        )
    }

    fn potential_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        difference: [&Array2<f64>; 2],
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        unrestricted_lda_potential_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            [self.alpha_density, self.beta_density],
            difference,
            molecule.atom.len(),
            Some(partition),
        )
    }

    fn kernel_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        transition: [&Array2<f64>; 2],
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        unrestricted_lda_kernel_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            [self.alpha_density, self.beta_density],
            transition,
            molecule.atom.len(),
            Some(partition),
        )
    }

    fn supports_third_derivatives(&self) -> bool {
        self.functional.supports_third_derivatives()
    }
}

/// The tau-dependent meta-GGA family.
pub(crate) struct MggaExcitedStateXc<'a, F: MggaThirdDerivativeFunctional> {
    pub integrator: &'a PreparedMggaXcIntegrator<F>,
    pub functional: &'a F,
    pub alpha_density: &'a Array2<f64>,
    pub beta_density: &'a Array2<f64>,
}

impl<F: MggaThirdDerivativeFunctional> ExcitedStateXc for MggaExcitedStateXc<'_, F> {
    fn apply_kernel(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        self.integrator
            .apply_unrestricted_kernel(self.alpha_density, self.beta_density, alpha, beta)
    }

    fn apply_third_derivative(
        &self,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        self.integrator.apply_unrestricted_third_derivative(
            self.alpha_density,
            self.beta_density,
            alpha,
            beta,
        )
    }

    fn potential_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        difference: [&Array2<f64>; 2],
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        unrestricted_mgga_potential_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            [self.alpha_density, self.beta_density],
            difference,
            molecule.atom.len(),
            Some(partition),
        )
    }

    fn kernel_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        transition: [&Array2<f64>; 2],
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        unrestricted_mgga_kernel_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            [self.alpha_density, self.beta_density],
            transition,
            molecule.atom.len(),
            Some(partition),
        )
    }

    fn supports_third_derivatives(&self) -> bool {
        self.functional.supports_third_derivatives()
    }
}
