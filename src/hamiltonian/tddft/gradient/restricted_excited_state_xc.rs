//! Dispatch over functional families for the *restricted* excited-state
//! gradient.
//!
//! The closed-shell counterpart of [`super::excited_state_xc`]. Both exist for
//! the same reason: the four exchange-correlation operations an excited-state
//! gradient needs are the same four for every functional family, but they are
//! reached through different concrete types, which cannot be unified by
//! generics alone without threading a family parameter through the whole
//! driver.
//!
//! # Why a separate trait rather than reusing the unrestricted one
//!
//! Not for tidiness -- for work. The unrestricted trait takes and returns a
//! spin-resolved pair at every step, and a closed shell would have to pass the
//! same matrix twice and receive two identical results. The doubling is not
//! only in the algebra: an unrestricted kernel evaluation asks LibXC for the
//! spin-resolved derivatives (`v2rho2` has three components rather than one,
//! `v2sigma2` six rather than one) and contracts every one of them. Running a
//! closed shell through it therefore costs roughly twice what it should, at
//! every grid point of every response iteration.
//!
//! So the restricted trait is genuinely narrower: one density in, one matrix
//! out.
//!
//! # The normalisation difference
//!
//! Quantities quadratic in the response amplitudes carry different weights in
//! the two paths, and this is the one place where a restricted driver cannot
//! simply copy the unrestricted one. The solver normalises
//! `<X+Y|X-Y> = 1` over the *concatenated* spin blocks, so on a closed shell
//! each unrestricted block equals the restricted amplitude divided by
//! `sqrt(2)`. Everything quadratic in the amplitudes therefore doubles when
//! moving from the unrestricted convention to the restricted one:
//!
//! | Constant | Restricted | Unrestricted |
//! |---|---|---|
//! | `third_derivative_weight` | 1 | 1/4 |
//! | kernel-term weight of Eq. (25) | 1/2 | 1/4 |
//!
//! Both restricted values are pinned by the finite-difference test in
//! `kohn_sham_tests.rs`, which predates this module.

use anyhow::Result;
use ndarray::Array2;

use crate::correlation::dft::functionals::{
    GgaFunctional, GgaThirdDerivativeFunctional, LdaThirdDerivativeFunctional,
    MggaThirdDerivativeFunctional,
};
use crate::correlation::dft::{
    kernel_geometric_gradient, potential_geometric_gradient,
    restricted_lda_kernel_geometric_gradient, restricted_lda_potential_geometric_gradient,
    restricted_mgga_kernel_geometric_gradient, restricted_mgga_potential_geometric_gradient,
    BeckePartition, MolecularGrid, PreparedGgaXcIntegrator, PreparedMggaXcIntegrator,
    PreparedRestrictedGgaKernelAction,
    PreparedXcIntegrator,
};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

/// The four exchange-correlation operations a closed-shell excited-state
/// gradient needs.
///
/// `Send + Sync` because the response solver applies the kernel from worker
/// threads.
pub(crate) trait RestrictedExcitedStateXc: Send + Sync {
    /// The kernel applied to an AO density direction.
    fn apply_kernel(&self, direction: &Array2<f64>) -> Result<Array2<f64>>;

    /// Applies the kernel to a whole Davidson block.
    ///
    /// The default maps [`Self::apply_kernel`], which is correct but slow: the
    /// unprepared kernel re-evaluates the ground-state density, the functional
    /// and the kernel on every grid batch for every trial vector, and walks the
    /// batches serially. An implementation that can cache those and parallelise
    /// over grid batches -- as the ground-state exchange-correlation gradient
    /// does -- says so by overriding this.
    fn apply_kernel_block(&self, directions: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        directions
            .iter()
            .map(|direction| self.apply_kernel(direction))
            .collect()
    }

    /// `g^xc` contracted twice with the transition density.
    fn apply_third_derivative(&self, transition: &Array2<f64>) -> Result<Array2<f64>>;

    /// The full geometric derivative of `trace(P V_xc)`.
    ///
    /// The *full* derivative, not Eq. (31)'s first-derivative form: the
    /// potential depends on the geometry through the ground-state density as
    /// well as through the basis functions, and dropping the former was one of
    /// the traps this code has already fallen into once.
    fn potential_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        difference: &Array2<f64>,
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>>;

    /// The geometric derivative of the kernel contracted twice with the
    /// transition density.
    fn kernel_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        transition: &Array2<f64>,
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>>;

    /// True when the functional supplies third derivatives at all.
    ///
    /// Excitation *energies* need only the kernel, so a functional can be
    /// perfectly usable for a spectrum and unusable for a gradient. The driver
    /// says so by name rather than letting the failure surface as a missing
    /// LibXC symbol.
    fn supports_third_derivatives(&self) -> bool;
}

/// The semilocal GGA family, global hybrids included.
///
/// Hybrids need no separate implementation: `LibxcHybridGga` implements
/// `GgaFunctional`, and the exact-exchange fraction is carried by the response
/// operator rather than by the functional object, so the only difference is a
/// number the driver passes elsewhere.
pub(crate) struct RestrictedGgaExcitedStateXc<'a, F>
where
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    pub integrator: &'a PreparedGgaXcIntegrator<F>,
    /// The ground-state density, functional and kernel, evaluated once for the
    /// whole response solve rather than once per trial vector, and applied with
    /// rayon across grid batches. The spectrum path has used this since it was
    /// written; the gradient path did not, and paid for it twice over -- in the
    /// Casida solve and again in the Z-vector equation, which applies the
    /// operator once per conjugate-gradient iteration.
    pub prepared: PreparedRestrictedGgaKernelAction<'a, F>,
    pub functional: &'a F,
    /// The converged closed-shell density, which every one of the four
    /// operations expands about.
    pub density: &'a Array2<f64>,
}

impl<F> RestrictedExcitedStateXc for RestrictedGgaExcitedStateXc<'_, F>
where
    F: GgaThirdDerivativeFunctional + GgaFunctional,
{
    fn apply_kernel(&self, direction: &Array2<f64>) -> Result<Array2<f64>> {
        self.prepared.apply(direction)
    }

    fn apply_kernel_block(&self, directions: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        self.prepared.apply_block(directions)
    }

    fn apply_third_derivative(&self, transition: &Array2<f64>) -> Result<Array2<f64>> {
        self.integrator
            .apply_restricted_third_derivative(self.density, transition)
    }

    fn potential_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        difference: &Array2<f64>,
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        potential_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            self.density,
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
        transition: &Array2<f64>,
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        kernel_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            self.density,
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
///
/// Separate from the semilocal implementation above for the same reason the
/// unrestricted path separates them: routing a local functional through the
/// GGA machinery gives identical numbers after evaluating a great many AO
/// gradients and multiplying every one of them by zero.
pub(crate) struct RestrictedLdaExcitedStateXc<'a, F: LdaThirdDerivativeFunctional> {
    pub integrator: &'a PreparedXcIntegrator<F>,
    pub functional: &'a F,
    /// The converged closed-shell **total** density. Totals throughout, which
    /// is the convention `apply_restricted_kernel` and
    /// `apply_restricted_third_derivative` both take.
    pub density: &'a Array2<f64>,
}

impl<F: LdaThirdDerivativeFunctional> RestrictedExcitedStateXc
    for RestrictedLdaExcitedStateXc<'_, F>
{
    fn apply_kernel(&self, direction: &Array2<f64>) -> Result<Array2<f64>> {
        self.integrator.apply_restricted_kernel(self.density, direction)
    }

    fn apply_third_derivative(&self, transition: &Array2<f64>) -> Result<Array2<f64>> {
        self.integrator
            .apply_restricted_third_derivative(self.density, transition)
    }

    fn potential_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        difference: &Array2<f64>,
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        restricted_lda_potential_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            self.density,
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
        transition: &Array2<f64>,
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        restricted_lda_kernel_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            self.density,
            transition,
            molecule.atom.len(),
            Some(partition),
        )
    }

    fn supports_third_derivatives(&self) -> bool {
        self.functional.supports_third_derivatives()
    }
}

/// The tau-dependent meta-GGA family, closed shell.
///
/// Hybrids need no separate implementation, for the same reason the GGA rung
/// does not: `LibxcHybridMgga` forwards its kernel and third derivative to the
/// `LibxcMgga` it wraps, and the exact-exchange fraction is carried by the
/// response operator rather than by the functional object. Adding anything
/// here would double-count the exchange.
pub(crate) struct RestrictedMggaExcitedStateXc<'a, F: MggaThirdDerivativeFunctional> {
    pub integrator: &'a PreparedMggaXcIntegrator<F>,
    pub functional: &'a F,
    /// The converged closed-shell **total** density, which is the convention
    /// `apply_restricted_kernel` and `apply_restricted_third_derivative` take.
    pub density: &'a Array2<f64>,
}

impl<F: MggaThirdDerivativeFunctional> RestrictedExcitedStateXc
    for RestrictedMggaExcitedStateXc<'_, F>
{
    fn apply_kernel(&self, direction: &Array2<f64>) -> Result<Array2<f64>> {
        self.integrator.apply_restricted_kernel(self.density, direction)
    }

    fn apply_third_derivative(&self, transition: &Array2<f64>) -> Result<Array2<f64>> {
        self.integrator
            .apply_restricted_third_derivative(self.density, transition)
    }

    fn potential_gradient(
        &self,
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: &MolecularGrid,
        difference: &Array2<f64>,
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        restricted_mgga_potential_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            self.density,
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
        transition: &Array2<f64>,
        partition: &BeckePartition,
    ) -> Result<Vec<[f64; 3]>> {
        restricted_mgga_kernel_geometric_gradient(
            molecule,
            representation,
            grid,
            self.functional,
            self.density,
            transition,
            molecule.atom.len(),
            Some(partition),
        )
    }

    fn supports_third_derivatives(&self) -> bool {
        self.functional.supports_restricted_third_derivatives()
    }
}
