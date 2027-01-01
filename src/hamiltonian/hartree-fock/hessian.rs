//! Analytical Cartesian Hessians of real, stationary Hartree–Fock determinants.
//!
//! The reference and all derivatives use the same Gaussian basis. At fixed
//! occupied subspaces the normalized spin projector is
//! P = Y (Y^T S Y)^-1 Y^T. Its metric derivative -P S^X P supplies the
//! moving-basis part of the density response. CPHF solves only for changes
//! of the subspaces. Differentiating the stationary energy eliminates all
//! second-order orbital coefficients, leaving a Schur complement.
//!
//! The high-spin ROHF equations use common rotations of nested occupied
//! subspaces. The two physical spin Focks enter separately. Orbital energies
//! of an arbitrary effective ROHF Fock never enter the response.
//!
//! Related open-shell formulation: Osamura et al., Chem. Phys. (1982),
//! <https://www.sciencedirect.com/science/article/abs/pii/0301010482870730>.

mod assembly;
pub(crate) mod ks;
pub(crate) mod operator;
mod reference;
pub(crate) mod rijk;
pub(crate) mod solve;
#[cfg(test)]
mod tests;

use super::{
    restricted_hartree_fock, restricted_open_shell_hartree_fock, unrestricted_hartree_fock,
    HartreeFockTwoElectronMode, RhfOptions, RhfResult, RohfResult, UhfResult,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
pub(crate) use assembly::compute_model;
use ndarray::Array2;
pub(crate) use reference::{check_open_geometry, Orbitals, Reference, Space};
pub(crate) use rijk::separated_gradient as separated_ri_gradient;
pub(crate) use rijk::Local as RiIntegralMotion;

/// How the common electronic response equations were solved. All routes
/// use the same physical operator, including the unshifted orbital gaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CphfSolver {
    /// No occupied–virtual rotation, or all perturbations vanish.
    Trivial,
    /// One positive-definite factorization for all nuclear directions.
    Cholesky,
    /// Indefinite but nonsingular response, using a symmetric eigensolve.
    SymmetricEigen,
    /// Matrix-free orbital response with packed AO integrals.
    PackedKrylov,
    /// Matrix-free orbital response with the fitted Coulomb and exchange.
    FittedKrylov,
    /// Matrix-free orbital response with integral-direct J/K products.
    DirectKrylov,
}

/// Born–Oppenheimer energy curvature at the input geometry. These matrices
/// are **unprojected** and unweighted, in hartree/bohr², ordered as
/// (atom 0 x,y,z, atom 1 x,y,z, ...). A frequency driver can project
/// translations and rotations after mass weighting.
#[derive(Debug)]
pub struct HfHessianResult {
    /// Converged total HF or KS energy including the nuclear repulsion, hartree.
    pub total_energy: f64,
    /// Symmetric sum of the following three physical contributions.
    pub hessian: Array2<f64>,
    /// Explicit second derivatives, including -Tr[W S^XY] and any grid terms.
    pub explicit: Array2<f64>,
    /// Normalization response of the occupied projectors at fixed spans.
    pub metric_response: Array2<f64>,
    /// Change of the occupied subspaces obtained by the CPHF/CPKS solve.
    pub orbital_response: Array2<f64>,
    /// Relaxed dipole Jacobian, shape (3N,3), in e bohr per bohr.
    /// The origin is the fixed Cartesian origin, including for charged ions.
    pub dipole_derivatives: Array2<f64>,
    /// Number of independent real occupied–virtual rotations.
    pub rotations: usize,
    /// Selected numerical algorithm for the orbital response.
    pub solver: CphfSolver,
    /// Maximum absolute stationarity residual of the reference in hartree.
    pub stationarity: f64,
    /// Maximum absolute CPHF or CPKS equation residual, in hartree/bohr.
    pub maximum_residual: f64,
    /// Maximum nuclear Hessian asymmetry before roundoff symmetrization.
    pub maximum_asymmetry: f64,
    /// Largest absolute sum over atom displacements along a common axis.
    pub translation_residual: f64,
    /// Wall time for the fixed-density derivative integrals, seconds.
    pub integral_seconds: f64,
    /// Wall time for response setup, solve, contractions and dipole, seconds.
    pub response_seconds: f64,
    /// HF and KS share this result. The latter attaches the post-SCF
    /// terms on return, while HF-3c attaches them in the job driver.
    molecular_curvature_applied: bool,
}

impl HfHessianResult {
    /// Add the explicit nuclear curvature of the post-SCF correction in
    /// hartree/bohr², once, to a result whose total energy already includes
    /// it. Verify the model, energy and forces against the reference first.
    /// D3, EEQ-D4, CHG, gCP and SRB depend only on geometry and net charge.
    /// They leave orbital response and electric dipole derivatives unchanged.
    pub fn add_molecular_correction_curvature(
        &mut self,
        molecule: &Molecule,
        options: &crate::dispersion::MolecularCorrectionOptions,
        reference: &crate::dispersion::MolecularCorrectionResult,
    ) -> Result<()> {
        ensure!(
            !self.molecular_curvature_applied,
            "molecular corrections are already included in the analytical Hessian"
        );
        let Some(h) = crate::dispersion::hessian::checked(molecule, options, reference)? else {
            return Ok(());
        };
        ensure!(
            self.hessian.dim() == h.dim() && self.explicit.dim() == h.dim(),
            "molecular correction and SCF Hessians have different dimensions"
        );
        self.explicit += &h;
        self.hessian += &h;
        self.molecular_curvature_applied = true;
        self.translation_residual = assembly::translation(&self.hessian);
        Ok(())
    }
}

/// Both four-centre and RI-JK CPHF assume field-free translational
/// invariance. Embedded or field-dependent Hamiltonians require additional
/// differentiated operators.
fn check_model(mol: &Molecule, _options: &RhfOptions) -> Result<()> {
    ensure!(
        mol.method.elec_field == [0.; 3]
            && mol.method.coulomb_embedding.is_none()
            && mol.method.polarizable_continuum.is_none(),
        "analytical HF Hessians require a field-free, unembedded molecule"
    );
    Ok(())
}

/// Converge closed-shell RHF once and solve its nuclear response.
pub fn restricted_hartree_fock_hessian(
    mol: &mut Molecule,
    options: &RhfOptions,
) -> Result<HfHessianResult> {
    check_model(mol, options)?;
    let rhf = restricted_hartree_fock(mol, options)?;
    restricted_hartree_fock_hessian_from_result(mol, &rhf, options)
}

/// Reuse converged RHF orbitals and, if retained, their packed AO ERIs.
/// The density in RhfResult includes both spin occupations.
pub fn restricted_hartree_fock_hessian_from_result(
    mol: &mut Molecule,
    rhf: &RhfResult,
    options: &RhfOptions,
) -> Result<HfHessianResult> {
    check_model(mol, options)?;
    let reference = Reference::restricted(mol, rhf, options)?;
    assembly::compute(mol, reference, options)
}

/// Converge UHF once. Both spin densities respond to every displacement.
pub fn unrestricted_hartree_fock_hessian(
    mol: &mut Molecule,
    options: &RhfOptions,
) -> Result<HfHessianResult> {
    check_model(mol, options)?;
    let uhf = unrestricted_hartree_fock(mol, options)?;
    unrestricted_hartree_fock_hessian_from_result(mol, &uhf, options)
}

/// Differentiate a converged UHF determinant at the same nuclear geometry.
pub fn unrestricted_hartree_fock_hessian_from_result(
    mol: &mut Molecule,
    uhf: &UhfResult,
    options: &RhfOptions,
) -> Result<HfHessianResult> {
    check_model(mol, options)?;
    let reference = Reference::unrestricted(mol, uhf, options)?;
    assembly::compute(mol, reference, options)
}

/// Converge a high-spin ROHF determinant once and solve its common-orbital
/// response. The alpha occupied space contains the beta occupied space.
pub fn restricted_open_shell_hartree_fock_hessian(
    mol: &mut Molecule,
    options: &RhfOptions,
) -> Result<HfHessianResult> {
    check_model(mol, options)?;
    let rohf = restricted_open_shell_hartree_fock(mol, options)?;
    restricted_open_shell_hartree_fock_hessian_from_result(mol, &rohf, options)
}

/// Reuse converged high-spin ROHF orbitals, with closed–open, closed–virtual
/// and open–virtual rotations and no rotations within equal-occupation blocks.
pub fn restricted_open_shell_hartree_fock_hessian_from_result(
    mol: &mut Molecule,
    rohf: &RohfResult,
    options: &RhfOptions,
) -> Result<HfHessianResult> {
    check_model(mol, options)?;
    let reference = Reference::open_shell(mol, rohf, options)?;
    assembly::compute(mol, reference, options)
}
