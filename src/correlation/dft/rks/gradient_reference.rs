//! Physical inputs of an RKS wavefunction used for a later nuclear gradient.
//! The derivative must use the same stationary energy E[P,R]. Iteration
//! settings, output labels and workspace sizes do not define this energy.

use super::super::functionals::{GgaFunctional, LdaFunctional, MggaFunctional};
use super::super::molecular_grid::{MolecularGrid, MolecularGridOptions};
use super::options::{DftTwoElectronMode, RksOptions};
use crate::dispersion::MolecularCorrectionOptions;
use crate::integrals::{range_separated::CoulombKernel, ri_jk::GaussianBasisIdentity};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use std::{any::type_name, sync::Arc};

/// Preserve the actual kernel and its family. Two pure GGAs can have
/// the same exact exchange fraction, and LibXC can give two different
/// parameter sets the same functional name. The display label is arbitrary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FunctionalIdentity {
    family: &'static str,
    implementation: &'static str,
    name: &'static str,
    parameters: Option<Vec<(&'static str, u64)>>,
}

impl FunctionalIdentity {
    /// Local density and spin potentials, including the explicit legacy choices.
    pub(in super::super) fn lda<F: LdaFunctional>(f: &F) -> Self {
        Self {
            family: "LDA",
            implementation: type_name::<F>(),
            name: f.name(),
            parameters: f.gradient_parameters(),
        }
    }

    /// Semilocal GGA energy and derivatives, including range overrides.
    pub(in super::super) fn gga<F: GgaFunctional>(f: &F) -> Self {
        Self {
            family: "GGA",
            implementation: type_name::<F>(),
            name: f.name(),
            parameters: f.gradient_parameters(),
        }
    }

    /// Meta-GGA including the dependence on kinetic energy density τ.
    pub(in super::super) fn mgga<F: MggaFunctional>(f: &F) -> Self {
        Self {
            family: "meta-GGA",
            implementation: type_name::<F>(),
            name: f.name(),
            parameters: f.gradient_parameters(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct GradientReference {
    basis: GaussianBasisIdentity,
    auxiliary_basis: Option<String>,
    functional: FunctionalIdentity,
    exact_exchange_fraction: f64,
    range: Option<CoulombKernel>,
    range_cholesky_threshold: Option<f64>,
    grid: MolecularGridOptions,
    angular_orders: Arc<[usize]>,
    pub(crate) nonlocal: Option<super::super::vv10_integrator::Vv10Reference>,
    corrections: MolecularCorrectionOptions,
}

impl GradientReference {
    /// Recover the same moving-grid partition for the cBSE optical force.
    #[cfg(feature = "libxc")]
    pub(crate) fn correlation_radii(&self) -> super::super::BeckeRadiusAdjustment {
        self.grid.radius_adjustment
    }

    /// Capture the quadrature actually supplied to the XC integrator and
    /// the XC and exchange operators before moving them into the SCF.
    /// The range kernel uses inverse bohr. Exchange fractions are unitless.
    /// Recover the quadrature for a vertical PBE correlation response.
    /// Compare the actual SCF kernel and its parameters, including the
    /// functional implementation. PBE0 mixes exchange only, so it has the
    /// same unscaled correlation functional as PBE. A display name or the
    /// global fraction of Fock exchange alone cannot identify that kernel.
    #[cfg(feature = "libxc")]
    pub(crate) fn pbe_correlation_grid(
        &self,
        molecule: &Molecule,
        representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation,
    ) -> Result<MolecularGrid> {
        use super::super::functionals::{LibxcAssembledGga, LibxcGgaPair, LibxcHybridGga, Pbe};
        ensure!(
            self.basis == GaussianBasisIdentity::for_scf(molecule, representation),
            "correlation response requires the geometry and AO basis used in the RKS calculation"
        );
        let is_pbe = self.exact_exchange_fraction == 0.0
            && (self.functional == FunctionalIdentity::gga(&Pbe)
                || self.functional
                    == FunctionalIdentity::gga(&LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe")?)
                || self.functional
                    == FunctionalIdentity::gga(&LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe")?));
        let is_pbe0 = (self.exact_exchange_fraction - 0.25).abs() < 1e-12
            && self.functional
                == FunctionalIdentity::gga(&LibxcHybridGga::new_for_scf("hyb_gga_xc_pbeh")?);
        ensure!(
            (is_pbe || is_pbe0) && self.range.is_none() && self.nonlocal.is_none(),
            "the correlation-only kernel requires a PBE or PBE0 RKS reference"
        );
        let grid = MolecularGrid::build(molecule, &self.grid)?;
        self.validate_topology(&grid)?;
        Ok(grid)
    }

    /// Capture the quadrature actually supplied to the XC integrator and
    /// the XC and exchange operators before moving them into the SCF.
    /// The range kernel uses inverse bohr. Exchange fractions are unitless.
    pub(super) fn new(
        molecule: &Molecule,
        options: &RksOptions,
        grid: &MolecularGrid,
        functional: FunctionalIdentity,
        exact_exchange_fraction: f64,
        range: Option<CoulombKernel>,
        vv10: Option<&super::super::vv10_integrator::PreparedVv10>,
    ) -> Self {
        Self {
            nonlocal: super::super::vv10_integrator::Vv10Reference::capture(
                &options.nonlocal,
                vv10,
            ),
            functional,
            exact_exchange_fraction,
            range,
            range_cholesky_threshold: options.range_cholesky_threshold,
            basis: GaussianBasisIdentity::for_scf(molecule, options.basis_representation),
            grid: options.grid.clone(),
            angular_orders: grid.angular_orders.clone(),
            corrections: options.molecular_corrections.clone(),
            auxiliary_basis: match &options.two_electron_mode {
                DftTwoElectronMode::Exact => None,
                DftTwoElectronMode::Rijk(options) => {
                    Some(options.auxiliary_basis_name.to_ascii_lowercase())
                }
            },
        }
    }

    /// The caller can supply a new functional only if it identifies the
    /// original kernel exactly. Combined drivers retain their own clone.
    pub(in super::super) fn validate_functional(&self, supplied: FunctionalIdentity) -> Result<()> {
        ensure!(
            self.functional.parameters.is_some() && supplied.parameters.is_some(),
            "standalone RKS gradients require a kernel with declared gradient_parameters. Use the combined SCF and gradient driver for a custom kernel"
        );
        ensure!(
            self.functional == supplied,
            "RKS gradient functional or parameters differ from the SCF reference ({} {}, requested {} {})",
            self.functional.family, self.functional.name, supplied.family, supplied.name
        );
        Ok(())
    }

    /// Two trajectories can share all user settings but freeze different
    /// Lebedev orders. Compare each shell even if their totals happen to agree.
    pub(in super::super) fn validate_topology(&self, grid: &MolecularGrid) -> Result<()> {
        ensure!(
            self.angular_orders == grid.angular_orders,
            "RKS gradient angular grid differs from the SCF reference. Reuse its grid scope or repeat the SCF"
        );
        Ok(())
    }

    /// Validate inputs that affect the energy and derivative integrals.
    /// Grid response is a derivative choice. Neither it nor the choice
    /// of exact ERI recurrence changes the original SCF Hamiltonian.
    pub(in super::super) fn validate(
        &self,
        molecule: &Molecule,
        options: &RksOptions,
        exact_exchange_fraction: f64,
        range: Option<CoulombKernel>,
    ) -> Result<()> {
        ensure!(
            self.exact_exchange_fraction == exact_exchange_fraction
                && self.range == range
                && self.range_cholesky_threshold == options.range_cholesky_threshold,
            "RKS derivative exact exchange, factorization or range separation differs from the SCF reference"
        );
        ensure!(
            self.basis == GaussianBasisIdentity::for_scf(molecule, options.basis_representation),
            "RKS gradient geometry, basis, charge, multiplicity, AO representation or external field differs from the SCF reference"
        );
        ensure!(
            self.grid == options.grid,
            "RKS gradient grid settings differ from the SCF reference"
        );
        ensure!(
            self.corrections == options.molecular_corrections,
            "RKS gradient molecular corrections differ from the SCF reference"
        );
        let same_model = match (&self.auxiliary_basis, &options.two_electron_mode) {
            (None, DftTwoElectronMode::Exact) => true,
            (Some(name), DftTwoElectronMode::Rijk(ri)) => {
                name.eq_ignore_ascii_case(&ri.auxiliary_basis_name)
            }
            _ => false,
        };
        ensure!(
            same_model,
            "RKS gradient two-electron model or fitting basis does not match the SCF reference"
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "gradient_reference_tests.rs"]
mod tests;
