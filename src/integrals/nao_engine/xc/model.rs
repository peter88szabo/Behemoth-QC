//! One interface over the exchange-correlation families the NAO engine drives.
//!
//! The SCF driver should not care whether a functional needs the density
//! gradient. Wrapping each family behind this trait keeps that branch out of
//! the driver and leaves room for meta-GGA without touching it again.

use anyhow::Result;
use ndarray::{Array2, ArrayView2};

use crate::correlation::dft::functionals::{GgaFunctional, LdaFunctional, MggaFunctional};

use super::super::eval::{DerivativeOrder, GridAoCache};
use super::super::tolerances::NaoTolerances;
use super::super::{NaoBasis, NaoGrid};
use super::gga::{
    gga_exchange_correlation, gga_exchange_correlation_cached, gga_with_local_potential_cached,
};
use super::lda::lda_exchange_correlation;
use super::mgga::mgga_exchange_correlation;

/// Assembled exchange-correlation contribution for one density.
#[derive(Clone, Debug)]
pub struct XcContribution {
    pub energy: f64,
    pub matrix: Array2<f64>,
    pub integrated_electrons: f64,
}

/// Shared local-potential/XC assembly. Keeping this separate from
/// XcContribution makes the combined matrix's meaning explicit.
pub struct LocalPotentialXcContribution {
    pub matrix: Array2<f64>,
    pub xc_energy: f64,
    pub local_energy: f64,
    pub integrated_electrons: f64,
}

/// An exchange-correlation treatment the restricted Kohn-Sham driver can use.
pub trait NaoXcModel: Send + Sync {
    /// Label used in reporting.
    fn name(&self) -> &'static str;

    /// Concrete implementation behind the trait object, including the
    /// functional family. A display name alone cannot identify a kernel.
    fn gradient_model_type(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Exact settings used to define this XC energy. A custom model with
    /// stored state must identify it explicitly to support a later gradient.
    /// Use a stable order and f64::to_bits for numerical parameters. Use
    /// Some(Vec::new()) when the type, name and exchange fraction suffice.
    /// Undeclared state still permits an energy calculation.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        (std::mem::size_of_val(self) == 0).then(Vec::new)
    }

    /// Fraction of exact exchange mixed in, zero for a pure functional.
    fn exchange_fraction(&self) -> f64 {
        0.0
    }

    fn evaluate(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        density_matrix: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
    ) -> Result<XcContribution>;

    /// Derivative order this model needs from a cached orbital evaluation.
    ///
    /// The driver builds one cache to the deepest order any consumer asks for.
    fn required_order(&self) -> DerivativeOrder {
        DerivativeOrder::Value
    }

    /// As [`Self::evaluate`], reusing precomputed orbital values when given.
    ///
    /// The default ignores the cache, so a family that has not been converted
    /// stays correct while losing only the saving.
    fn evaluate_cached(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        density_matrix: ArrayView2<'_, f64>,
        _occupied_orbitals: Option<ArrayView2<'_, f64>>,
        tolerances: &NaoTolerances,
        _cache: Option<&GridAoCache>,
    ) -> Result<XcContribution> {
        self.evaluate(basis, grid, density_matrix, tolerances)
    }

    /// Optionally evaluate rho once and integrate a local potential with XC.
    /// Unsupported families return None WITHOUT invoking the provider, letting
    /// the driver use the ordinary independent J/XC paths unchanged.
    fn evaluate_with_local_potential_cached(
        &self,
        _basis: &NaoBasis,
        _grid: &NaoGrid,
        _density_matrix: ArrayView2<'_, f64>,
        _occupied_orbitals: Option<ArrayView2<'_, f64>>,
        _tolerances: &NaoTolerances,
        _cache: &GridAoCache,
        _provider: &mut dyn FnMut(&[f64]) -> Result<(Vec<f64>, f64)>,
    ) -> Result<Option<LocalPotentialXcContribution>> {
        Ok(None)
    }

    /// Optionally share the finite-grid T+V+Pulay pass with the XC gradient.
    /// Unsupported families return None without doing any work. The FFT force
    /// driver uses this only when its one-electron terms use the same grid.
    #[allow(clippy::too_many_arguments)]
    fn gradient_with_one_electron_cached(
        &self,
        _basis: &NaoBasis,
        _grid: &NaoGrid,
        _centers: &[[f64; 3]],
        _nuclei: &[([f64; 3], f64)],
        _density_matrix: ArrayView2<'_, f64>,
        _energy_weighted: ArrayView2<'_, f64>,
        _tolerances: &NaoTolerances,
        _cache: Option<&GridAoCache>,
    ) -> Result<Option<Array2<f64>>> {
        Ok(None)
    }

    /// `dE_xc/dR` at fixed density, shaped `(atoms, 3)`.
    /// Optional geometry-only cache, built and owned by the force driver.
    /// Unconverted functional families retain their existing correct path.
    fn gradient_cached(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        density_matrix: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
        _cache: Option<&GridAoCache>,
    ) -> Result<Array2<f64>> {
        self.gradient(basis, grid, centers, density_matrix, tolerances)
    }

    /// `dE_xc/dR` at fixed density, shaped `(atoms, 3)`.
    ///
    /// Families whose gradient is not implemented yet refuse here rather than
    /// silently returning the wrong thing: a GGA needs AO Hessians and a
    /// `d sigma/dR` chain rule that the LDA path does not have, and a force
    /// that quietly omits them would still look smooth.
    fn gradient(
        &self,
        _basis: &NaoBasis,
        _grid: &NaoGrid,
        _centers: &[[f64; 3]],
        _density_matrix: ArrayView2<'_, f64>,
        _tolerances: &NaoTolerances,
    ) -> Result<Array2<f64>> {
        anyhow::bail!(
            "the exchange-correlation gradient is not implemented for {}",
            self.name()
        )
    }
}

/// A pure local-density functional.
#[derive(Clone, Debug)]
pub struct LdaModel<F: LdaFunctional> {
    pub functional: F,
}

impl<F: LdaFunctional> NaoXcModel for LdaModel<F> {
    fn name(&self) -> &'static str {
        self.functional.name()
    }

    // Reuse the functional's full parameter record, including LibXC
    // component identifiers and any explicit range or kernel overrides.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        self.functional.gradient_parameters()
    }

    fn gradient(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        density_matrix: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
    ) -> Result<Array2<f64>> {
        Ok(super::gradient::lda_xc_gradient(
            basis,
            grid,
            centers,
            density_matrix,
            &self.functional,
            tolerances,
        ))
    }

    fn evaluate(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        density_matrix: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
    ) -> Result<XcContribution> {
        let result =
            lda_exchange_correlation(basis, grid, density_matrix, &self.functional, tolerances);
        Ok(XcContribution {
            energy: result.energy,
            matrix: result.matrix,
            integrated_electrons: result.integrated_electrons,
        })
    }
}

/// A generalized-gradient functional, optionally with exact exchange.
#[derive(Clone, Debug)]
pub struct GgaModel<F: GgaFunctional> {
    pub functional: F,
    /// Exact-exchange fraction; zero for a pure GGA.
    pub exchange_fraction: f64,
}

impl<F: GgaFunctional> GgaModel<F> {
    pub fn pure(functional: F) -> Self {
        Self {
            functional,
            exchange_fraction: 0.0,
        }
    }
}

impl<F: GgaFunctional> NaoXcModel for GgaModel<F> {
    fn name(&self) -> &'static str {
        self.functional.name()
    }

    // Reuse the functional's full parameter record, including LibXC
    // component identifiers and any explicit range or kernel overrides.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        self.functional.gradient_parameters()
    }

    fn gradient_with_one_electron_cached(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        nuclei: &[([f64; 3], f64)],
        density_matrix: ArrayView2<'_, f64>,
        energy_weighted: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
        cache: Option<&GridAoCache>,
    ) -> Result<Option<Array2<f64>>> {
        Ok(Some(
            super::gradient::one_electron_pulay_gga_gradient_cached(
                basis,
                grid,
                centers,
                nuclei,
                density_matrix,
                energy_weighted,
                &self.functional,
                tolerances,
                cache,
            ),
        ))
    }

    fn gradient_cached(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        density_matrix: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
        cache: Option<&GridAoCache>,
    ) -> Result<Array2<f64>> {
        Ok(super::gradient::gga_xc_gradient_cached(
            basis,
            grid,
            centers,
            density_matrix,
            &self.functional,
            tolerances,
            cache,
        ))
    }

    fn gradient(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        density_matrix: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
    ) -> Result<Array2<f64>> {
        Ok(super::gradient::gga_xc_gradient(
            basis,
            grid,
            centers,
            density_matrix,
            &self.functional,
            tolerances,
        ))
    }

    fn exchange_fraction(&self) -> f64 {
        self.exchange_fraction
    }

    fn required_order(&self) -> DerivativeOrder {
        DerivativeOrder::Gradient
    }

    fn evaluate_with_local_potential_cached(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        density_matrix: ArrayView2<'_, f64>,
        occupied_orbitals: Option<ArrayView2<'_, f64>>,
        tolerances: &NaoTolerances,
        cache: &GridAoCache,
        provider: &mut dyn FnMut(&[f64]) -> Result<(Vec<f64>, f64)>,
    ) -> Result<Option<LocalPotentialXcContribution>> {
        let (xc, local_energy) = gga_with_local_potential_cached(
            basis,
            grid,
            density_matrix,
            occupied_orbitals,
            &self.functional,
            tolerances,
            Some(cache),
            Some(provider),
        )?;
        Ok(Some(LocalPotentialXcContribution {
            matrix: xc.matrix,
            xc_energy: xc.energy,
            local_energy,
            integrated_electrons: xc.integrated_electrons,
        }))
    }

    fn evaluate_cached(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        density_matrix: ArrayView2<'_, f64>,
        occupied_orbitals: Option<ArrayView2<'_, f64>>,
        tolerances: &NaoTolerances,
        cache: Option<&GridAoCache>,
    ) -> Result<XcContribution> {
        let result = gga_exchange_correlation_cached(
            basis,
            grid,
            density_matrix,
            occupied_orbitals,
            &self.functional,
            tolerances,
            cache,
        );
        Ok(XcContribution {
            energy: result.energy,
            matrix: result.matrix,
            integrated_electrons: result.integrated_electrons,
        })
    }

    fn evaluate(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        density_matrix: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
    ) -> Result<XcContribution> {
        let result =
            gga_exchange_correlation(basis, grid, density_matrix, &self.functional, tolerances);
        Ok(XcContribution {
            energy: result.energy,
            matrix: result.matrix,
            integrated_electrons: result.integrated_electrons,
        })
    }
}

/// A tau-dependent meta-GGA, optionally with exact exchange.
#[derive(Clone, Debug)]
pub struct MggaModel<F: MggaFunctional> {
    pub functional: F,
    /// Exact-exchange fraction; zero for a pure meta-GGA.
    pub exchange_fraction: f64,
}

impl<F: MggaFunctional> MggaModel<F> {
    pub fn pure(functional: F) -> Self {
        Self {
            functional,
            exchange_fraction: 0.0,
        }
    }
}

impl<F: MggaFunctional> NaoXcModel for MggaModel<F> {
    fn name(&self) -> &'static str {
        self.functional.name()
    }

    // Reuse the functional's full parameter record, including LibXC
    // component identifiers and any explicit range or kernel overrides.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        self.functional.gradient_parameters()
    }

    fn exchange_fraction(&self) -> f64 {
        self.exchange_fraction
    }

    fn evaluate(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        density_matrix: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
    ) -> Result<XcContribution> {
        let result =
            mgga_exchange_correlation(basis, grid, density_matrix, &self.functional, tolerances);
        Ok(XcContribution {
            energy: result.energy,
            matrix: result.matrix,
            integrated_electrons: result.integrated_electrons,
        })
    }

    fn gradient(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        density_matrix: ArrayView2<'_, f64>,
        tolerances: &NaoTolerances,
    ) -> Result<Array2<f64>> {
        Ok(super::gradient::mgga_xc_gradient(
            basis,
            grid,
            centers,
            density_matrix,
            &self.functional,
            tolerances,
        ))
    }
}

// Unrestricted counterparts. The same model types serve both spin cases, so a
// calculation cannot accidentally pair a restricted energy with an
// unrestricted potential from a differently-parameterized functional.

use super::super::scf_uks::NaoUksXcModel;
use super::unrestricted::uks_mgga_exchange_correlation;
use super::unrestricted::{
    uks_gga_exchange_correlation, uks_lda_exchange_correlation, UksXcResult,
};
use super::unrestricted_gradient::{
    uks_gga_xc_gradient, uks_lda_xc_gradient, uks_mgga_xc_gradient,
};

impl<F: LdaFunctional> NaoUksXcModel for LdaModel<F> {
    fn name(&self) -> &'static str {
        self.functional.name()
    }

    fn evaluate_unrestricted(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        tolerances: &NaoTolerances,
    ) -> Result<UksXcResult> {
        Ok(uks_lda_exchange_correlation(
            basis,
            grid,
            alpha_density.view(),
            beta_density.view(),
            &self.functional,
            tolerances,
        ))
    }

    fn gradient_unrestricted(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        tolerances: &NaoTolerances,
    ) -> Result<Array2<f64>> {
        Ok(uks_lda_xc_gradient(
            basis,
            grid,
            centers,
            alpha_density.view(),
            beta_density.view(),
            &self.functional,
            tolerances,
        ))
    }
}

impl<F: GgaFunctional> NaoUksXcModel for GgaModel<F> {
    fn name(&self) -> &'static str {
        self.functional.name()
    }

    fn exchange_fraction(&self) -> f64 {
        self.exchange_fraction
    }

    fn evaluate_unrestricted(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        tolerances: &NaoTolerances,
    ) -> Result<UksXcResult> {
        Ok(uks_gga_exchange_correlation(
            basis,
            grid,
            alpha_density.view(),
            beta_density.view(),
            &self.functional,
            tolerances,
        ))
    }

    fn gradient_unrestricted(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        tolerances: &NaoTolerances,
    ) -> Result<Array2<f64>> {
        Ok(self.unrestricted_gradient(
            basis,
            grid,
            centers,
            alpha_density,
            beta_density,
            tolerances,
        ))
    }
}

impl<F: GgaFunctional> GgaModel<F> {
    /// Spin-polarized exchange-correlation gradient for this model.
    ///
    /// Kept as an inherent method so the trait impl above stays a one-liner
    /// and the two spin cases read the same way.
    fn unrestricted_gradient(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        tolerances: &NaoTolerances,
    ) -> Array2<f64> {
        uks_gga_xc_gradient(
            basis,
            grid,
            centers,
            alpha_density.view(),
            beta_density.view(),
            &self.functional,
            tolerances,
        )
    }
}

impl<F: MggaFunctional> NaoUksXcModel for MggaModel<F> {
    fn name(&self) -> &'static str {
        self.functional.name()
    }

    fn exchange_fraction(&self) -> f64 {
        self.exchange_fraction
    }

    fn evaluate_unrestricted(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        tolerances: &NaoTolerances,
    ) -> Result<UksXcResult> {
        Ok(uks_mgga_exchange_correlation(
            basis,
            grid,
            alpha_density.view(),
            beta_density.view(),
            &self.functional,
            tolerances,
        ))
    }

    fn gradient_unrestricted(
        &self,
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        tolerances: &NaoTolerances,
    ) -> Result<Array2<f64>> {
        Ok(uks_mgga_xc_gradient(
            basis,
            grid,
            centers,
            alpha_density.view(),
            beta_density.view(),
            &self.functional,
            tolerances,
        ))
    }
}
