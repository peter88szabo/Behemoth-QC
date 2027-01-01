//! Molecular bookkeeping for normalized real spherical Gaussian functions.
//!
//! Behemoth stores each basis shell as normalized Cartesian components. The
//! energy and derivative integral kernels deliberately keep that established
//! representation. This file supplies the small, geometry-independent basis
//! transformation needed by molecular RHF, gradients, and post-HF methods.

use anyhow::{Context, Result};
use ndarray::Array2;

use crate::integrals::cartesian_to_spherical::{cartesian_to_spherical_transform, n_spherical};
use crate::integrals::eri_obara_saika::n_cart;
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};

/// Dense molecular transform with spherical rows and Cartesian columns.
///
/// The matrix is block diagonal by shell. Retaining it as one dense matrix is
/// intentional: molecular operator transformations then use the project's
/// existing BLAS interface, and their cost is negligible compared with ERIs.
#[derive(Clone, Debug)]
pub(crate) struct MolecularSphericalBasis {
    transform: Array2<f64>,
    cartesian_count: usize,
    spherical_count: usize,
}

impl MolecularSphericalBasis {
    /// Builds the molecular transform in the exact shell order of flattened AOs.
    pub(crate) fn new(molecule: &Molecule) -> Self {
        let mut shell_angular_momenta = Vec::new();
        for atom in &molecule.atom {
            for shell in &atom.basis.shells {
                let component = shell
                    .lshells
                    .first()
                    .expect("a molecular basis shell contains Cartesian components");
                let angular_momentum = component.iter().sum::<isize>() as usize;
                assert_eq!(shell.lshells.len(), n_cart(angular_momentum));
                shell_angular_momenta.push(angular_momentum);
            }
        }

        let cartesian_count = shell_angular_momenta.iter().copied().map(n_cart).sum();
        let spherical_count = shell_angular_momenta.iter().copied().map(n_spherical).sum();
        let mut transform = Array2::<f64>::zeros((spherical_count, cartesian_count));
        let mut cartesian_offset = 0usize;
        let mut spherical_offset = 0usize;
        for angular_momentum in shell_angular_momenta {
            let shell_transform = cartesian_to_spherical_transform(angular_momentum);
            for spherical in 0..shell_transform.spherical_count() {
                for cartesian in 0..shell_transform.cartesian_count() {
                    transform[(spherical_offset + spherical, cartesian_offset + cartesian)] =
                        shell_transform.coefficient(spherical, cartesian);
                }
            }
            cartesian_offset += shell_transform.cartesian_count();
            spherical_offset += shell_transform.spherical_count();
        }

        Self {
            transform,
            cartesian_count,
            spherical_count,
        }
    }

    /// The spherical-by-Cartesian transform itself.
    ///
    /// Needed when an operator has to be rotated on two *different* bases at
    /// once, as a cross overlap between a guess basis and a target basis does.
    /// [`Self::transform_operator`] cannot do that: it applies one molecule's
    /// transform to both sides.
    pub(crate) const fn transform_matrix(&self) -> &Array2<f64> {
        &self.transform
    }

    /// Number of normalized Cartesian functions in the source basis.
    pub(crate) const fn cartesian_count(&self) -> usize {
        self.cartesian_count
    }

    /// Number of pure real spherical functions in the target basis.
    pub(crate) const fn spherical_count(&self) -> usize {
        self.spherical_count
    }

    /// Transforms a covariant AO operator as T A T transpose.
    /// Folds a spherical density back onto the Cartesian AO product space,
    /// as `T^T P T`.
    ///
    /// This is not the inverse of [`Self::transform_operator`] -- that map is
    /// not invertible, since the Cartesian space is larger -- but it is what
    /// the trace identity needs. For any Cartesian one-electron operator `A`,
    ///
    /// ```text
    /// Tr[P_sph (T A T^T)] = Tr[(T^T P_sph T) A]
    /// ```
    ///
    /// so an expectation value over many operators can fold the density once
    /// instead of transforming every operator. Continuum solvation needs
    /// exactly that: the solute potential at each of a thousand cavity points
    /// is one such expectation value.
    pub(crate) fn fold_density_to_cartesian(&self, spherical: &Array2<f64>) -> Result<Array2<f64>> {
        assert_eq!(spherical.dim(), (self.spherical_count, self.spherical_count));
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for a density fold")?;
        let left = linalg.matmul_views(self.transform.t(), spherical.view());
        Ok(linalg.matmul(&left, &self.transform))
    }

    pub(crate) fn transform_operator(&self, cartesian: &Array2<f64>) -> Result<Array2<f64>> {
        assert_eq!(
            cartesian.dim(),
            (self.cartesian_count, self.cartesian_count)
        );
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for a spherical AO transform")?;
        let left = linalg.matmul(&self.transform, cartesian);
        Ok(linalg.matmul_transpose_right_views(left.view(), self.transform.view()))
    }

    /// Maps a spherical density-like contravariant matrix into Cartesian AOs.
    ///
    /// If spherical basis functions satisfy chi spherical = T chi Cartesian,
    /// then a density matrix obeys P Cartesian = T transpose P spherical T.
    /// The same mapping applies to the energy-weighted density in the Pulay term.
    pub(crate) fn back_transform_density(&self, spherical: &Array2<f64>) -> Result<Array2<f64>> {
        assert_eq!(
            spherical.dim(),
            (self.spherical_count, self.spherical_count)
        );
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for a spherical density transform")?;
        let transform_transpose = self.transform.t().to_owned();
        let left = linalg.matmul(&transform_transpose, spherical);
        Ok(linalg.matmul(&left, &self.transform))
    }

    /// Projects a Cartesian initial density into the pure spherical subspace.
    ///
    /// R is the right inverse T transpose times inverse of T T transpose. The
    /// least-squares pure density is R transpose P R. A final trace correction
    /// preserves the requested electron count in the transformed overlap metric.
    pub(crate) fn project_initial_density(
        &self,
        cartesian_density: &Array2<f64>,
        spherical_overlap: &Array2<f64>,
        electron_count: usize,
    ) -> Result<Array2<f64>> {
        assert_eq!(
            cartesian_density.dim(),
            (self.cartesian_count, self.cartesian_count)
        );
        assert_eq!(
            spherical_overlap.dim(),
            (self.spherical_count, self.spherical_count)
        );
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for spherical guess projection")?;
        let gram =
            linalg.matmul_transpose_right_views(self.transform.view(), self.transform.view());
        let gram_inverse = linalg
            .inv(&gram)
            .context("failed to invert the Cartesian-to-spherical shell metric")?;
        let transform_transpose = self.transform.t().to_owned();
        let right_inverse = linalg.matmul(&transform_transpose, &gram_inverse);
        let right_inverse_transpose = right_inverse.t().to_owned();
        let left = linalg.matmul(&right_inverse_transpose, cartesian_density);
        let mut spherical_density = linalg.matmul(&left, &right_inverse);

        let mut trace = 0.0;
        for row in 0..self.spherical_count {
            for column in 0..self.spherical_count {
                trace += spherical_density[(row, column)] * spherical_overlap[(column, row)];
            }
        }
        if std::env::var_os("BEHEMOTH_SCF_DIIS_TRACE").is_some() {
            eprintln!("SCF initial-guess projection: unscaled electrons {trace:.12}, target {electron_count}");
        }
        if trace.abs() > f64::EPSILON {
            spherical_density *= electron_count as f64 / trace;
        }
        Ok(spherical_density)
    }
}
