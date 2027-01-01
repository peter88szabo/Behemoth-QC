//! Physical inputs and stationarity checks for UKS derivatives.
use anyhow::{bail, Result};
use ndarray::{s, Array2};

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::range_separated::CoulombKernel;
use crate::integrals::ri_jk::GaussianBasisIdentity;
use crate::lowdin_gendiag::lowdin_orthogonalizer;
use crate::molecule::Molecule;
use crate::numeric::linalg::{orthonormal_commutator_error_array2, Backend, LinAlg};
use crate::solver::restricted_scf::vector_rms;

use super::super::rks::gradient_reference::FunctionalIdentity;
use super::super::rks::{DftTwoElectronMode, RksOptions};
use super::UksResult;

#[derive(Clone, Debug)]
pub(crate) struct UksGradientReference {
    basis: GaussianBasisIdentity,
    representation: RhfBasisRepresentation,
    auxiliary: Option<String>,
    fraction: f64,
    // The short-range fraction cannot distinguish e.g. PBE0 and HSE06.
    // Preserve both weights and omega in bohr^-1 from the SCF operator
    // independently of the editable fields in the public UKS result.
    range: Option<CoulombKernel>,
    pub(crate) spin_residuals: [f64; 2],
    // A standalone CPKS calculation must reconstruct the actual functional
    // and angular orders. An exchange fraction alone cannot identify either.
    functional: FunctionalIdentity,
    corrections: crate::dispersion::MolecularCorrectionOptions,
    range_cholesky_threshold: Option<f64>,
    grid: super::super::MolecularGridOptions,
    angular_orders: std::sync::Arc<[usize]>,
    pub(crate) nonlocal: Option<super::super::vv10_integrator::Vv10Reference>,
}

impl UksGradientReference {
    /// Retain the actual functional and moving-grid topology supplied to
    /// the integrator. A display label cannot establish kernel equivalence.
    pub(crate) fn new(
        molecule: &Molecule,
        options: &RksOptions,
        fraction: f64,
        range: Option<CoulombKernel>,
        spin_residuals: [f64; 2],
        angular_orders: std::sync::Arc<[usize]>,
        functional: FunctionalIdentity,
        vv10: Option<&super::super::vv10_integrator::PreparedVv10>,
    ) -> Self {
        Self {
            nonlocal: super::super::vv10_integrator::Vv10Reference::capture(&options.nonlocal, vv10),
            basis: GaussianBasisIdentity::for_scf(molecule, options.basis_representation),
            representation: options.basis_representation,
            auxiliary: match &options.two_electron_mode {
                DftTwoElectronMode::Exact => None,
                DftTwoElectronMode::Rijk(fit) => {
                    Some(fit.auxiliary_basis_name.to_ascii_lowercase())
                }
            },
            fraction,
            range,
            spin_residuals,
            functional,
            range_cholesky_threshold: options.range_cholesky_threshold,
            corrections: options.molecular_corrections.clone(),
            grid: options.grid.clone(),
            angular_orders,
        }
    }

    /// Validate geometry, fitting model and quadrature for a UKS Hessian.
    /// The CPKS code separately validates the
    /// spin projectors, electron counts, stationary Focks and XC energy.
    #[cfg(feature = "libxc")]
    pub(crate) fn validate_hessian(
        &self,
        molecule: &Molecule,
        options: &RksOptions,
        functional: FunctionalIdentity,
        grid: &super::super::MolecularGrid,
        fraction: f64,
        range: Option<CoulombKernel>,
    ) -> Result<()> {
        anyhow::ensure!(
            self.basis == GaussianBasisIdentity::for_scf(molecule, options.basis_representation)
                && self.representation == options.basis_representation
                && match (&self.auxiliary,&options.two_electron_mode) {
                    (None,DftTwoElectronMode::Exact)=>true,
                    (Some(name),DftTwoElectronMode::Rijk(fit))=>name.eq_ignore_ascii_case(&fit.auxiliary_basis_name),
                    _=>false,
                }
                && self.range_cholesky_threshold.is_none()
                && self.fraction == fraction
                && self.range == range,
            "UKS Hessian geometry, basis or exchange differs from the SCF reference"
        );
        anyhow::ensure!(
            self.functional == functional
                && self.corrections == options.molecular_corrections
                && self.grid == options.grid
                && self.angular_orders == grid.angular_orders,
            "UKS Hessian requires the same LibXC functional and grid as the SCF reference"
        );
        Ok(())
    }

    pub(crate) fn validate(
        &self,
        molecule: &Molecule,
        options: &RksOptions,
        uks: &UksResult,
    ) -> Result<()> {
        let auxiliary = match &options.two_electron_mode {
            DftTwoElectronMode::Exact => None,
            DftTwoElectronMode::Rijk(fit) => Some(fit.auxiliary_basis_name.to_ascii_lowercase()),
        };
        if self.basis != GaussianBasisIdentity::for_scf(molecule, options.basis_representation)
            || self.representation != options.basis_representation
            || self.representation != uks.basis_representation
            || self.auxiliary != auxiliary
            || self.fraction != uks.exact_exchange_fraction
            || self.range != uks.range_separation
            || self.range_cholesky_threshold != options.range_cholesky_threshold
            || self.corrections != options.molecular_corrections
            || self.grid != options.grid
        {
            bail!("UKS gradient geometry, basis, occupations or fitting model differ from the SCF reference");
        }
        if !uks.converged
            || !self.fraction.is_finite()
            || !(0.0..=1.0).contains(&self.fraction)
            || self
                .spin_residuals
                .iter()
                .any(|r| !r.is_finite() || *r > options.orbital_gradient_tolerance)
        {
            bail!("RI-JK UKS gradient requires a stationary per-spin SCF reference; tighten SCF thresholds");
        }
        let electrons = molecule.electron_count()?;
        if uks.alpha_electrons + uks.beta_electrons != electrons
            || uks.alpha_electrons as isize - uks.beta_electrons as isize
                != molecule.multi as isize - 1
        {
            bail!("UKS gradient occupations differ from the molecule");
        }
        let n = uks.density.nrows();
        if n == 0
            || uks.density.dim() != (n, n)
            || uks.overlap.dim() != (n, n)
            || uks.alpha_density.dim() != (n, n)
            || uks.beta_density.dim() != (n, n)
            || uks.packed_ao_electron_repulsion_integrals.is_some()
            || uks
                .overlap
                .iter()
                .chain(uks.density.iter())
                .any(|v| !v.is_finite())
        {
            bail!("invalid RI-JK UKS gradient reference dimensions or two-electron model");
        }
        if uks
            .density
            .iter()
            .zip(uks.alpha_density.iter().zip(&uks.beta_density))
            .any(|(d, (a, b))| (d - a - b).abs() > 1e-9)
        {
            bail!("UKS gradient total and spin densities differ");
        }
        let algebra = LinAlg::new(Backend::Auto)?;
        let orthogonalizer = lowdin_orthogonalizer(&uks.overlap, options.overlap_eigenvalue_floor)?;
        for (c, fock, density, occupied) in [
            (
                &uks.alpha_molecular_orbitals,
                &uks.alpha_kohn_sham_matrix,
                &uks.alpha_density,
                uks.alpha_electrons,
            ),
            (
                &uks.beta_molecular_orbitals,
                &uks.beta_kohn_sham_matrix,
                &uks.beta_density,
                uks.beta_electrons,
            ),
        ] {
            if c.nrows() != n
                || c.ncols() < occupied
                || fock.dim() != (n, n)
                || c.iter()
                    .chain(fock.iter())
                    .chain(density.iter())
                    .any(|v| !v.is_finite())
            {
                bail!("invalid occupied-spin data for RI-JK UKS gradient");
            }
            let error = orthonormal_commutator_error_array2(
                &algebra,
                fock,
                density,
                &uks.overlap,
                &orthogonalizer,
            )?;
            let rms = vector_rms(&error);
            if !rms.is_finite() || rms > options.orbital_gradient_tolerance {
                bail!(
                    "RI-JK UKS gradient spin residual {rms:e} exceeds orbital_gradient_tolerance"
                );
            }
            if occupied == 0 {
                if density.iter().any(|v| v.abs() > 1e-9) {
                    bail!("empty UKS spin has a nonzero density");
                }
                continue;
            }
            let c = c.slice(s![.., ..occupied]);
            let sc = algebra.matmul_views(uks.overlap.view(), c);
            let gram = algebra.matmul_views(c.t(), sc.view());
            if gram
                .indexed_iter()
                .any(|((i, j), v)| (v - if i == j { 1.0 } else { 0.0 }).abs() > 1e-8)
            {
                bail!("UKS occupied orbitals are not overlap-orthonormal");
            }
            let fc = algebra.matmul_views(fock.view(), c);
            let foo = algebra.matmul_views(c.t(), fc.view());
            let residual = fc - algebra.matmul_views(sc.view(), foo.view());
            let rms = (residual.iter().map(|v| v * v).sum::<f64>() / (n * occupied) as f64).sqrt();
            if !rms.is_finite() || rms > 1e-6 {
                bail!("RI-JK UKS occupied Fock residual is too large ({rms:e})");
            }
        }
        Ok(())
    }
}

/// Gauge-invariant stationary Pulay density, using the final raw spin Focks.
pub(crate) fn stationary_weighted_density(uks: &UksResult) -> Result<Array2<f64>> {
    let algebra = LinAlg::new(Backend::Auto)?;
    let mut weighted = Array2::zeros(uks.density.dim());
    for (c, fock, occupied) in [
        (
            &uks.alpha_molecular_orbitals,
            &uks.alpha_kohn_sham_matrix,
            uks.alpha_electrons,
        ),
        (
            &uks.beta_molecular_orbitals,
            &uks.beta_kohn_sham_matrix,
            uks.beta_electrons,
        ),
    ] {
        if occupied == 0 {
            continue;
        }
        let c = c.slice(s![.., ..occupied]);
        let fc = algebra.matmul_views(fock.view(), c);
        let foo = algebra.matmul_views(c.t(), fc.view());
        let cfoo = algebra.matmul_views(c, foo.view());
        weighted += &algebra.matmul_views(cfoo.view(), c.t());
    }
    Ok(weighted)
}
