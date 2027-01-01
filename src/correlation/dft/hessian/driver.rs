//! Ground-state RKS and UKS Hessians for LibXC LDA, GGA and kinetic-energy
//! density meta-GGA. Global and range-separated hybrids support bare and fitted J/K.
//!
//! The molecular driver restricts availability independently of the
//! derivative blocks implemented by LibXC and the integral engine. Never
//! drop a term or substitute a simpler functional to obtain a Hessian.

use super::super::{
    functionals::LibxcAssembledHybridMgga, range_separated_methods,
    rks::gradient_reference::FunctionalIdentity, vv10::Vv10Parameters,
    vv10_integrator::Vv10Reference, DftTwoElectronMode, MolecularGrid, RksOptions, RksResult,
    UksResult,
};
use super::{functional::Functional, grid::Grid, nonlocal::Nonlocal};
use crate::hamiltonian::hartree_fock::{
    hessian::{compute_model, Reference},
    HartreeFockTwoElectronMode, RhfOptions,
};
use crate::integrals::range_separated::CoulombKernel;
use crate::molecule::Molecule;
use anyhow::{ensure, Result};

/// The stationary response solver reports all contributions in Eh/bohr²,
/// the dipole Jacobian in e, and the residuals of the coupled equations.
/// On KS references its fixed-density and metric parts include the grid.
pub type KsHessianResult = crate::hamiltonian::hartree_fock::HfHessianResult;

/// Physical Hamiltonian, with any named range-separated method resolved
/// exactly as in the two SCF drivers.
struct Model {
    functional: Functional,
    fraction: f64,
    range: Option<CoulombKernel>,
    nonlocal: Option<Vv10Parameters>,
}

impl Model {
    /// Check terms that need extra derivative equations before doing
    /// any integral work. In particular, a fitted SCF needs derivatives
    /// of its fitting solve even when it represents a pure functional.
    fn new<'o>(
        mol: &Molecule,
        options: &'o RksOptions,
        spec: &str,
    ) -> Result<(Self, std::borrow::Cow<'o, RksOptions>)> {
        options.validate()?;
        ensure!(
            options.range_cholesky_threshold.is_none(),
            "analytic KS Hessians do not differentiate a range Cholesky factorization"
        );
        ensure!(
            mol.method.elec_field == [0.; 3]
                && mol.method.coulomb_embedding.is_none()
                && mol.method.polarizable_continuum.is_none(),
            "analytic KS Hessians require a field-free, unembedded molecule"
        );
        ensure!(
            options.grid_response,
            "analytic KS Hessians require moving-grid response"
        );
        let recipe = options
            .functional_display_name
            .as_deref()
            .and_then(range_separated_methods::resolve)
            .or_else(|| range_separated_methods::resolve(spec));
        // Keep the effective options for the subsequent reference checks.
        // In particular, omega-B97M-D4 shares the semilocal part of
        // omega-B97M-V, but replaces VV10 with EEQ-D4 including ATM.
        let mut effective = std::borrow::Cow::Borrowed(options);
        let spec = if let Some(method) = recipe {
            method.configure(effective.to_mut())?;
            method.libxc
        } else {
            spec
        };
        let options = effective.as_ref();
        let corrections = &options.molecular_corrections;
        ensure!(
            !corrections.chg || (corrections.d3.is_none() && corrections.d4.is_none()),
            "CHG dispersion cannot be combined with D3/D4"
        );
        let (functional, fraction, range) = Functional::parse(spec)?;
        // The τ-dependent semilocal model requires the same nuclear AO
        // orders as GGA. Functional::parse checks the full LibXC kernel,
        // including ρτ, στ and ττ, and excludes Laplacian dependence.
        // For separated hybrids the scalar fraction is the short-range
        // limit (zero for LC-wPBE). Preserve the full operator for CPKS.
        ensure!(
            match &functional {
                Functional::Lda(_) | Functional::Gga(_) | Functional::Mgga(_) =>
                    range.is_none() && fraction == 0.,
                Functional::HybridGga(_)
                | Functional::Pbeh3c(_)
                | Functional::HybridMgga(_)
                | Functional::HybridPair(_) => (0.0..=1.0).contains(&fraction),
            },
            "incompatible exchange coefficients for analytical KS Hessian ({spec})"
        );
        // The SCF driver can infer a nonlocal term from LibXC even when
        // the input options contain no explicit VV10 parameters.
        let nonlocal = match &functional {
            Functional::HybridGga(x) if options.nonlocal.enabled => x.vv10_parameters()?,
            Functional::HybridMgga(x) if options.nonlocal.enabled => x.vv10_parameters()?,
            _ => None,
        };
        ensure!(
            nonlocal.is_none() || range.is_some(),
            "VV10 analytical derivatives require the separated hybrid SCF driver"
        );
        ensure!(
            options.nonlocal_correlation.is_none() || options.nonlocal_correlation == nonlocal,
            "the VV10 parameters do not match the requested functional"
        );
        Ok((
            Self {
                functional,
                fraction,
                range,
                nonlocal,
            },
            effective,
        ))
    }

}

impl Functional {
    /// Match the exact SCF wrapper and its parameters, including the
    /// single/pair distinction for hybrid meta-GGAs.
    pub(super) fn identity(&self) -> FunctionalIdentity {
        match self {
            Functional::Lda(x) => FunctionalIdentity::lda(x),
            Functional::Gga(x) => FunctionalIdentity::gga(x),
            Functional::HybridGga(x) => FunctionalIdentity::gga(x),
            Functional::Pbeh3c(x) => FunctionalIdentity::gga(x),
            Functional::Mgga(x) => FunctionalIdentity::mgga(x),
            Functional::HybridMgga(x) => {
                FunctionalIdentity::mgga(&LibxcAssembledHybridMgga::Single(x.clone()))
            }
            Functional::HybridPair(x) => {
                FunctionalIdentity::mgga(&LibxcAssembledHybridMgga::Pair(x.clone()))
            }
        }
    }

}

impl Model {
    /// A single spin-summed channel and two one-spin channels differ only
    /// in their projector weight and occupied/virtual rotation maps.
    fn compute(
        self,
        mol: &mut Molecule,
        options: &RksOptions,
        mut reference: Reference,
        grid: MolecularGrid,
        xc_energy: f64,
        nlc_energy: f64,
        nlc_reference: Option<&Vv10Reference>,
        force_direct: bool,
    ) -> Result<KsHessianResult> {
        // The shared HF engine keeps full Coulomb J and uses this one
        // kernel for the explicit K derivatives, nuclear driving terms,
        // metric response and CPKS operator. At fixed omega (bohr^-1)
        // the SR and LR coefficients multiply erfc(omega*r)/r and
        // erf(omega*r)/r. Never multiply these ERIs by fraction again.
        // Global hybrids have equal coefficients. LibXC already weights
        // the semilocal energy, potential and kernel for each recipe.
        let exchange = self.range.unwrap_or(CoulombKernel::Separated {
            omega: 0.,
            short_range: self.fraction,
            long_range: self.fraction,
        });
        let settings = RhfOptions {
            two_electron_mode: match &options.two_electron_mode {
                DftTwoElectronMode::Exact => HartreeFockTwoElectronMode::Exact,
                DftTwoElectronMode::Rijk(fit) => HartreeFockTwoElectronMode::Rijk(fit.clone()),
            },
            basis_representation: options.basis_representation,
            eri_algorithm: options.eri_algorithm,
            eri_screening_tolerance: options.eri_screening_tolerance,
            eri_shell_screening: options.eri_shell_screening,
            use_integral_direct_fock: force_direct,
            max_memory_mb: options.max_memory_mb,
            verbosity: 0,
            ..RhfOptions::default()
        };
        // The printed XC energy includes VV10. Check its two pieces
        // independently because their quadratures generally differ.
        let nonlocal = Vv10Reference::rebuild(nlc_reference, mol, options, self.nonlocal)?
            .map(|nl| Nonlocal::new(mol, options, nl, nlc_energy))
            .transpose()?;
        ensure!(
            nonlocal.is_some() || nlc_energy == 0.,
            "missing VV10 Hessian reference"
        );
        let xc = Grid::new(
            mol,
            options,
            grid,
            self.functional,
            xc_energy - nlc_energy,
            nonlocal,
        )?;
        #[cfg(test)]
        let xc = {
            let mut x = xc;
            x.force_direct = force_direct;
            x
        };
        #[cfg(not(test))]
        debug_assert!(!force_direct);
        // Keep the entire stationary wavefunction live, including both
        // physical spin matrices. Packed integrals are counted separately.
        reference.retained_bytes = xc.storage()?.saturating_add(
            8usize
                .saturating_mul(16)
                .saturating_mul(reference.nao().saturating_pow(2)),
        );
        compute_model(mol, reference, &settings, exchange, Some(Box::new(xc)))
    }
}

/// Check the LibXC functional, exchange and any additional energy terms. A
/// numerical CLI path may be selected *before* this calculation.
/// A solver failure in an eligible calculation must remain visible.
pub fn check_libxc_hessian_model(mol: &Molecule, options: &RksOptions, spec: &str) -> Result<()> {
    Model::new(mol, options, spec).map(|_| ())
}

impl Molecule {
    /// Run an eligible RKS calculation and solve CPKS for all nuclear
    /// perturbations. Use the same LibXC specification as the SCF energy API.
    pub fn density_functional_closed_shell_libxc_hessian(
        &mut self,
        options: &RksOptions,
        spec: &str,
    ) -> Result<KsHessianResult> {
        check_libxc_hessian_model(self, options, spec)?;
        let scf = if Functional::is_pbeh_3c(spec) {
            self.density_functional_closed_shell_pbeh_3c(options)?
        } else {
            self.density_functional_closed_shell_libxc(options, spec)?
        };
        self.density_functional_closed_shell_libxc_hessian_from_result(options, spec, &scf)
    }

    /// Reuse a stationary closed-shell LibXC determinant at the current
    /// geometry. The original grid topology and functional must match.
    pub fn density_functional_closed_shell_libxc_hessian_from_result(
        &mut self,
        options: &RksOptions,
        spec: &str,
        scf: &RksResult,
    ) -> Result<KsHessianResult> {
        restricted(self, options, spec, scf, false)
    }

    /// Run an eligible UKS calculation and solve the coupled spin equations.
    /// All orbitals have integer occupations. An empty beta sector is valid.
    pub fn density_functional_unrestricted_libxc_hessian(
        &mut self,
        options: &RksOptions,
        spec: &str,
    ) -> Result<KsHessianResult> {
        check_libxc_hessian_model(self, options, spec)?;
        let scf = if Functional::is_pbeh_3c(spec) {
            self.density_functional_unrestricted_pbeh_3c(options)?
        } else {
            self.density_functional_unrestricted_libxc(options, spec)?
        };
        self.density_functional_unrestricted_libxc_hessian_from_result(options, spec, &scf)
    }

    /// Reuse a stationary unrestricted LibXC reference. A determinant from
    /// a different charge, geometry, fitting model or basis is rejected.
    pub fn density_functional_unrestricted_libxc_hessian_from_result(
        &mut self,
        options: &RksOptions,
        spec: &str,
        scf: &UksResult,
    ) -> Result<KsHessianResult> {
        unrestricted(self, options, spec, scf, false)
    }
}

/// Validate the stationary energy and the model before borrowing its ERIs.
pub(super) fn restricted(
    mol: &mut Molecule,
    options: &RksOptions,
    spec: &str,
    scf: &RksResult,
    force_direct: bool,
) -> Result<KsHessianResult> {
    let (model, configured) = Model::new(mol, options, spec)?;
    let options = configured.as_ref();
    ensure!(
        scf.converged
            && scf.basis_representation == options.basis_representation
            && scf.exact_exchange_fraction == model.fraction
            && scf.range_separation == model.range
            && scf.embedding.is_none(),
        "incompatible RKS reference for analytical Hessian"
    );
    scf.gradient_reference
        .validate(mol, options, model.fraction, model.range)?;
    scf.gradient_reference
        .validate_functional(model.functional.identity())?;
    let grid = MolecularGrid::build(mol, &options.grid)?;
    scf.gradient_reference.validate_topology(&grid)?;
    ensure!(
        grid.len() == scf.grid_points,
        "RKS Hessian grid size differs from the SCF"
    );
    let r = super::super::orbital_response::restricted(mol, scf)?;
    let mut result = model.compute(
        mol,
        options,
        r,
        grid,
        scf.xc_energy,
        scf.nonlocal_correlation_energy,
        scf.gradient_reference.nonlocal.as_ref(),
        force_direct,
    )?;
    result.add_molecular_correction_curvature(
        mol,
        &options.molecular_corrections,
        &scf.molecular_corrections,
    )?;
    Ok(result)
}

/// Keep alpha and beta rotations independent and use the physical
/// spin-dependent KS matrices, including their occupied blocks.
pub(super) fn unrestricted(
    mol: &mut Molecule,
    options: &RksOptions,
    spec: &str,
    scf: &UksResult,
    force_direct: bool,
) -> Result<KsHessianResult> {
    let (model, configured) = Model::new(mol, options, spec)?;
    let options = configured.as_ref();
    ensure!(
        scf.converged
            && scf.basis_representation == options.basis_representation
            && scf.exact_exchange_fraction == model.fraction
            && scf.range_separation == model.range
            && scf.embedding.is_none(),
        "incompatible UKS reference for analytical Hessian"
    );
    let grid = MolecularGrid::build(mol, &options.grid)?;
    scf.gradient_reference.validate_hessian(
        mol,
        options,
        model.functional.identity(),
        &grid,
        model.fraction,
        model.range,
    )?;
    ensure!(
        grid.len() == scf.grid_points,
        "UKS Hessian grid size differs from the SCF"
    );
    let r = super::super::orbital_response::unrestricted(mol, scf)?;
    let mut result = model.compute(
        mol,
        options,
        r,
        grid,
        scf.xc_energy,
        scf.nonlocal_correlation_energy,
        scf.gradient_reference.nonlocal.as_ref(),
        force_direct,
    )?;
    result.add_molecular_correction_curvature(
        mol,
        &options.molecular_corrections,
        &scf.molecular_corrections,
    )?;
    Ok(result)
}
