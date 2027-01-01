//! Self-consistent unrestricted Kohn--Sham driver.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::correlation::rijk::RiJkProvider;
use crate::dispersion::{evaluate_molecular_corrections, MolecularCorrectionResult};
use crate::hamiltonian::hartree_fock::scf::open_shell_accelerator::OpenShellAccelerator;
use crate::hamiltonian::hartree_fock::scf::scf_initialization::{
    build_spin_resolved_initial_density, follow_occupied_subspace_with_order, natural_orbitals,
    split_total_density,
};
use crate::hamiltonian::hartree_fock::scf::uhf::{
    damp_one_spin_density, one_spin_density,
    open_shell_occupations, spin_density_rms, spin_squared,
};
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfInitialGuess, RhfOptions};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::molecule::Molecule;
use crate::numeric::linalg::{orthonormal_commutator_error_array2, Backend, LinAlg};
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use crate::solver::direct_minimisation::{
    RESCUE_HANDBACK,
    minimise_over_orbital_rotations, print_fallback_banner, print_fallback_outcome,
    unrestricted_occupations, DirectMinimisationOptions,
};
use crate::solver::fock_build_report::FockBuild;
use crate::solver::fitted_correction::{inner_tolerances, print_summary, MAX_EXACT_STEPS};
use crate::solver::restricted_scf::{apply_spin_level_shift, physical_orbitals, vector_rms};
use crate::utils::calculation_output::{
    print_major_section, print_molecular_integral_timings, print_scf_converged_banner,
    MolecularIntegralTimings,
};

use super::super::direct_fock::{
    fock_build, prepare_rijk_start, reserved_start_bytes, start_thresholds,
    uses_direct_fock, DirectDftFock, ExactTwoElectron,
};
use super::super::functionals::{
    GgaFunctional, LdaFunctional, LdaFunctionalChoice, MggaFunctional,
};
use super::super::gga_xc_integrator::PreparedGgaXcIntegrator;
use super::super::mgga_xc_integrator::PreparedMggaXcIntegrator;
use super::super::molecular_grid::MolecularGrid;
use super::super::rks::gradient_reference::FunctionalIdentity;
use super::super::rks::scf::build_packed_eris;
use super::super::rks::{DftTwoElectronMode, RksOptions, RksTimings};
use super::super::xc_integrator::{PreparedXcIntegrator, SpinXcIntegrationResult};
use super::result::{UksIteration, UksResult};

/// Spin-polarized exchange-correlation integrator, abstracted over the
/// functional family (LDA/GGA/meta-GGA) so one SCF driver serves all of them.
///
/// Exposed to the crate rather than kept private to this module because
/// low-spin ROKS ([`crate::correlation::dft::lowspin_roks`]) drives the very
/// same integrator over several fixed microstate densities per iteration.
pub(crate) trait SpinXcDriver {
    /// Identify the actual kernel and its parameters for subsequent CPKS.
    fn response_identity(&self) -> FunctionalIdentity;

    /// Transfer the actual SCF grid and release the energy AO cache.
    fn into_grid(self: Box<Self>) -> MolecularGrid;
    fn integrate(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> Result<SpinXcIntegrationResult>;
    #[allow(clippy::too_many_arguments)]
    fn integrate_with_orbitals(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        _alpha_orbitals: &Array2<f64>,
        _alpha_occupied: usize,
        _beta_orbitals: &Array2<f64>,
        _beta_occupied: usize,
    ) -> Result<SpinXcIntegrationResult> {
        self.integrate(alpha_density, beta_density)
    }
    fn grid_point_count(&self) -> usize;
    fn has_cached_ao_values(&self) -> bool;
    fn ao_preparation_seconds(&self) -> f64;
}

impl<F: LdaFunctional> SpinXcDriver for PreparedXcIntegrator<F> {
    fn response_identity(&self) -> FunctionalIdentity {
        FunctionalIdentity::lda(&self.functional)
    }

    fn into_grid(self: Box<Self>) -> MolecularGrid {
        (*self).into_grid()
    }
    fn integrate(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> Result<SpinXcIntegrationResult> {
        self.integrate_unrestricted(alpha_density, beta_density)
    }

    fn grid_point_count(&self) -> usize {
        self.grid_point_count()
    }

    fn has_cached_ao_values(&self) -> bool {
        self.has_cached_ao_values()
    }

    fn ao_preparation_seconds(&self) -> f64 {
        self.ao_preparation_seconds()
    }
}

impl<F: GgaFunctional> SpinXcDriver for PreparedGgaXcIntegrator<F> {
    fn response_identity(&self) -> FunctionalIdentity {
        FunctionalIdentity::gga(&self.functional)
    }

    fn into_grid(self: Box<Self>) -> MolecularGrid {
        (*self).into_grid()
    }
    fn integrate(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> Result<SpinXcIntegrationResult> {
        self.integrate_unrestricted(alpha_density, beta_density)
    }

    fn grid_point_count(&self) -> usize {
        self.grid_point_count()
    }

    fn integrate_with_orbitals(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_orbitals: &Array2<f64>,
        alpha_occupied: usize,
        beta_orbitals: &Array2<f64>,
        beta_occupied: usize,
    ) -> Result<SpinXcIntegrationResult> {
        self.integrate_unrestricted_with_orbitals(
            alpha_density,
            beta_density,
            alpha_orbitals,
            alpha_occupied,
            beta_orbitals,
            beta_occupied,
        )
    }

    fn has_cached_ao_values(&self) -> bool {
        self.has_cached_ao_values()
    }

    fn ao_preparation_seconds(&self) -> f64 {
        self.ao_preparation_seconds()
    }
}

impl<F: MggaFunctional> SpinXcDriver for PreparedMggaXcIntegrator<F> {
    fn response_identity(&self) -> FunctionalIdentity {
        FunctionalIdentity::mgga(&self.functional)
    }

    fn into_grid(self: Box<Self>) -> MolecularGrid {
        (*self).into_grid()
    }
    fn integrate(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> Result<SpinXcIntegrationResult> {
        self.integrate_unrestricted(alpha_density, beta_density)
    }

    fn integrate_with_orbitals(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_orbitals: &Array2<f64>,
        alpha_occupied: usize,
        beta_orbitals: &Array2<f64>,
        beta_occupied: usize,
    ) -> Result<SpinXcIntegrationResult> {
        self.integrate_unrestricted_with_orbitals(
            alpha_density,
            beta_density,
            alpha_orbitals,
            alpha_occupied,
            beta_orbitals,
            beta_occupied,
        )
    }

    fn grid_point_count(&self) -> usize {
        self.grid_point_count()
    }

    fn has_cached_ao_values(&self) -> bool {
        self.has_cached_ao_values()
    }

    fn ao_preparation_seconds(&self) -> f64 {
        self.ao_preparation_seconds()
    }
}

/// One spin-polarized Kohn--Sham build at a *fixed* pair of spin densities.
///
/// Deliberately says nothing about self-consistency: this is the raw
/// energy-and-generalized-Fock evaluation at whatever densities were handed in.
/// UKS iterates it to stationarity; low-spin ROKS
/// ([`crate::correlation::dft::lowspin_roks`]) instead calls it once per
/// microstate at common orbitals and linearly combines the results, which is
/// exactly why neither microstate is individually stationary there.
pub(crate) struct UksBuild {
    pub(crate) nonlocal_correlation_energy: f64,
    pub(crate) coulomb_matrix: Option<Array2<f64>>,
    pub(crate) alpha_xc_matrix: Array2<f64>,
    pub(crate) beta_xc_matrix: Array2<f64>,
    pub(crate) alpha_kohn_sham_matrix: Array2<f64>,
    pub(crate) beta_kohn_sham_matrix: Array2<f64>,
    pub(crate) coulomb_energy: Option<f64>,
    pub(crate) two_electron_energy: f64,
    pub(crate) xc_energy: f64,
    pub(crate) electronic_energy: f64,
    pub(crate) integrated_alpha_electrons: f64,
    pub(crate) integrated_beta_electrons: f64,
}

/// Runs the selected production or explicit legacy unrestricted LDA method.
pub fn unrestricted_kohn_sham_lda(
    molecule: &mut Molecule,
    options: &RksOptions,
) -> Result<UksResult> {
    #[cfg(feature = "libxc")]
    {
        use super::super::functionals::LibxcAssembledLda;
        let spec = match options.functional {
            LdaFunctionalChoice::Svwn5 => Some("lda_x+lda_c_vwn"),
            LdaFunctionalChoice::SlaterPw92 => Some("lda_x+lda_c_pw"),
            LdaFunctionalChoice::Svwn5Legacy | LdaFunctionalChoice::SlaterPw92Legacy => None,
        };
        if let Some(spec) = spec {
            let functional = LibxcAssembledLda::parse(spec)?;
            return unrestricted_kohn_sham_lda_with_functional(
                molecule,
                options,
                functional,
                options.functional.name(),
            );
        }
    }
    #[cfg(not(feature = "libxc"))]
    if matches!(
        options.functional,
        LdaFunctionalChoice::Svwn5 | LdaFunctionalChoice::SlaterPw92
    ) {
        bail!(
            "{} requires the `libxc` feature; use an explicit legacy LDA choice or rebuild with LibXC",
            options.functional.name()
        );
    }
    unrestricted_kohn_sham_lda_with_functional(
        molecule,
        options,
        options.functional,
        options.functional.name(),
    )
}

pub fn unrestricted_kohn_sham_lda_with_functional<F: LdaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<UksResult> {
    run_uks(
        molecule,
        options,
        functional_name,
        0.0,
        move |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedXcIntegrator::new(
                molecule,
                options.basis_representation,
                grid,
                functional.clone(),
                memory_mb,
            )?))
        },
    )
}

pub fn unrestricted_kohn_sham_gga<F: GgaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<UksResult> {
    run_uks(
        molecule,
        options,
        functional_name,
        0.0,
        move |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedGgaXcIntegrator::new_unrestricted(
                molecule,
                options.basis_representation,
                grid,
                functional.clone(),
                memory_mb,
            )?))
        },
    )
}

/// Runs unrestricted Kohn--Sham with a full-range global-hybrid GGA.
pub fn unrestricted_kohn_sham_hybrid_gga<F: GgaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<UksResult> {
    if !exact_exchange_fraction.is_finite() || exact_exchange_fraction <= 0.0 {
        bail!("a global-hybrid UKS calculation requires a positive finite exact-exchange fraction");
    }
    run_uks(
        molecule,
        options,
        functional_name,
        exact_exchange_fraction,
        move |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedGgaXcIntegrator::new_unrestricted(
                molecule,
                options.basis_representation,
                grid,
                functional.clone(),
                memory_mb,
            )?))
        },
    )
}

/// Unrestricted erf-separated hybrid ground state. Alpha and beta orbitals
/// share the same radial kernel and semilocal functional parameters, but
/// contract independent spin densities for exact exchange.
pub fn unrestricted_kohn_sham_range_separated_gga<F: GgaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    kernel: crate::integrals::range_separated::CoulombKernel,
) -> Result<UksResult> {
    let crate::integrals::range_separated::CoulombKernel::Separated { short_range, .. } = kernel
    else {
        bail!("range-separated SCF requires an explicit separated kernel");
    };
    run_uks_with_range_separation(
        molecule,
        options,
        functional_name,
        short_range,
        false,
        None,
        None,
        None,
        move |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedGgaXcIntegrator::new_unrestricted(
                molecule,
                options.basis_representation,
                grid,
                functional.clone(),
                memory_mb,
            )?))
        },
        Some(kernel),
    )
    .map(|(result, _)| result)
}

/// Unrestricted erf-separated hybrid ground state. Alpha and beta orbitals
/// share the same radial kernel and semilocal functional parameters, but
/// contract independent spin densities for exact exchange.
pub fn unrestricted_kohn_sham_range_separated_mgga<F: MggaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    kernel: crate::integrals::range_separated::CoulombKernel,
) -> Result<UksResult> {
    let crate::integrals::range_separated::CoulombKernel::Separated { short_range, .. } = kernel
    else {
        bail!("range-separated SCF requires an explicit separated kernel");
    };
    run_uks_with_range_separation(
        molecule,
        options,
        functional_name,
        short_range,
        false,
        None,
        None,
        None,
        move |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedMggaXcIntegrator::new(
                molecule,
                options.basis_representation,
                grid,
                functional.clone(),
                memory_mb,
            )?))
        },
        Some(kernel),
    )
    .map(|(result, _)| result)
}

pub fn unrestricted_kohn_sham_mgga<F: MggaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<UksResult> {
    run_uks(
        molecule,
        options,
        functional_name,
        0.0,
        move |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedMggaXcIntegrator::new(
                molecule,
                options.basis_representation,
                grid,
                functional.clone(),
                memory_mb,
            )?))
        },
    )
}

/// Runs unrestricted Kohn--Sham with a full-range hybrid tau-meta-GGA.
pub fn unrestricted_kohn_sham_hybrid_mgga<F: MggaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<UksResult> {
    if !exact_exchange_fraction.is_finite() || exact_exchange_fraction <= 0.0 {
        bail!(
            "a hybrid meta-GGA UKS calculation requires a positive finite exact-exchange fraction"
        );
    }
    run_uks(
        molecule,
        options,
        functional_name,
        exact_exchange_fraction,
        move |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedMggaXcIntegrator::new(
                molecule,
                options.basis_representation,
                grid,
                functional.clone(),
                memory_mb,
            )?))
        },
    )
}

/// Converges the same functional on the same geometry with one electron
/// removed, and projects its orbitals into the target basis.
///
/// The cation is a closed-shell singlet where the target is a doublet, so it
/// has no open shell to be ambiguous about and converges where the target
/// oscillates. Its **LUMO is the target's singly occupied orbital**, which is
/// why the projection asks for `alpha_electrons` columns: one more than the
/// cation itself occupies. See [`crate::solver::minus_one_electron_guess`].
///
/// The integrator builder arrives type-erased. Taking it generically would make
/// each level of this recursion a new type -- `&P`, then `&&P`, and so on --
/// and monomorphisation would never terminate. `&dyn Fn` maps to itself.
fn unrestricted_minus_one_electron_seed(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional_name: &str,
    exact_exchange_fraction: f64,
    prepare_integrator: &dyn Fn(&Molecule, MolecularGrid, usize) -> Result<Box<dyn SpinXcDriver>>,
) -> Result<(Array2<f64>, Array2<f64>)> {
    use crate::solver::minus_one_electron_guess::{
        one_electron_removed, project_into_target_basis, spin_density, RemovedElectronOrbitals,
    };

    let basis = options.minus_one_electron_guess_basis.clone();
    let electron_count = molecule.electron_count()?;
    let (alpha_electrons, beta_electrons) = open_shell_occupations(electron_count, molecule.multi)?;
    let mut cation = one_electron_removed(molecule, &basis)?;

    if options.verbosity > 0 {
        println!();
        println!("  ==========================================================");
        println!("   Minus-1-electron guess");
        println!("  ==========================================================");
        println!(
            "   Converging {functional_name} on the same geometry with one electron",
        );
        println!(
            "   removed: charge {}, multiplicity {}, basis {basis}.",
            cation.charge, cation.multi
        );
        println!("   Its orbitals are projected back as the starting guess.");
        println!("  ----------------------------------------------------------");
    }

    // The guess run must not inherit anything that describes the target basis
    // or seed itself recursively.
    let mut guess_options = options.clone();
    guess_options.minus_one_electron_guess = false;
    guess_options.initial_alpha_density = None;
    guess_options.initial_beta_density = None;
    guess_options.initial_density = None;
    guess_options.verbosity = options.verbosity.saturating_sub(1);
    // A guess converged to the target's thresholds is wasted work: the
    // projection into a different basis perturbs it by far more than the last
    // three digits it spent iterations on. Loosened, not abandoned -- the
    // orbitals still have to be the cation's, which is the whole point.
    guess_options.energy_tolerance = options.energy_tolerance.max(1.0e-8);
    guess_options.density_tolerance = options.density_tolerance.max(1.0e-6);

    let guess = run_uks(
        &mut cation,
        &guess_options,
        functional_name,
        exact_exchange_fraction,
        prepare_integrator,
    )
    .context("the minus-one-electron guess calculation failed")?;
    if !guess.converged {
        bail!(
            "the minus-one-electron guess calculation did not converge, so it cannot seed the \
             target; switch minus_1electron_guess off or choose another \
             minus_1electron_guess_basis"
        );
    }

    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian_overlap = molecule.build_overlap_matrix();
    let target_spherical = matches!(
        options.basis_representation,
        RhfBasisRepresentation::Spherical
    )
    .then(|| MolecularSphericalBasis::new(molecule));
    let target_overlap = match &target_spherical {
        Some(basis) => basis.transform_operator(&cartesian_overlap)?,
        None => cartesian_overlap,
    };

    let source = RemovedElectronOrbitals {
        molecule: cation,
        alpha: guess.alpha_molecular_orbitals.clone(),
        beta: guess.beta_molecular_orbitals.clone(),
    };
    let (alpha, beta) = project_into_target_basis(
        &source,
        molecule,
        &target_overlap,
        target_spherical.as_ref(),
        alpha_electrons,
        beta_electrons,
        options.overlap_eigenvalue_floor,
    )?;

    if options.verbosity > 0 {
        // A guess that costs more than the SCF it replaces is not a speedup,
        // so its price is reported next to what it bought rather than folded
        // silently into the total.
        println!(
            "   Converged in {} iterations, {:.3} s",
            guess.iterations, guess.timings.total_seconds
        );
        println!("   Guess energy = {:.12} Eh", guess.total_energy);
        println!("  ==========================================================");
        println!();
    }
    Ok((spin_density(&alpha), spin_density(&beta)))
}

fn run_uks<P>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional_name: &str,
    exact_exchange_fraction: f64,
    prepare_integrator: P,
) -> Result<UksResult>
where
    P: Fn(&Molecule, MolecularGrid, usize) -> Result<Box<dyn SpinXcDriver>>,
{
    run_uks_prepared(
        molecule,
        options,
        functional_name,
        exact_exchange_fraction,
        false,
        prepare_integrator,
    )
    .map(|(result, _)| result)
}

pub(crate) struct PreparedUksGradient {
    pub provider: Option<RiJkProvider>,
    pub grid: MolecularGrid,
}

/// Every UKS reference enforces the raw spin residuals. The derivative
/// flag additionally requests derivative-compatible grids and providers.
pub(crate) fn run_uks_prepared<P>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional_name: &str,
    exact_exchange_fraction: f64,
    derivative_ready: bool,
    prepare_integrator: P,
) -> Result<(UksResult, PreparedUksGradient)>
where
    P: Fn(&Molecule, MolecularGrid, usize) -> Result<Box<dyn SpinXcDriver>>,
{
    run_uks_prepared_with_guess(
        molecule,
        options,
        functional_name,
        exact_exchange_fraction,
        derivative_ready,
        None,
        prepare_integrator,
    )
}

/// Internal continuation hook for matched-state displaced-energy validation.
/// Supplied occupied spaces are reorthonormalized in the new AO metric.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_uks_prepared_with_guess<P>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional_name: &str,
    exact_exchange_fraction: f64,
    derivative_ready: bool,
    orbital_guess: Option<(&Array2<f64>, &Array2<f64>)>,
    prepare_integrator: P,
) -> Result<(UksResult, PreparedUksGradient)>
where
    P: Fn(&Molecule, MolecularGrid, usize) -> Result<Box<dyn SpinXcDriver>>,
{
    run_uks_prepared_with_timed_guess(
        molecule,
        options,
        functional_name,
        exact_exchange_fraction,
        derivative_ready,
        orbital_guess,
        None,
        prepare_integrator,
    )
}

/// Continuation with explicitly accounted preliminary SCF work.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_uks_prepared_with_timed_guess<P>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional_name: &str,
    exact_exchange_fraction: f64,
    derivative_ready: bool,
    orbital_guess: Option<(&Array2<f64>, &Array2<f64>)>,
    preliminary_scf: Option<super::result::UksPreliminaryScf>,
    prepare_integrator: P,
) -> Result<(UksResult, PreparedUksGradient)>
where
    P: Fn(&Molecule, MolecularGrid, usize) -> Result<Box<dyn SpinXcDriver>>,
{
    run_uks_prepared_with_reused_provider(
        molecule,
        options,
        functional_name,
        exact_exchange_fraction,
        derivative_ready,
        orbital_guess,
        preliminary_scf,
        None,
        prepare_integrator,
    )
}

/// Grid-only continuation: transfer fitting data without rebuilding it.
/// The provider validates geometry, both bases, representation and memory budget.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_uks_prepared_with_reused_provider<P>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional_name: &str,
    exact_exchange_fraction: f64,
    derivative_ready: bool,
    orbital_guess: Option<(&Array2<f64>, &Array2<f64>)>,
    preliminary_scf: Option<super::result::UksPreliminaryScf>,
    reused_provider: Option<RiJkProvider>,
    prepare_integrator: P,
) -> Result<(UksResult, PreparedUksGradient)>
where
    P: Fn(&Molecule, MolecularGrid, usize) -> Result<Box<dyn SpinXcDriver>>,
{
    run_uks_with_range_separation(molecule, options, functional_name, exact_exchange_fraction,
        derivative_ready, orbital_guess, preliminary_scf, reused_provider, prepare_integrator, None)
}

/// Shared UKS SCF implementation with an explicit optional erf/erfc exchange
/// operator. A separated calculation retains full Coulomb J and uses one
/// weighted exchange tensor for both spin channels and all energy evaluations.
///
/// The energy test (Eh), RMS change of both AO densities and each spin's
/// orthonormal commutator (Eh) apply to the same rebuilt determinant, for
/// energies, gradients and response references alike. Only a whole spin
/// projector can supply the occupied orbitals for subsequent calculations.
/// A rescue is a new starting point for this test on the original grid.
pub(crate) fn run_uks_with_range_separation<P>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional_name: &str,
    exact_exchange_fraction: f64,
    derivative_ready: bool,
    orbital_guess: Option<(&Array2<f64>, &Array2<f64>)>,
    preliminary_scf: Option<super::result::UksPreliminaryScf>,
    reused_provider: Option<RiJkProvider>,
    prepare_integrator: P,
    range_separation: Option<crate::integrals::range_separated::CoulombKernel>,
) -> Result<(UksResult, PreparedUksGradient)>
where
    P: Fn(&Molecule, MolecularGrid, usize) -> Result<Box<dyn SpinXcDriver>>,
{
    let calculation_start = Instant::now();
    let preliminary_seconds = preliminary_scf.as_ref().map_or(0.0, |p| p.total_seconds);
    options.validate()?;
    anyhow::ensure!(options.corrected_grid.is_none(), "corrected XC grids require closed-shell RKS");
    anyhow::ensure!(range_separation.is_some() || options.range_cholesky_threshold.is_none(), "Cholesky DFT currently requires a range-separated functional");
    let use_factors=range_separation.is_some() && super::super::separated_integrals::factorized(options);
    // RI fits differentiate each radial metric separately. Pivoted
    // Cholesky vectors still have no corresponding derivative driver.
    anyhow::ensure!(!derivative_ready || options.range_cholesky_threshold.is_none(),
        "Cholesky range-separated gradients are unavailable");
    if let Some(kernel) = range_separation {
        kernel.validate()?;
        anyhow::ensure!(!derivative_ready || options.nonlocal_correlation.is_none() || options.grid_response,
            "VV10 derivatives require a moving nonlocal grid");
        anyhow::ensure!(!options.minus_one_electron_guess, "range-separated UKS currently requires a standard SCF initial guess");
    }
    // A minus-one-electron guess runs this same functional on this same
    // geometry with one electron removed, then seeds the real run with the
    // projected orbitals. It is done by re-entering this function rather than
    // by describing the method somewhere else: "the same type of SCF as the
    // target" is not a specification to be reimplemented, it is this code.
    if options.minus_one_electron_guess && options.initial_alpha_density.is_none() {
        let (alpha, beta) = unrestricted_minus_one_electron_seed(
            molecule,
            options,
            functional_name,
            exact_exchange_fraction,
            &prepare_integrator,
        )?;
        let mut seeded = options.clone();
        seeded.minus_one_electron_guess = false;
        seeded.initial_alpha_density = Some(alpha);
        seeded.initial_beta_density = Some(beta);
        return run_uks_prepared_with_reused_provider(
            molecule,
            &seeded,
            functional_name,
            exact_exchange_fraction,
            derivative_ready,
            orbital_guess,
            preliminary_scf,
            reused_provider,
            prepare_integrator,
        );
    }
    if derivative_ready && matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_)) {
        if !options.grid_response {
            bail!("RI-JK UKS analytical gradients require full grid_response=true");
        }
        if options.density_damping != 0.0 {
            bail!("RI-JK UKS gradients require undamped occupied-projector densities");
        }
    }
    let electron_count = molecule.electron_count()?;
    let (alpha_electrons, beta_electrons) = open_shell_occupations(electron_count, molecule.multi)?;
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian_aos = molecule.ao_data_flat.len();
    if cartesian_aos == 0 {
        bail!("UKS requires a molecular basis");
    }
    let spherical_basis = matches!(
        options.basis_representation,
        RhfBasisRepresentation::Spherical
    )
    .then(|| MolecularSphericalBasis::new(molecule));
    let number_of_aos = spherical_basis
        .as_ref()
        .map(MolecularSphericalBasis::spherical_count)
        .unwrap_or(cartesian_aos);
    if alpha_electrons > number_of_aos || beta_electrons > number_of_aos {
        bail!("UKS occupation exceeds the molecular AO dimension");
    }

    let memory_budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    let direct_run = uses_direct_fock(options, number_of_aos, range_separation.is_some())?;
    let direct_start = direct_run && orbital_guess.is_none();
    let packed_bytes = if direct_run {
        if direct_start { reserved_start_bytes(molecule, options, &memory_budget) } else { 0 }
    } else if use_factors { memory_budget.max_bytes()/2 } else { match options.two_electron_mode {
        DftTwoElectronMode::Exact => {
            packed_eri_bytes(number_of_aos).context("UKS packed ERI size overflow")?
                .checked_mul(if range_separation.is_some() { 2 } else { 1 }).context("UKS range-separated ERI storage overflow")?
        }
        DftTwoElectronMode::Rijk(_) => 0,
    }};
    if packed_bytes >= memory_budget.max_bytes() {
        bail!(
            "UKS packed ERIs require {} MiB but max_memory_mb is {}; increase the memory, or use \
             RI-JK or the integral-direct Fock build (direct_scf)",
            packed_bytes.div_ceil(1024 * 1024),
            options.max_memory_mb
        );
    }
    let mut timings = RksTimings::default();
    let one_electron_start = Instant::now();
    let overlap_start = Instant::now();
    let cartesian_overlap = molecule.build_overlap_matrix();
    let overlap_seconds = overlap_start.elapsed().as_secs_f64();
    let kinetic_start = Instant::now();
    let cartesian_kinetic = molecule.build_kinetic_matrix();
    let kinetic_seconds = kinetic_start.elapsed().as_secs_f64();
    let nuclear_attraction_start = Instant::now();
    let cartesian_nuclear_attraction = molecule.build_nuclear_attraction_matrix();
    let nuclear_attraction_seconds = nuclear_attraction_start.elapsed().as_secs_f64();
    let cartesian_core = &cartesian_kinetic + &cartesian_nuclear_attraction;
    let basis_transformation_start = Instant::now();
    let (overlap, mut core_hamiltonian) = if let Some(basis) = &spherical_basis {
        (
            basis.transform_operator(&cartesian_overlap)?,
            basis.transform_operator(&cartesian_core)?,
        )
    } else {
        (cartesian_overlap.clone(), cartesian_core.clone())
    };
    let embedding = crate::embedding::prepare_scf(
        molecule,
        options.basis_representation,
        &mut core_hamiltonian,
    )?;
    let basis_transformation_seconds = basis_transformation_start.elapsed().as_secs_f64();
    timings.one_electron_integral_seconds = one_electron_start.elapsed().as_secs_f64();

    let eri_start = Instant::now();
    let packed_eris = (matches!(options.two_electron_mode, DftTwoElectronMode::Exact) && !use_factors && !direct_run)
        .then(|| build_packed_eris(molecule, options, spherical_basis.is_some()))
        .transpose()?;
    let range_exchange_integrals = range_separation.map(|kernel| {
        super::super::separated_integrals::prepare(molecule, options, kernel,
            memory_budget.remaining_after(packed_bytes / 2))
    }).transpose()?;
    let ri_jk = match &options.two_electron_mode {
        DftTwoElectronMode::Rijk(_) if range_separation.is_some() => {
            anyhow::ensure!(reused_provider.is_none(), "cannot reuse a full-range provider for separated RI exchange");
            None
        }
        DftTwoElectronMode::Rijk(provider_options) => {
            Some(if let Some(provider) = reused_provider {
                provider.validate_reuse(
                    molecule,
                    options.basis_representation,
                    provider_options,
                    options.max_memory_mb,
                )?;
                provider
            } else {
                RiJkProvider::prepare_with_memory_budget(
                    molecule,
                    options.basis_representation,
                    provider_options,
                    options.max_memory_mb,
                )?
            })
        }
        DftTwoElectronMode::Exact => {
            if reused_provider.is_some() {
                bail!("cannot reuse an RI-JK provider in an exact-ERI calculation");
            }
            None
        }
    };
    if derivative_ready {
        if let Some(provider) = &ri_jk {
            provider.validate_gradient_metric()?;
        }
    }
    let direct = direct_run.then(|| DirectDftFock::prepare(molecule, options)).transpose()?;
    timings.ao_eri_build_seconds = eri_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        let eri_label = match &options.two_electron_mode {
            DftTwoElectronMode::Exact if direct_run => "Direct ERI engine setup",
            DftTwoElectronMode::Exact => "Four-center AO ERI build",
            DftTwoElectronMode::Rijk(_) => "RI-JK provider setup",
        };
        print_molecular_integral_timings(MolecularIntegralTimings {
            overlap_seconds,
            kinetic_seconds,
            nuclear_attraction_seconds,
            basis_transformation_seconds,
            eri_label,
            eri_seconds: timings.ao_eri_build_seconds,
        });
    }
    let grid_start = Instant::now();
    let grid = MolecularGrid::build(molecule, &options.grid)?;
    let response_angular_orders = grid.angular_orders.clone();
    timings.molecular_grid_seconds = grid_start.elapsed().as_secs_f64();
    let provider_bytes = ri_jk
        .as_ref()
        .map_or(Ok(0), RiJkProvider::resident_storage_bytes)?;
    let exchange_bytes = ri_jk.as_ref().map_or(Ok(0), |p| {
        p.unrestricted_exchange_workspace_bytes(if exact_exchange_fraction == 0.0 {
            [0, 0]
        } else {
            [alpha_electrons, beta_electrons]
        })
    })?;
    // Reserve simultaneously live SCF/DIIS matrices as well as the fitted domain.
    let scf_bytes = crate::integrals::ri_jk_gradient::checked_storage_bytes(&[
        &[32 + 8 * options.diis_subspace, number_of_aos, number_of_aos],
        &[rayon::current_num_threads(), 262144],
    ])?;
    let grid_bytes = grid.storage_bytes()?;
    let reserved = packed_bytes
        .checked_add(provider_bytes)
        .and_then(|n| n.checked_add(scf_bytes))
        .and_then(|n| n.checked_add(exchange_bytes))
        .and_then(|n| n.checked_add(grid_bytes))
        .ok_or_else(|| anyhow::anyhow!("UKS memory planning overflow"))?;
    if reserved >= memory_budget.max_bytes() {
        bail!(
            "UKS provider and SCF workspace exceed max_memory_mb={}",
            options.max_memory_mb
        );
    }
    let remaining = memory_budget.remaining_after(reserved);
    let nonlocal_integrator = options.nonlocal_correlation.map(|parameters| {
        anyhow::ensure!(range_separation.is_some(), "VV10 currently requires the separated ground-state adapter");
        super::super::vv10_integrator::PreparedVv10::new(molecule, options.basis_representation,
            &options.nonlocal, parameters, remaining)
    }).transpose()?;
    let nonlocal_bytes = nonlocal_integrator.as_ref().map_or(0, |v| v.reserved_bytes);
    let remaining_mb = ((remaining - nonlocal_bytes) / (1024 * 1024)).max(1);
    let xc_integrator = prepare_integrator(molecule, grid, remaining_mb)?;
    timings.ao_grid_preparation_seconds = xc_integrator.ao_preparation_seconds();
    let grid_points = xc_integrator.grid_point_count();

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize the linear algebra backend for UKS")?;
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("failed to construct the UKS Lowdin orthogonalizer")?;
    let open_shell_options = open_shell_options(options);
    let initial_start = Instant::now();
    // During dynamics the previous steps beat anything built from atoms, and
    // this is the only place that knows the new geometry's overlap. Alpha and
    // beta are extrapolated independently, which for a radical is the whole
    // point: the spin density is the part that matters and the part that
    // moves.
    let extrapolated = crate::moldyn::scf_guess::hook::predict_unrestricted(
        molecule,
        &overlap,
        &orthogonalizer,
        alpha_electrons,
        beta_electrons,
    )?;
    // Only an unseeded spin solve needs an initial degeneracy convention.
    let from_density = extrapolated.is_some() || options.initial_alpha_density.is_some();
    let orient_initial = !from_density && orbital_guess.is_none();
    let initial_projectors = !from_density
        && (orbital_guess.is_some() || options.initial_guess == RhfInitialGuess::CoreHamiltonian);
    let (mut alpha_density, mut beta_density) = if let Some(densities) = extrapolated {
        densities
    } else if let (Some(alpha), Some(beta)) = (
        options.initial_alpha_density.as_ref(),
        options.initial_beta_density.as_ref(),
    ) {
        // Supplied spin densities, as the minus-one-electron guess produces.
        // They are taken as given rather than split from a total, because the
        // difference between the two spin channels is the whole content of an
        // open-shell guess.
        let expected = (number_of_aos, number_of_aos);
        if alpha.dim() != expected || beta.dim() != expected {
            bail!(
                "the supplied UKS spin densities are {:?} and {:?} but the basis has \
                 {number_of_aos} functions; a density from another basis cannot be reused",
                alpha.dim(),
                beta.dim()
            );
        }
        (alpha.clone(), beta.clone())
    } else if let Some((ca, cb)) = orbital_guess {
        let project = |orbitals: &Array2<f64>, occupied: usize| -> Result<Array2<f64>> {
            if orbitals.nrows() != number_of_aos
                || orbitals.ncols() < occupied
                || orbitals.iter().any(|v| !v.is_finite())
            {
                bail!("UKS continuation orbitals have invalid dimensions or values");
            }
            if occupied == 0 {
                return Ok(Array2::zeros(overlap.dim()));
            }
            let c = orbitals.slice(ndarray::s![.., ..occupied]);
            let sc = linalg.matmul_views(overlap.view(), c);
            let gram = linalg.matmul_views(c.t(), sc.view());
            let inverse_sqrt = lowdin_orthogonalizer(&gram, options.overlap_eigenvalue_floor)?;
            let normalized = linalg.matmul_views(c, inverse_sqrt.view());
            Ok(linalg.matmul_views(normalized.view(), normalized.t()))
        };
        (project(ca, alpha_electrons)?, project(cb, beta_electrons)?)
    } else if options.initial_guess == RhfInitialGuess::CoreHamiltonian {
        // Fill the two spins in the actual SCF basis. Projecting a closed
        // shell of floor(N/2) Cartesian pairs into a spherical basis can
        // discard the singly occupied direction and arbitrarily split a
        // degenerate pair before the first KS diagonalization.
        let (energies, mut orbitals) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &core_hamiltonian, &orthogonalizer, 1)?;
        for occupied in [alpha_electrons, beta_electrons] {
            super::initial_frontier::orient_initial_frontier(
                &energies, &mut orbitals, &overlap, occupied,
            )?;
        }
        (
            one_spin_density(&orbitals, alpha_electrons)?,
            one_spin_density(&orbitals, beta_electrons)?,
        )
    } else if let Some(basis) = &spherical_basis {
        let cartesian_orthogonalizer =
            lowdin_orthogonalizer(&cartesian_overlap, options.overlap_eigenvalue_floor)
                .context("failed to construct the Cartesian UKS guess orthogonalizer")?;
        let (cartesian_alpha, cartesian_beta) = build_spin_resolved_initial_density(
            molecule,
            &cartesian_overlap,
            &cartesian_core,
            &cartesian_orthogonalizer,
            alpha_electrons,
            beta_electrons,
            &open_shell_options,
        )?;
        let projected_total = basis.project_initial_density(
            &(&cartesian_alpha + &cartesian_beta),
            &overlap,
            electron_count,
        )?;
        split_total_density(&projected_total, &overlap, alpha_electrons, beta_electrons)?
    } else {
        build_spin_resolved_initial_density(
            molecule,
            &overlap,
            &core_hamiltonian,
            &orthogonalizer,
            alpha_electrons,
            beta_electrons,
            &open_shell_options,
        )?
    };
    // Rank-one continuation products may have Fortran layout; coupled-spin
    // DIIS serializes standard-layout densities alongside row-major Focks.
    if !alpha_density.is_standard_layout() {
        alpha_density = alpha_density.as_standard_layout().into_owned();
    }
    if !beta_density.is_standard_layout() {
        beta_density = beta_density.as_standard_layout().into_owned();
    }
    timings.initial_guess_seconds = initial_start.elapsed().as_secs_f64() + preliminary_seconds;
    let mut previous_alpha_orbitals =
        natural_orbitals(&linalg, &alpha_density, &overlap, &orthogonalizer)?;
    let mut previous_beta_orbitals =
        natural_orbitals(&linalg, &beta_density, &overlap, &orthogonalizer)?;
    let nuclear_repulsion = nuclear_repulsion_energy(molecule)?
        + embedding
            .as_ref()
            .map_or(0.0, |field| field.nuclear_energy());
    let mut previous_total_energy = None;
    // The same scaled Gram matrix keeps CDIIS usable when residual products
    // are smaller than the linear solver's absolute pivot threshold.
    let mut accelerator = OpenShellAccelerator::with_relative_residuals(&open_shell_options);
    let mut history = Vec::with_capacity(options.max_iterations);
    // Compare only energies actually evaluated at a pair of projectors.
    // The energy of a damped density cannot rank its trial determinant.
    let mut best_determinant: Option<(f64, Array2<f64>, Array2<f64>)> = None;
    let stall_options = crate::solver::scf_stall_detector::StallDetectorOptions {
        // The plateau test scales with whatever convergence the caller asked
        // for, so the SCF's own threshold wins over any carried value.
        density_tolerance: options.density_tolerance,
        ..options.scf_stall.clone()
    };
    let mut carried_focks: Option<(Array2<f64>, Array2<f64>)> = None;

    let mut start_fit = if direct_start { prepare_rijk_start(molecule, options) } else { None };
    if options.verbosity > 0 {
        print_header(
            functional_name,
            electron_count,
            alpha_electrons,
            beta_electrons,
            number_of_aos,
            grid_points,
            xc_integrator.has_cached_ao_values(),
            options,
            &fock_build(options, direct.is_some(), start_fit.is_some(), use_factors),
        );
    }
    let scf_start = Instant::now();
    // Energy minimisation has no maximum-overlap constraint. A followed
    // determinant can be a saddle point. Moving it to a minimum would
    // silently change the target of an excited-state continuation.
    let can_minimise =
        options.scf_direct_minimisation_fallback && !options.use_open_shell_root_following;
    // Count SCF updates globally but give each fresh accelerator a local
    // index. A second minimisation is possible only after early handback.
    let mut phase_start = 0;
    let mut phase_limit = options.max_iterations;
    let mut rescues = 0usize;
    let mut handed_back = false;
    let mut minimisation_iterations = 0;
    let mut minimisation_evaluations = 0;
    let exact = ExactTwoElectron::select(packed_eris.as_ref(), direct.as_ref());
    // A direct run is driven by RI-JK iterations that carry the exact
    // correction D = F_exact - F_RI of each spin, as RKS and RHF are (see
    // `solver::fitted_correction`). While `start_fit` is present it replaces
    // the exact J/K; `exact_steps` records the exact builds made meanwhile.
    let mut orient_initial = orient_initial;
    // Builds of the RI-JK start and of the complete check at convergence.
    let mut extra_fock_builds = 0;
    let mut correction: Option<[Array2<f64>; 2]> = None;
    let mut exact_steps: Vec<UksIteration> = Vec::new();
    let mut step_densities = start_fit
        .is_some()
        .then(|| (alpha_density.clone(), beta_density.clone()));
    let mut fitted_iterations = 0;
    let drive_started = Instant::now();
    loop {
        let mut iteration = history.len() + 1;
        let local_iteration = iteration - phase_start;
        let (raw_alpha_fock, raw_beta_fock) = if let Some(focks) = carried_focks.take() {
            focks
        } else {
            // A spin-split atomic guess may be fractional. Its leading
            // natural orbitals do not necessarily reproduce its density
            // and can even include vectors in its null space. As in RKS,
            // use J and XC alone for that first RI-JK guess. Core and
            // continuation projectors can use exchange immediately. Every
            // measured iteration includes the full requested exchange.
            let bootstrap_orbitals = (rescues > 0
                || ((ri_jk.is_some() || start_fit.is_some()) && initial_projectors))
                .then_some((
                    &previous_alpha_orbitals,
                    alpha_electrons,
                    &previous_beta_orbitals,
                    beta_electrons,
                ));
            let build = build_uks_with_range_separation(
                molecule,
                &alpha_density,
                &beta_density,
                &core_hamiltonian,
                exact,
                start_fit.as_ref().or(ri_jk.as_ref()),
                xc_integrator.as_ref(),
                bootstrap_orbitals,
                // A restart from minimisation has genuine unit occupations.
                // Initial guesses can have fractional spin occupations.
                rescues > 0,
                exact_exchange_fraction,
                &mut timings,
                range_exchange_integrals.as_ref(),
                nonlocal_integrator.as_ref(),
            )?;
            (build.alpha_kohn_sham_matrix, build.beta_kohn_sham_matrix)
        };
        let alpha_error = orthonormal_commutator_error_array2(
            &linalg,
            &raw_alpha_fock,
            &alpha_density,
            &overlap,
            &orthogonalizer,
        )?;
        let beta_error = orthonormal_commutator_error_array2(
            &linalg,
            &raw_beta_fock,
            &beta_density,
            &overlap,
            &orthogonalizer,
        )?;
        // A damped step can be arbitrarily small even far from a stationary
        // point. Switch back to whole projectors near convergence and during
        // rescue verification. Recheck all tolerances on the actual output.
        let determinant = options.density_damping == 0.0
            || rescues > 0
            || (local_iteration > 1
                && vector_rms(&alpha_error) < options.orbital_gradient_tolerance
                && vector_rms(&beta_error) < options.orbital_gradient_tolerance);
        let shifted = options.level_shift > 0.0
            && vector_rms(&alpha_error).max(vector_rms(&beta_error))
                > options.level_shift_removal_threshold;
        let (mut diagonal_alpha, mut diagonal_beta) = accelerator.focks_for_diagonalization(
            local_iteration,
            &alpha_density,
            &beta_density,
            &core_hamiltonian,
            &raw_alpha_fock,
            &raw_beta_fock,
            alpha_error,
            beta_error,
            &open_shell_options,
        )?;
        if shifted {
            for (matrix, density) in
                [(&mut diagonal_alpha, &alpha_density), (&mut diagonal_beta, &beta_density)]
            {
                apply_spin_level_shift(&linalg, matrix, density, &overlap, options.level_shift);
            }
        }
        let diagonal_start = Instant::now();
        let (trial_alpha, mut raw_alpha_orbitals) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &diagonal_alpha, &orthogonalizer, 1)
                .with_context(|| {
                    format!("failed to diagonalize alpha UKS matrix at cycle {iteration}")
                })?;
        let (trial_beta, mut raw_beta_orbitals) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &diagonal_beta, &orthogonalizer, 1)
                .with_context(|| {
                    format!("failed to diagonalize beta UKS matrix at cycle {iteration}")
                })?;
        if iteration == 1 && orient_initial {
            super::initial_frontier::orient_initial_frontier(
                &trial_alpha, &mut raw_alpha_orbitals, &overlap, alpha_electrons,
            )?;
            super::initial_frontier::orient_initial_frontier(
                &trial_beta, &mut raw_beta_orbitals, &overlap, beta_electrons,
            )?;
        }
        timings.fock_diagonalization_seconds += diagonal_start.elapsed().as_secs_f64();
        let follow = open_shell_options.use_open_shell_root_following
            && (iteration > 1 || orbital_guess.is_some());
        let alpha_orbitals = if follow {
            follow_occupied_subspace_with_order(
                &previous_alpha_orbitals,
                &raw_alpha_orbitals,
                &overlap,
                alpha_electrons,
            )?.0
        } else {
            raw_alpha_orbitals
        };
        let beta_orbitals = if follow {
            follow_occupied_subspace_with_order(
                &previous_beta_orbitals,
                &raw_beta_orbitals,
                &overlap,
                beta_electrons,
            )?.0
        } else {
            raw_beta_orbitals
        };
        let alpha_roothaan = one_spin_density(&alpha_orbitals, alpha_electrons)?;
        let beta_roothaan = one_spin_density(&beta_orbitals, beta_electrons)?;
        let (new_alpha_density, new_beta_density) = if determinant {
            (alpha_roothaan, beta_roothaan)
        } else {
            (
                damp_one_spin_density(&alpha_density, &alpha_roothaan, options.density_damping)?,
                damp_one_spin_density(&beta_density, &beta_roothaan, options.density_damping)?,
            )
        };
        let mut build = build_uks_with_range_separation(
            molecule,
            &new_alpha_density,
            &new_beta_density,
            &core_hamiltonian,
            exact,
            start_fit.as_ref().or(ri_jk.as_ref()),
            xc_integrator.as_ref(),
            determinant.then_some((
                &alpha_orbitals,
                alpha_electrons,
                &beta_orbitals,
                beta_electrons,
            )),
            true,
            exact_exchange_fraction,
            &mut timings,
            range_exchange_integrals.as_ref(),
            nonlocal_integrator.as_ref(),
        )?;
        if let (Some(_), Some([alpha, beta])) = (&start_fit, &correction) {
            // Tr(P D) makes the corrected energy variational for these matrices.
            build.electronic_energy +=
                matrix_dot(&new_alpha_density, alpha)? + matrix_dot(&new_beta_density, beta)?;
            build.alpha_kohn_sham_matrix += alpha;
            build.beta_kohn_sham_matrix += beta;
        }
        let mut total_energy = build.electronic_energy + nuclear_repulsion;
        let energy_change = previous_total_energy
            .map(|previous: f64| (total_energy - previous).abs())
            .unwrap_or(f64::INFINITY);
        let density_rms = spin_density_rms(
            &alpha_density,
            &new_alpha_density,
            &beta_density,
            &new_beta_density,
        )?;
        let output_alpha_error = orthonormal_commutator_error_array2(
            &linalg,
            &build.alpha_kohn_sham_matrix,
            &new_alpha_density,
            &overlap,
            &orthogonalizer,
        )?;
        let output_beta_error = orthonormal_commutator_error_array2(
            &linalg,
            &build.beta_kohn_sham_matrix,
            &new_beta_density,
            &overlap,
            &orthogonalizer,
        )?;
        let mut spin_residuals = [
            vector_rms(&output_alpha_error),
            vector_rms(&output_beta_error),
        ];
        let commutator_rms = (0.5 * (spin_residuals[0].powi(2) + spin_residuals[1].powi(2))).sqrt();
        let record = UksIteration {
            iteration,
            total_energy,
            electronic_energy: build.electronic_energy,
            xc_energy: build.xc_energy,
            energy_change,
            density_rms,
            commutator_rms,
            spin_residuals,
            determinant,
            rescues,
            integrated_alpha_electrons: build.integrated_alpha_electrons,
            integrated_beta_electrons: build.integrated_beta_electrons,
        };
        if options.verbosity > 0 && start_fit.is_none() {
            print_iteration(&record);
        }
        history.push(record);
        let mut driven_solution = None;
        if start_fit.is_some() {
            let (energy, density, gradient) = if exact_steps.is_empty() {
                start_thresholds(options)
            } else {
                let last = exact_steps
                    .last()
                    .map_or(0.0, |last| last.spin_residuals[0].max(last.spin_residuals[1]));
                let (density, gradient) = inner_tolerances(
                    options.density_tolerance, options.orbital_gradient_tolerance, last,
                );
                (options.energy_tolerance, density, gradient)
            };
            let converged = energy_change < energy
                && density_rms < density
                && spin_residuals.iter().all(|&r| r < gradient);
            if !converged && iteration < options.max_iterations {
                carried_focks = Some((build.alpha_kohn_sham_matrix, build.beta_kohn_sham_matrix));
                previous_total_energy = Some(total_energy);
                previous_alpha_orbitals = alpha_orbitals;
                previous_beta_orbitals = beta_orbitals;
                alpha_density = new_alpha_density;
                beta_density = new_beta_density;
                continue;
            }
            fitted_iterations += iteration;
            let mut improving = converged;
            if converged {
                let exact_build = build_uks_with_range_separation(
                    molecule,
                    &new_alpha_density,
                    &new_beta_density,
                    &core_hamiltonian,
                    exact,
                    None,
                    xc_integrator.as_ref(),
                    Some((&alpha_orbitals, alpha_electrons, &beta_orbitals, beta_electrons)),
                    true,
                    exact_exchange_fraction,
                    &mut timings,
                    None,
                    nonlocal_integrator.as_ref(),
                )?;
                let residual = |matrix, density| -> Result<f64> {
                    Ok(vector_rms(&orthonormal_commutator_error_array2(
                        &linalg, matrix, density, &overlap, &orthogonalizer,
                    )?))
                };
                let residuals = [
                    residual(&exact_build.alpha_kohn_sham_matrix, &new_alpha_density)?,
                    residual(&exact_build.beta_kohn_sham_matrix, &new_beta_density)?,
                ];
                let exact_energy = exact_build.electronic_energy + nuclear_repulsion;
                let (old_alpha, old_beta) = step_densities
                    .replace((new_alpha_density.clone(), new_beta_density.clone()))
                    .context("missing densities of the previous exact step")?;
                let step = UksIteration {
                    iteration: exact_steps.len() + 1,
                    total_energy: exact_energy,
                    electronic_energy: exact_build.electronic_energy,
                    xc_energy: exact_build.xc_energy,
                    energy_change: exact_steps
                        .last()
                        .map_or(f64::INFINITY, |last| (exact_energy - last.total_energy).abs()),
                    density_rms: spin_density_rms(
                        &old_alpha, &new_alpha_density, &old_beta, &new_beta_density,
                    )?,
                    commutator_rms: (0.5 * (residuals[0].powi(2) + residuals[1].powi(2))).sqrt(),
                    spin_residuals: residuals,
                    determinant: true,
                    rescues,
                    integrated_alpha_electrons: exact_build.integrated_alpha_electrons,
                    integrated_beta_electrons: exact_build.integrated_beta_electrons,
                };
                if options.verbosity > 0 {
                    print_iteration(&step);
                }
                // The occupied-space test bounds the density change of another
                // exact update by the density tolerance; the energy is
                // quadratic in it. Exact quantities alone decide.
                if residuals.iter().all(|&r| r < options.orbital_gradient_tolerance) {
                    let check = |matrix, orbitals, electrons| {
                        verify_spin(
                            &linalg, matrix, orbitals, electrons, options.density_tolerance, false,
                        )
                    };
                    driven_solution =
                        check(&exact_build.alpha_kohn_sham_matrix, &alpha_orbitals, alpha_electrons)?
                            .zip(check(
                                &exact_build.beta_kohn_sham_matrix, &beta_orbitals, beta_electrons,
                            )?);
                }
                improving = exact_steps.len() + 1 < MAX_EXACT_STEPS
                    && exact_steps
                        .last()
                        .is_none_or(|last| step.commutator_rms <= 0.5 * last.commutator_rms);
                exact_steps.push(step);
                // The inner matrices already contain the old correction.
                let mut difference = [
                    &exact_build.alpha_kohn_sham_matrix - &build.alpha_kohn_sham_matrix,
                    &exact_build.beta_kohn_sham_matrix - &build.beta_kohn_sham_matrix,
                ];
                if let Some(old) = &correction {
                    difference[0] += &old[0];
                    difference[1] += &old[1];
                }
                correction = Some(difference);
                build = exact_build;
                total_energy = exact_energy;
                spin_residuals = residuals;
            }
            history.clear();
            if driven_solution.is_some() || !improving {
                if options.verbosity > 0 {
                    print_summary(
                        fitted_iterations, exact_steps.len(), driven_solution.is_some(), drive_started,
                    );
                }
                start_fit = None;
                extra_fock_builds += fitted_iterations;
            }
            if driven_solution.is_some() {
                history = std::mem::take(&mut exact_steps);
                iteration = history.len();
            } else {
                // Continue from the exact matrices, which equal the corrected
                // fitted ones at this density, with a fresh extrapolation.
                if start_fit.is_none() {
                    extra_fock_builds += exact_steps.len();
                }
                carried_focks = converged
                    .then_some((build.alpha_kohn_sham_matrix, build.beta_kohn_sham_matrix));
                orient_initial = false;
                accelerator = OpenShellAccelerator::with_relative_residuals(&open_shell_options);
                previous_total_energy = None;
                previous_alpha_orbitals = alpha_orbitals;
                previous_beta_orbitals = beta_orbitals;
                alpha_density = new_alpha_density;
                beta_density = new_beta_density;
                continue;
            }
        }
        let driven = driven_solution.is_some();
        // The combined RMS is useful for progress, but can dilute one
        // spin's residual. Neither a small ΔP nor a small gradient alone
        // certifies a fixed point in a nearly degenerate open shell.
        let density_converged = driven || density_rms < options.density_tolerance;
        let verified = if driven {
            driven_solution
        } else if determinant
            && energy_change < options.energy_tolerance
            && spin_residuals.iter().all(|&r| r < options.orbital_gradient_tolerance)
        {
            let start = Instant::now();
            // The occupation of a followed state can be inverted. Accept it
            // by overlap once ΔP passes. Until then use the Aufbau projector
            // check only to decide whether to try a plain confirmation step.
            // A block rotation alone gives no estimate of the next ΔP.
            let preserve_occupation = options.use_open_shell_root_following && density_converged;
            let alpha = verify_spin(
                &linalg,
                &build.alpha_kohn_sham_matrix,
                &alpha_orbitals,
                alpha_electrons,
                options.density_tolerance,
                preserve_occupation,
            )?;
            let beta = verify_spin(
                &linalg,
                &build.beta_kohn_sham_matrix,
                &beta_orbitals,
                beta_electrons,
                options.density_tolerance,
                preserve_occupation,
            )?;
            timings.fock_diagonalization_seconds += start.elapsed().as_secs_f64();
            alpha.zip(beta)
        } else {
            None
        };
        // CDIIS can jump between nearly equivalent orientations of a
        // radical even when each orientation separately solves the KS
        // equations. If only ΔP failed, start the next update from the
        // physical matrices. Its measured ΔP must still pass.
        let confirm_density = verified.is_some() && !density_converged;
        let mut verified = verified.filter(|_| density_converged);
        // Replace the accumulated increments of a direct run by one complete
        // build at the converged densities, and repeat the energy, commutator
        // and occupation tests on it. If it fails, the SCF goes on from the
        // complete matrices.
        if let Some(provider) = direct
            .as_ref()
            .filter(|d| verified.is_some() && !driven && d.last_was_incremental())
        {
            provider.force_complete_build();
            extra_fock_builds += 1;
            build = build_uks_with_range_separation(
                molecule,
                &new_alpha_density,
                &new_beta_density,
                &core_hamiltonian,
                exact,
                None,
                xc_integrator.as_ref(),
                Some((&alpha_orbitals, alpha_electrons, &beta_orbitals, beta_electrons)),
                true,
                exact_exchange_fraction,
                &mut timings,
                None,
                nonlocal_integrator.as_ref(),
            )?;
            let shift = build.electronic_energy + nuclear_repulsion - total_energy;
            total_energy += shift;
            for (residual, matrix, density) in [
                (0, &build.alpha_kohn_sham_matrix, &new_alpha_density),
                (1, &build.beta_kohn_sham_matrix, &new_beta_density),
            ] {
                spin_residuals[residual] = vector_rms(&orthonormal_commutator_error_array2(
                    &linalg, matrix, density, &overlap, &orthogonalizer,
                )?);
            }
            verified = if shift.abs() <= options.energy_tolerance
                && spin_residuals.iter().all(|&r| r < options.orbital_gradient_tolerance)
            {
                let check = |matrix, orbitals, electrons| {
                    verify_spin(
                        &linalg, matrix, orbitals, electrons, options.density_tolerance,
                        options.use_open_shell_root_following,
                    )
                };
                check(&build.alpha_kohn_sham_matrix, &alpha_orbitals, alpha_electrons)?
                    .zip(check(&build.beta_kohn_sham_matrix, &beta_orbitals, beta_electrons)?)
            } else {
                None
            };
            if let Some(last) = history.last_mut() {
                last.total_energy = total_energy;
                last.electronic_energy = build.electronic_energy;
                last.spin_residuals = spin_residuals;
                last.commutator_rms =
                    (0.5 * (spin_residuals[0].powi(2) + spin_residuals[1].powi(2))).sqrt();
            }
            if options.verbosity > 0 {
                provider.print_check(shift, verified.is_some());
            }
            if verified.is_none() {
                provider.reject_check();
                accelerator = OpenShellAccelerator::with_relative_residuals(&open_shell_options);
            }
        }
        if let Some(((alpha_energies, alpha_orbitals), (beta_energies, beta_orbitals))) = verified {
            timings.scf_seconds = scf_start.elapsed().as_secs_f64();
            if let (Some(provider), true) = (&direct, options.verbosity > 0) {
                provider.print_counts();
            }
            let density = &new_alpha_density + &new_beta_density;
            let (coulomb_matrix, coulomb_energy) = if let (Some(matrix), Some(energy)) =
                (build.coulomb_matrix, build.coulomb_energy)
            {
                (matrix, energy)
            } else {
                let coulomb_start = Instant::now();
                let coulomb = exact
                    .context("final exact UKS Coulomb build requires four-centre integrals")?
                    .coulomb(&density)?;
                timings.coulomb_build_seconds += coulomb_start.elapsed().as_secs_f64();
                (coulomb.matrix, coulomb.energy)
            };
            let exact_exchange_energy = build.two_electron_energy - coulomb_energy;
            let final_electronic_energy = build.electronic_energy;
            let final_total_energy = total_energy;
            let final_alpha_kohn_sham_matrix = build.alpha_kohn_sham_matrix;
            let final_beta_kohn_sham_matrix = build.beta_kohn_sham_matrix;
            timings.total_seconds = calculation_start.elapsed().as_secs_f64() + preliminary_seconds;
            let spin_squared = spin_squared(
                &alpha_orbitals,
                alpha_electrons,
                &beta_orbitals,
                beta_electrons,
                &overlap,
            )?;
            let mut result = UksResult {
                range_separation,
                gradient_reference: super::gradient_reference::UksGradientReference::new(
                    molecule,
                    options,
                    exact_exchange_fraction,
                    range_separation,
                    spin_residuals,
                    response_angular_orders,
                    xc_integrator.response_identity(),
                    nonlocal_integrator.as_ref(),
                ),
                embedding,
                basis_representation: options.basis_representation,
                converged: true,
                total_energy: final_total_energy,
                electronic_energy: final_electronic_energy,
                nuclear_repulsion_energy: nuclear_repulsion,
                coulomb_energy,
                exact_exchange_fraction,
                exact_exchange_energy,
                xc_energy: build.xc_energy,
                nonlocal_correlation_energy: build.nonlocal_correlation_energy,
                molecular_corrections: MolecularCorrectionResult::default(),
                alpha_electrons,
                beta_electrons,
                alpha_orbital_energies: alpha_energies,
                beta_orbital_energies: beta_energies,
                alpha_molecular_orbitals: alpha_orbitals,
                beta_molecular_orbitals: beta_orbitals,
                alpha_density: new_alpha_density,
                beta_density: new_beta_density,
                density,
                core_hamiltonian,
                overlap,
                coulomb_matrix,
                alpha_xc_matrix: build.alpha_xc_matrix,
                beta_xc_matrix: build.beta_xc_matrix,
                alpha_kohn_sham_matrix: final_alpha_kohn_sham_matrix,
                beta_kohn_sham_matrix: final_beta_kohn_sham_matrix,
                spin_squared,
                target_spin_squared: 0.25
                    * (molecule.multi - 1) as f64
                    * (molecule.multi + 1) as f64,
                iterations: iteration,
                minimisation_iterations,
                minimisation_evaluations,
                // One bootstrap per SCF phase, one build per update and
                // one per minimiser evaluation, including rejected trials.
                fock_builds: iteration + 1 + rescues + minimisation_evaluations + extra_fock_builds,
                grid_points,
                integrated_alpha_electrons: build.integrated_alpha_electrons,
                integrated_beta_electrons: build.integrated_beta_electrons,
                packed_ao_electron_repulsion_integrals: packed_eris,
                timings,
                preliminary_scf,
                history,
            };
            let correction =
                evaluate_molecular_corrections(molecule, &options.molecular_corrections)?;
            result.total_energy += correction.energy;
            result.timings.molecular_correction_seconds = correction.seconds;
            result.timings.total_seconds += correction.seconds;
            result.molecular_corrections = correction;
            molecule.energy = result.total_energy;
            if options.verbosity > 0 {
                print_result(&result);
            }
            let grid = xc_integrator.into_grid();
            let mut prepared = PreparedUksGradient {
                provider: ri_jk,
                grid,
            };
            if derivative_ready {
                if let Some(provider) = &mut prepared.provider {
                    provider.reserve_gradient_memory(prepared.grid.storage_bytes()?)?;
                }
            }
            record_for_dynamics(molecule, &result);
            return Ok((result, prepared));
        }
        if can_minimise
            && (rescues == 0 || handed_back)
            && determinant
            && total_energy.is_finite()
            && best_determinant
                .as_ref()
                .is_none_or(|(energy, _, _)| total_energy < *energy)
        {
            // Stored in standard layout: these come back as restart orbitals and
            // the energy accumulators index their densities as flat slices.
            best_determinant = Some((
                total_energy,
                alpha_orbitals.as_standard_layout().into_owned(),
                beta_orbitals.as_standard_layout().into_owned(),
            ));
        }
        // Ask whether this SCF is still worth continuing. Reading only the
        // history that was going to be recorded anyway, so an armed detector
        // costs no Fock builds and no linear algebra.
        let stall = if confirm_density {
            accelerator = OpenShellAccelerator::with_relative_residuals(&open_shell_options);
            None
        } else if can_minimise && rescues == 0 {
            let progress: Vec<crate::solver::scf_stall_detector::ScfProgress> = history
                .iter()
                .map(|step| crate::solver::scf_stall_detector::ScfProgress {
                    total_energy: step.total_energy,
                    density_rms: step.density_rms,
                    commutator_rms: step.commutator_rms,
                })
                .collect();
            crate::solver::scf_stall_detector::detect(&progress, &stall_options)
        } else {
            None
        };
        if local_iteration < phase_limit && stall.is_none() {
            carried_focks = Some((build.alpha_kohn_sham_matrix, build.beta_kohn_sham_matrix));
            previous_alpha_orbitals = alpha_orbitals;
            previous_beta_orbitals = beta_orbitals;
            alpha_density = new_alpha_density;
            beta_density = new_beta_density;
            previous_total_energy = Some(total_energy);
            continue;
        }
        let failure = match stall {
            Some(verdict) => format!(
                "UKS stalled at iteration {} ({}): {}",
                verdict.iteration, verdict.trigger, verdict.evidence
            ),
            None => format!(
                "UKS did not converge in {iteration} iterations ({rescues} rescues): last delta E={energy_change:.6e}, RMS delta P={density_rms:.6e}, RMS commutators alpha={:.6e}, beta={:.6e} Eh",
                spin_residuals[0], spin_residuals[1]
            ),
        };
        if options.use_open_shell_root_following && options.scf_direct_minimisation_fallback {
            bail!("{failure}. Unconstrained minimisation cannot preserve a followed UKS occupation");
        }
        if !can_minimise || (rescues > 0 && !handed_back) {
            bail!("{failure}");
        }
        if options.verbosity > 0 {
            print_fallback_banner(&failure, 2);
        }
        // Line searches compare tiny energy differences: no increments there.
        if let Some(provider) = &direct {
            provider.require_complete_builds();
        }
        // Release all pre-rescue vectors before allocating the L-BFGS
        // history. A restart is a fresh coupled spin extrapolation.
        drop(accelerator);
        drop(build);
        let (seed_alpha, seed_beta) = if let Some((energy, alpha, beta)) = best_determinant.take() {
            if options.verbosity > 0 {
                println!("   Starting from the lowest determinant seen, E = {energy:.12} Eh");
            }
            (alpha, beta)
        } else {
            // Every update was mixed. The first minimiser evaluation
            // supplies the energy of the last undamped trial orbitals.
            (alpha_orbitals, beta_orbitals)
        };
        let orbital_count = seed_alpha.ncols();
        let occupations =
            unrestricted_occupations(orbital_count, alpha_electrons, beta_electrons);
        let spin_density = |channel: &Array2<f64>, occupied: usize| {
            let block = channel.slice(ndarray::s![.., ..occupied]).to_owned();
            block.dot(&block.t())
        };

        let mut evaluate = |coefficients: &[Array2<f64>]| -> Result<(f64, Vec<Array2<f64>>)> {
            let alpha = spin_density(&coefficients[0], alpha_electrons);
            let beta = spin_density(&coefficients[1], beta_electrons);
            let trial = build_uks_with_range_separation(
                molecule,
                &alpha,
                &beta,
                &core_hamiltonian,
                exact,
                start_fit.as_ref().or(ri_jk.as_ref()),
                xc_integrator.as_ref(),
                Some((&coefficients[0], alpha_electrons, &coefficients[1], beta_electrons)),
                true,
                exact_exchange_fraction,
                &mut timings,
                range_exchange_integrals.as_ref(),
                nonlocal_integrator.as_ref(),
            )?;
            Ok((
                trial.electronic_energy + nuclear_repulsion,
                vec![trial.alpha_kohn_sham_matrix, trial.beta_kohn_sham_matrix],
            ))
        };

        let settings = DirectMinimisationOptions {
            verbosity: options.verbosity,
            handback_threshold: if rescues == 0 { RESCUE_HANDBACK } else { None },
            ..DirectMinimisationOptions::default()
        };
        let solution = minimise_over_orbital_rotations(
            vec![seed_alpha, seed_beta],
            &occupations,
            &settings,
            &mut evaluate,
        )?;
        minimisation_iterations += solution.iterations;
        minimisation_evaluations += solution.energy_evaluations;
        if !solution.converged {
            bail!(
                "{failure}; direct minimisation also failed: largest orbital gradient {:.3e} after \
                 {} iterations and {} energy evaluations",
                solution.gradient_norm,
                solution.iterations,
                solution.energy_evaluations
            );
        }
        if options.verbosity > 0 {
            print_fallback_outcome(
                solution.energy,
                solution.gradient_norm,
                solution.iterations,
                solution.energy_evaluations,
                solution.handed_back,
            );
        }

        // A minimiser exit (including its line-search resolution limit)
        // is only a seed. Use the remaining rescue iterations for the
        // physical check. A very short primary limit cannot also bound
        // the refinement of a nearly degenerate open-shell projector.
        phase_limit = settings.max_iterations.saturating_sub(solution.iterations);
        if phase_limit < 2 {
            bail!("{failure}. Insufficient rescue iterations left to verify UKS");
        }
        phase_start = iteration;
        alpha_density = one_spin_density(&solution.orbitals[0], alpha_electrons)?;
        beta_density = one_spin_density(&solution.orbitals[1], beta_electrons)?;
        previous_alpha_orbitals = solution.orbitals[0].clone();
        previous_beta_orbitals = solution.orbitals[1].clone();
        previous_total_energy = None;
        accelerator = OpenShellAccelerator::with_relative_residuals(&open_shell_options);
        rescues += 1;
        handed_back = solution.handed_back;
        if options.verbosity > 0 {
            println!("   Verifying both spin channels with fresh UKS iterations");
        }
    }
}

/// Return spin orbital energies in Eh and S-orthonormal coefficients from
/// the rebuilt physical KS matrix. A single-spin projector has occupation 1.
/// The shared Aufbau test measures twice that density, so its RMS tolerance
/// is doubled here. Explicit maximum-overlap following permits an inverted
/// occupation. In that case rotate within each occupation block only.
/// Neither operation changes the verified density or total energy.
fn verify_spin(
    linalg: &LinAlg,
    matrix: &Array2<f64>,
    orbitals: &Array2<f64>,
    occupied: usize,
    density_tolerance: f64,
    preserve_occupation: bool,
) -> Result<Option<(Vec<f64>, Array2<f64>)>> {
    if preserve_occupation {
        crate::solver::direct_minimisation::canonicalise(orbitals, matrix, occupied).map(Some)
    } else {
        physical_orbitals(linalg, matrix, orbitals, occupied, 2.0 * density_tolerance)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_uks(
    _molecule: &Molecule,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    exact: Option<ExactTwoElectron<'_>>,
    ri_jk: Option<&RiJkProvider>,
    xc_integrator: &dyn SpinXcDriver,
    orbital_factorization: Option<(&Array2<f64>, usize, &Array2<f64>, usize)>,
    xc_orbitals_match_density: bool,
    exact_exchange_fraction: f64,
    timings: &mut RksTimings,
) -> Result<UksBuild> {
    build_uks_with_range_separation(_molecule, alpha_density, beta_density, core_hamiltonian,
        exact, ri_jk, xc_integrator, orbital_factorization, xc_orbitals_match_density,
        exact_exchange_fraction, timings, None, None)
}

/// Evaluate the spin Fock matrices and energy at one density. A separated
/// exchange tensor already contains the functional's SR/LR weights. Each
/// one-spin exchange contributes -K_sigma to F_sigma and -Tr(P_sigma K_sigma)/2
/// to the energy; there is no restricted factor of one half in F_sigma.
pub(crate) fn build_uks_with_range_separation(
    _molecule: &Molecule,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    exact: Option<ExactTwoElectron<'_>>,
    ri_jk: Option<&RiJkProvider>,
    xc_integrator: &dyn SpinXcDriver,
    orbital_factorization: Option<(&Array2<f64>, usize, &Array2<f64>, usize)>,
    xc_orbitals_match_density: bool,
    exact_exchange_fraction: f64,
    timings: &mut RksTimings,
    range_exchange_integrals: Option<&super::super::separated_integrals::SeparatedIntegrals>,
    nonlocal_integrator: Option<&super::super::vv10_integrator::PreparedVv10>,
) -> Result<UksBuild> {
    let total_density = alpha_density + beta_density;
    let mut xc = if let Some((alpha_orbitals, alpha_occupied, beta_orbitals, beta_occupied)) =
        orbital_factorization.filter(|_| xc_orbitals_match_density)
    {
        xc_integrator.integrate_with_orbitals(
            alpha_density,
            beta_density,
            alpha_orbitals,
            alpha_occupied,
            beta_orbitals,
            beta_occupied,
        )?
    } else {
        xc_integrator.integrate(alpha_density, beta_density)?
    };
    let nonlocal_correlation_energy = if let Some(nlc) = nonlocal_integrator {
        let start = Instant::now();
        let (energy, potential) = nlc.integrate(&total_density)?;
        xc.xc_energy += energy; xc.alpha_xc_matrix += &potential; xc.beta_xc_matrix += &potential;
        timings.functional_seconds += start.elapsed().as_secs_f64();
        energy
    } else {0.0};
    timings.ao_evaluation_seconds += xc.timings.ao_evaluation_seconds;
    timings.density_integration_seconds += xc.timings.density_seconds;
    timings.functional_seconds += xc.timings.functional_seconds;
    timings.xc_matrix_seconds += xc.timings.xc_matrix_seconds;
    timings.fused_xc_seconds += xc.timings.fused_xc_seconds;
    timings.tau_matrix_seconds += xc.timings.tau_matrix_seconds;
    let (
        alpha_two_electron_matrix,
        beta_two_electron_matrix,
        two_electron_energy,
        coulomb_matrix,
        coulomb_energy,
    ) = if let Some(exchange) = range_exchange_integrals {
        let start = Instant::now();
        let coulomb = exchange.coulomb(&total_density, exact.and_then(ExactTwoElectron::stored))?;
        let ka = exchange.exchange(alpha_density,orbital_factorization.filter(|_|xc_orbitals_match_density).map(|(a,na,_,_)|(a,na,1.0)))?;
        let kb = exchange.exchange(beta_density,orbital_factorization.filter(|_|xc_orbitals_match_density).map(|(_,_,b,nb)|(b,nb,1.0)))?;
        let alpha_matrix = &coulomb.matrix - &ka;
        let beta_matrix = &coulomb.matrix - &kb;
        let energy = coulomb.energy - 0.5 * (matrix_dot(alpha_density, &ka)? + matrix_dot(beta_density, &kb)?);
        timings.exact_exchange_build_seconds += start.elapsed().as_secs_f64();
        (alpha_matrix, beta_matrix, energy, Some(coulomb.matrix), Some(coulomb.energy))
    } else if let Some(provider) = ri_jk {
        // Without orbitals the build has no exact exchange: UKS uses this for
        // the first cycle from a guess density.
        let build_start = Instant::now();
        let build = match orbital_factorization {
            Some((alpha_orbitals, alpha_occupied, beta_orbitals, beta_occupied)) => {
                let alpha_columns = (0..alpha_occupied).collect::<Vec<_>>();
                let beta_columns = (0..beta_occupied).collect::<Vec<_>>();
                provider.build_unrestricted(
                    alpha_density,
                    beta_density,
                    alpha_orbitals,
                    beta_orbitals,
                    &alpha_columns,
                    &beta_columns,
                    exact_exchange_fraction,
                )?
            }
            None => provider.build_unrestricted(
                alpha_density,
                beta_density,
                alpha_density,
                beta_density,
                &[],
                &[],
                0.0,
            )?,
        };
        if exact_exchange_fraction > 0.0 && orbital_factorization.is_some() {
            timings.exact_exchange_build_seconds += build_start.elapsed().as_secs_f64();
        } else {
            timings.coulomb_build_seconds += build_start.elapsed().as_secs_f64();
        }
        (
            build.alpha_matrix,
            build.beta_matrix,
            build.two_electron_energy,
            Some(build.coulomb_matrix),
            Some(build.coulomb_energy),
        )
    } else if exact_exchange_fraction > 0.0 {
        let exact_exchange_start = Instant::now();
        let (alpha_matrix, beta_matrix) = exact
            .context("exact hybrid UKS build requires four-centre integrals")?
            .unrestricted(alpha_density, beta_density, exact_exchange_fraction)?;
        timings.exact_exchange_build_seconds += exact_exchange_start.elapsed().as_secs_f64();
        let energy = 0.5
            * (matrix_dot(alpha_density, &alpha_matrix)? + matrix_dot(beta_density, &beta_matrix)?);
        (alpha_matrix, beta_matrix, energy, None, None)
    } else {
        let coulomb_start = Instant::now();
        let coulomb = exact
            .context("exact UKS Coulomb build requires four-centre integrals")?
            .scf_coulomb(&total_density)?;
        timings.coulomb_build_seconds += coulomb_start.elapsed().as_secs_f64();
        let matrix = coulomb.matrix;
        let energy = coulomb.energy;
        (
            matrix.clone(),
            matrix.clone(),
            energy,
            Some(matrix),
            Some(energy),
        )
    };
    let alpha_kohn_sham_matrix =
        core_hamiltonian + &alpha_two_electron_matrix + &xc.alpha_xc_matrix;
    let beta_kohn_sham_matrix = core_hamiltonian + &beta_two_electron_matrix + &xc.beta_xc_matrix;
    let electronic_energy =
        matrix_dot(&total_density, core_hamiltonian)? + two_electron_energy + xc.xc_energy;
    Ok(UksBuild {
        nonlocal_correlation_energy,
        coulomb_matrix,
        alpha_xc_matrix: xc.alpha_xc_matrix,
        beta_xc_matrix: xc.beta_xc_matrix,
        alpha_kohn_sham_matrix,
        beta_kohn_sham_matrix,
        coulomb_energy,
        two_electron_energy,
        xc_energy: xc.xc_energy,
        electronic_energy,
        integrated_alpha_electrons: xc.integrated_alpha_electrons,
        integrated_beta_electrons: xc.integrated_beta_electrons,
    })
}

pub(crate) fn open_shell_options(options: &RksOptions) -> RhfOptions {
    RhfOptions {
        max_memory_mb: options.max_memory_mb,
        basis_representation: options.basis_representation,
        eri_algorithm: options.eri_algorithm,
        eri_screening_tolerance: options.eri_screening_tolerance,
        eri_shell_screening: options.eri_shell_screening,
        max_iterations: options.max_iterations,
        energy_tolerance: options.energy_tolerance,
        density_tolerance: options.density_tolerance,
        orbital_gradient_tolerance: options.orbital_gradient_tolerance,
        initial_guess: options.initial_guess,
        initial_guess_minimal_basis: options.initial_guess_minimal_basis.clone(),
        use_diis: options.use_diis,
        scf_accelerator: options.scf_accelerator,
        diis_start_iteration: options.diis_start_iteration,
        diis_subspace: options.diis_subspace,
        diis_damping: options.diis_damping,
        density_damping: options.density_damping,
        level_shift: options.level_shift,
        level_shift_removal_threshold: options.level_shift_removal_threshold,
        use_open_shell_root_following: options.use_open_shell_root_following,
        // HF EDIIS assumes a quadratic energy. Semilocal DFT is nonlinear in
        // the density, so UKS starts with ADIIS and ends with CDIIS instead.
        use_adaptive_energy_diis: false,
        broyden_beta: options.broyden_beta,
        diis_watchdog_cycles: options.diis_watchdog_cycles,
        overlap_eigenvalue_floor: options.overlap_eigenvalue_floor,
        verbosity: options.verbosity,
        ..RhfOptions::default()
    }
}

pub(crate) fn matrix_dot(left: &Array2<f64>, right: &Array2<f64>) -> Result<f64> {
    if left.dim() != right.dim() {
        bail!("UKS matrix dimensions do not match");
    }
    Ok(left.iter().zip(right).map(|(&a, &b)| a * b).sum())
}

pub(crate) fn nuclear_repulsion_energy(molecule: &Molecule) -> Result<f64> {
    let mut energy = 0.0;
    for first in 0..molecule.atom.len() {
        for second in 0..first {
            let distance_squared = (0..3)
                .map(|axis| {
                    (molecule.atom[first].coord[axis] - molecule.atom[second].coord[axis]).powi(2)
                })
                .sum::<f64>();
            if distance_squared <= f64::EPSILON {
                bail!("UKS nuclear repulsion is undefined for coincident atoms");
            }
            energy += molecule.atom[first].effective_nuclear_charge() as f64 * molecule.atom[second].effective_nuclear_charge() as f64
                / distance_squared.sqrt();
        }
    }
    Ok(energy)
}

#[allow(clippy::too_many_arguments)]
fn print_header(
    functional: &str,
    electrons: usize,
    alpha: usize,
    beta: usize,
    aos: usize,
    grid_points: usize,
    cached: bool,
    options: &RksOptions,
    fock_build: &FockBuild<'_>,
) {
    print_major_section(&format!(
        "UKS {functional} self-consistent-field calculation"
    ));
    println!("Functional:                 {functional}");
    println!("Electrons (alpha/beta):     {electrons} ({alpha}/{beta})");
    println!("Atomic orbitals:            {aos}");
    println!("Alpha/beta Fock dimensions: {aos} x {aos} each");
    fock_build.print();
    println!(
        "Angular pruning:            {}",
        options.grid.pruning.description()
    );
    println!("Molecular grid points:      {grid_points}");
    // Naming the constructed guess when supplied densities overrode it would
    // be a report of something that did not happen.
    if options.initial_alpha_density.is_some() && options.initial_beta_density.is_some() {
        println!(
            "Initial guess:              projected minus-1-electron orbitals ({})",
            options.minus_one_electron_guess_basis
        );
    } else {
        println!(
            "Initial guess:              spin-resolved {}",
            options.initial_guess.name()
        );
    }
    println!("Fermi smearing:             disabled (integer occupations)");
    println!(
        "AO values cached:           {}",
        if cached { "yes" } else { "no" }
    );
    println!(
        "Energy/density tolerances:  {:.3e} / {:.3e}",
        options.energy_tolerance, options.density_tolerance
    );
    println!("Spin orbital tolerance:     {:.3e} Eh (each spin)", options.orbital_gradient_tolerance);
    println!("---------------------------------------------------------------------------------------------------------------");
    println!(" Iter     Total Energy (Eh)      Delta E (Eh)       RMS Delta P      RMS Commutator       Grid Nalpha/Nbeta");
    println!("---------------------------------------------------------------------------------------------------------------");
}

fn print_iteration(iteration: &UksIteration) {
    let energy_change = if iteration.energy_change.is_finite() {
        format!("{:.6e}", iteration.energy_change)
    } else {
        "-".to_string()
    };
    println!(
        "{:5}  {:20.12}  {:>16}  {:16.6e}  {:18.6e}  {:9.5}/{:9.5}",
        iteration.iteration,
        iteration.total_energy,
        energy_change,
        iteration.density_rms,
        iteration.commutator_rms,
        iteration.integrated_alpha_electrons,
        iteration.integrated_beta_electrons,
    );
}

fn print_result(result: &UksResult) {
    let scf_energy = result.electronic_energy + result.nuclear_repulsion_energy;
    println!("---------------------------------------------------------------------------------------------------------------");
    print_scf_converged_banner("UKS", result.iterations);
    if let Some(step) = result.history.last() {
        println!("UKS Fock builds:          {}", result.fock_builds);
        if step.rescues > 0 {
            println!(
                "Direct minimisation:      {} rescues, {} iterations, {} evaluations",
                step.rescues, result.minimisation_iterations, result.minimisation_evaluations
            );
        }
    }
    println!(
        "Electronic energy:        {:>18.10} Hartree",
        result.electronic_energy
    );
    println!(
        "Nuclear repulsion:        {:>18.10} Hartree",
        result.nuclear_repulsion_energy
    );
    println!(
        "Coulomb energy:           {:>18.10} Hartree",
        result.coulomb_energy
    );
    if let Some(crate::integrals::range_separated::CoulombKernel::Separated { omega, short_range, long_range }) = result.range_separation {
        println!("Range-separated exchange: omega={omega:.8} bohr^-1, SR={:.3}%, LR={:.3}%", 100.0*short_range,100.0*long_range);
        println!("Exact exchange (SR+LR):   {:>18.10} Hartree", result.exact_exchange_energy);
    } else if result.exact_exchange_fraction > 0.0 {
        println!(
            "Exact exchange ({:5.1}%): {:>18.10} Hartree",
            100.0 * result.exact_exchange_fraction,
            result.exact_exchange_energy
        );
    }
    println!(
        "Exchange-correlation:     {:>18.10} Hartree",
        result.xc_energy
    );
    if result.nonlocal_correlation_energy != 0.0 {
        println!("VV10 nonlocal (in XC):    {:>18.10} Hartree", result.nonlocal_correlation_energy);
    }
    if result.molecular_corrections.chg_enabled {
        println!("CHG dispersion (wB97X-D): {:>18.10} Hartree",result.molecular_corrections.chg_energy);
    }
    if result.molecular_corrections.d3_enabled {
        println!(
            "D3 dispersion:          {:>18.10} Hartree",
            result.molecular_corrections.d3_energy
        );
    }
    if result.molecular_corrections.d4_enabled {
        println!(
            "D4 dispersion:          {:>18.10} Hartree",
            result.molecular_corrections.d4_energy
        );
    }
    if result.molecular_corrections.gcp_enabled {
        // See the matching note in `rks/output.rs`: this module supplies the
        // gCP term and/or the SRB short-range basis correction, so the label
        // names both rather than mislabeling a pure-SRB number as gCP.
        println!(
            "gCP/SRB correction:     {:>18.10} Hartree",
            result.molecular_corrections.gcp_energy
        );
    }
    println!("SCF energy:               {:>18.10} Hartree", scf_energy);
    println!("------------------------------------------------------");
    println!(
        "Total energy (all terms): {:>18.10} Hartree",
        result.total_energy
    );
    println!("======================================================");
    println!();
    println!("Spin diagnostics");
    println!("Actual <S^2>:             {:>18.10}", result.spin_squared);
    println!(
        "Alpha orbital gradient RMS: {:.6e}",
        result.gradient_reference.spin_residuals[0]
    );
    println!(
        "Beta orbital gradient RMS: {:.6e}",
        result.gradient_reference.spin_residuals[1]
    );
    println!(
        "Optimal <S^2>:            {:>18.10}",
        result.target_spin_squared
    );
    println!(
        "Difference:               {:>+18.10}",
        result.spin_squared - result.target_spin_squared
    );
    let t = &result.timings;
    if let Some(p) = &result.preliminary_scf {
        println!("Preliminary SCF iterations: {}", p.iterations);
        println!("Preliminary grid points: {}", p.grid_points);
        println!("Preliminary SCF total: {:.6} s", p.total_seconds);
        println!("Preliminary SCF iterations time: {:.6} s", p.scf_seconds);
        println!("Preliminary SCF XC: {:.6} s", p.xc_seconds);
        println!("Preliminary SCF J/K: {:.6} s", p.jk_seconds);
    }
    if t.fused_xc_seconds > 0.0 {
        println!("Fused XC integration: {:.6} s", t.fused_xc_seconds);
    }
    for (label, seconds) in [
        ("One-electron integrals", t.one_electron_integral_seconds),
        ("AO ERI build", t.ao_eri_build_seconds),
        ("Molecular grid", t.molecular_grid_seconds),
        ("AO grid preparation", t.ao_grid_preparation_seconds),
        ("Initial guess", t.initial_guess_seconds),
        ("Coulomb construction", t.coulomb_build_seconds),
        ("Hybrid J/K construction", t.exact_exchange_build_seconds),
        ("AO evaluation on grid", t.ao_evaluation_seconds),
        ("Density integration", t.density_integration_seconds),
        ("Functional evaluation", t.functional_seconds),
        ("XC matrix construction", t.xc_matrix_seconds),
        ("Tau matrix construction", t.tau_matrix_seconds),
        ("Fock diagonalization", t.fock_diagonalization_seconds),
        ("Complete SCF phase", t.scf_seconds),
        ("Whole UKS", t.total_seconds),
    ] {
        println!("{label}: {seconds:.6} s");
    }
    println!();
}

impl Molecule {
    pub fn density_functional_unrestricted(&mut self, options: &RksOptions) -> Result<UksResult> {
        unrestricted_kohn_sham_lda(self, options)
    }

    pub fn density_functional_unrestricted_gga<F: GgaFunctional + 'static>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
    ) -> Result<UksResult> {
        unrestricted_kohn_sham_gga(self, options, functional, functional_name)
    }

    pub fn density_functional_unrestricted_hybrid_gga<F: GgaFunctional + 'static>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
        exact_exchange_fraction: f64,
    ) -> Result<UksResult> {
        unrestricted_kohn_sham_hybrid_gga(
            self,
            options,
            functional,
            functional_name,
            exact_exchange_fraction,
        )
    }

    pub fn density_functional_unrestricted_mgga<F: MggaFunctional + 'static>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
    ) -> Result<UksResult> {
        unrestricted_kohn_sham_mgga(self, options, functional, functional_name)
    }

    pub fn density_functional_unrestricted_hybrid_mgga<F: MggaFunctional + 'static>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
        exact_exchange_fraction: f64,
    ) -> Result<UksResult> {
        unrestricted_kohn_sham_hybrid_mgga(
            self,
            options,
            functional,
            functional_name,
            exact_exchange_fraction,
        )
    }

    /// Run spin-unrestricted SCF with complete LibXC or named functional
    /// recipes. Separated exchange contracts each spin density independently;
    /// VV10 uses the total density and adds the same potential to both spins.
    /// A named dispersion suffix selects its matching correction exactly once.
    #[cfg(feature = "libxc")]
    pub fn density_functional_unrestricted_libxc(
        &mut self,
        options: &RksOptions,
        spec: &str,
    ) -> Result<UksResult> {
        use super::super::functionals::{
            libxc_semilocal_family, LibxcAssembledGga, LibxcAssembledHybridMgga, LibxcAssembledLda,
            LibxcAssembledMgga, LibxcHybridGga, LibxcSemilocalFamily,
        };
        let recipe = options.functional_display_name.as_deref()
            .and_then(super::super::range_separated_methods::resolve)
            .or_else(|| super::super::range_separated_methods::resolve(spec));
        let mut configured = options.clone();
        let spec = if let Some(method) = recipe {
            method.configure(&mut configured)?;
            method.libxc
        } else {spec};
        let options = &configured;
        match libxc_semilocal_family(spec)? {
            LibxcSemilocalFamily::Lda => {
                let functional = LibxcAssembledLda::parse(spec)?;
                let name = options.display_functional_name(functional.name());
                unrestricted_kohn_sham_lda_with_functional(self, options, functional, name)
            }
            LibxcSemilocalFamily::Gga => {
                let functional = LibxcAssembledGga::parse(spec)?;
                let name = options.display_functional_name(functional.name());
                unrestricted_kohn_sham_gga(self, options, functional, name)
            }
            LibxcSemilocalFamily::HybridGga => {
                let functional = LibxcHybridGga::new_for_scf(spec)?;
                let mut configured = options.clone();
                configured.nonlocal_correlation = if options.nonlocal.enabled {functional.vv10_parameters()?} else {None};
                let options = &configured;
                if let Some(kernel) = functional.range_separation() {
                    let name = options.display_functional_name(functional.name());
                    return unrestricted_kohn_sham_range_separated_gga(self, options, functional, name, kernel);
                }
                let name = options.display_functional_name(functional.name());
                let exact_exchange_fraction = functional.exact_exchange_fraction();
                unrestricted_kohn_sham_hybrid_gga(
                    self,
                    options,
                    functional,
                    name,
                    exact_exchange_fraction,
                )
            }
            LibxcSemilocalFamily::Mgga => {
                let functional = LibxcAssembledMgga::parse(spec)?;
                let name = options.display_functional_name(functional.name());
                unrestricted_kohn_sham_mgga(self, options, functional, name)
            }
            LibxcSemilocalFamily::HybridMgga => {
                // Keep the entire radial operator for both assembled and
                // complete hybrids, including long-range-only exchange.
                let functional = LibxcAssembledHybridMgga::parse_for_scf(spec)?;
                let exact_exchange_fraction = functional.exact_exchange_fraction();
                let name = options.display_functional_name(functional.name());
                if let Some(kernel) = functional.range_separation() {
                    let mut configured = options.clone();
                    configured.nonlocal_correlation = if options.nonlocal.enabled {
                        functional.vv10_parameters()?
                    } else { None };
                    return unrestricted_kohn_sham_range_separated_mgga(
                        self, &configured, functional, name, kernel,
                    );
                }
                anyhow::ensure!(functional.vv10_parameters()?.is_none(),
                    "global hybrid meta-GGA with VV10 is unavailable");
                unrestricted_kohn_sham_hybrid_mgga(
                    self,
                    options,
                    functional,
                    name,
                    exact_exchange_fraction,
                )
            }
        }
    }

    /// Runs open-shell UKS with PBEh-3c's hand-reparametrized PBE hybrid
    /// (see `Pbeh3cGga`), since it cannot be expressed as a LibXC spec
    /// string the way every other supported method is.
    #[cfg(feature = "libxc")]
    pub fn density_functional_unrestricted_pbeh_3c(
        &mut self,
        options: &RksOptions,
    ) -> Result<UksResult> {
        use super::super::functionals::Pbeh3cGga;
        let functional = Pbeh3cGga::new()?;
        let name = options.display_functional_name("PBEh-3c");
        unrestricted_kohn_sham_hybrid_gga(
            self,
            options,
            functional,
            name,
            Pbeh3cGga::EXACT_EXCHANGE_FRACTION,
        )
    }
}

/// Hands a converged unrestricted Kohn-Sham step to the molecule's guess
/// history.
///
/// A no-op outside molecular dynamics. The spin Kohn-Sham matrices play the
/// role of the spin Fock matrices for the `fock` target -- the same object
/// for this purpose, the one-particle Hamiltonian each spin's orbitals
/// diagonalise.
pub(crate) fn record_for_dynamics(molecule: &mut Molecule, result: &UksResult) {
    crate::moldyn::scf_guess::hook::record_unrestricted(
        molecule,
        &result.alpha_density,
        &result.beta_density,
        &result.alpha_kohn_sham_matrix,
        &result.beta_kohn_sham_matrix,
        &result.alpha_molecular_orbitals,
        &result.beta_molecular_orbitals,
        &result.overlap,
        result.alpha_electrons,
        result.beta_electrons,
    );
}
