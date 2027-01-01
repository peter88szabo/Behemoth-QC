//! Analytical nuclear gradients for unrestricted semilocal Kohn--Sham DFT.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};
use rayon::prelude::*;

use crate::hamiltonian::hartree_fock::{
    build_nuclear_repulsion_gradient, build_one_electron_gradient, build_pulay_gradient,
    OpenShellEriDerivativeDensity, RhfBasisRepresentation, RhfEriAlgorithm,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

use super::super::ao_grid::{AoValuesGradientAndHessian, PreparedAoBasis};
use super::super::functionals::{
    GgaFunctional, GgaOutput, LdaFunctional, LdaFunctionalChoice, LdaOutput, MggaFunctional,
    MggaOutput,
};
use super::super::gga_xc_integrator::PreparedGgaXcIntegrator;
use super::super::mgga_xc_integrator::PreparedMggaXcIntegrator;
use super::super::molecular_grid::MolecularGrid;
use super::super::partition::{BeckeGradientScratch, BeckePartition};
use super::super::rks::gradient::{build_coulomb_only_gradient, GradientEriStatistics};
use super::super::rks::{DftTwoElectronMode, RksOptions};
use super::super::xc_integrator::PreparedXcIntegrator;
use super::gradient_result::UksGradientResult;
use super::result::UksResult;
use super::scf::{
    run_uks_prepared, run_uks_prepared_with_reused_provider,
    run_uks_prepared_with_timed_guess, PreparedUksGradient,
};
use crate::correlation::rijk::RiJkProvider;

#[path = "continuum_gradient.rs"]
mod continuum_gradient;

const XC_GRADIENT_BATCH_POINTS: usize = 128;
const AO_SCREENING_THRESHOLD: f64 = 1.0e-14;

#[cfg(test)]
#[path = "xc_optimization_tests.rs"]
mod xc_optimization_tests;

pub fn unrestricted_kohn_sham_lda_gradient(
    molecule: &mut Molecule,
    options: &RksOptions,
) -> Result<UksGradientResult> {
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
            return unrestricted_kohn_sham_lda_gradient_with_functional(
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
        bail!("{} requires the `libxc` feature", options.functional.name());
    }
    unrestricted_kohn_sham_lda_gradient_with_functional(
        molecule,
        options,
        options.functional,
        options.functional.name(),
    )
}

/// As [`unrestricted_kohn_sham_lda_gradient`], with the functional supplied
/// directly rather than chosen from [`RksOptions::functional`].
///
/// Public so that a caller naming a LibXC functional by string -- an
/// excited-state gradient driver, for instance -- does not have to round-trip
/// through the enum and back.
pub fn unrestricted_kohn_sham_lda_gradient_with_functional<F: LdaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<UksGradientResult> {
    UksGradientResult::lda_with_optional_solvent(
        molecule,
        options,
        functional,
        functional_name,
        None,
    )
    .map(|(gradient, _)| gradient)
}

/// GGA gradient of the converged spin-polarized state in Eh/bohr.
/// External charges, when present, are held fixed.
pub fn unrestricted_kohn_sham_gga_gradient<F: GgaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<UksGradientResult> {
    UksGradientResult::gga_with_optional_solvent(
        molecule,
        options,
        functional,
        functional_name,
        None,
        None,
    )
    .map(|(gradient, _)| gradient)
}

/// Runs a full-range global-hybrid UKS calculation and evaluates its
/// analytical Cartesian nuclear gradient.
pub fn unrestricted_kohn_sham_hybrid_gga_gradient<F: GgaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<UksGradientResult> {
    UksGradientResult::gga_with_optional_solvent(
        molecule,
        options,
        functional,
        functional_name,
        Some(exact_exchange_fraction),
        None,
    )
    .map(|(gradient, _)| gradient)
}

/// Meta-GGA gradient of the converged spin-polarized state in Eh/bohr.
/// External charges, when present, are held fixed.
pub fn unrestricted_kohn_sham_mgga_gradient<F: MggaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<UksGradientResult> {
    UksGradientResult::mgga_with_optional_solvent(
        molecule,
        options,
        functional,
        functional_name,
        None,
        None,
    )
    .map(|(gradient, _)| gradient)
}

/// Runs a full-range hybrid tau-meta-GGA UKS calculation and evaluates its
/// analytical Cartesian nuclear gradient.
pub fn unrestricted_kohn_sham_hybrid_mgga_gradient<F: MggaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<UksGradientResult> {
    UksGradientResult::mgga_with_optional_solvent(
        molecule,
        options,
        functional,
        functional_name,
        Some(exact_exchange_fraction),
        None,
    )
    .map(|(gradient, _)| gradient)
}

pub(super) fn prepare_gga_gradient<F: GgaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    name: &str,
    fraction: f64,
) -> Result<(UksResult, PreparedUksGradient)> {
    if let Ok(spec) = std::env::var("BEHEMOTH_EXPERIMENT_UKS_PRELIMINARY_GRID") {
        let (radial, angular) = spec
            .split_once('/')
            .context("UKS_PRELIMINARY_GRID must be radial/angular, e.g. 35/110")?;
        return prepare_gga_gradient_with_preliminary_grid(
            molecule,
            options,
            functional,
            name,
            fraction,
            radial.parse()?,
            angular.parse()?,
        );
    }
    run_uks_prepared(
        molecule,
        options,
        name,
        fraction,
        matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_)),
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

/// Experimental coarse quadrature is used only to construct starting orbitals.
/// The final grid, fitting model, convergence tests and gradient stamp come
/// exclusively from the caller's original options.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_gga_gradient_with_preliminary_grid<F: GgaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    name: &str,
    fraction: f64,
    radial: usize,
    angular: usize,
) -> Result<(UksResult, PreparedUksGradient)> {
    let preliminary_start = Instant::now();
    options.validate()?;
    if !matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_))
        || !options.grid_response
        || options.density_damping != 0.0
    {
        bail!("preliminary-grid UKS requires RI-JK, full grid response and undamped densities");
    }
    if radial >= options.grid.radial_points || angular >= options.grid.angular_points {
        bail!("preliminary grid must be smaller than the final grid in both orders");
    }
    let mut coarse = options.clone();
    coarse.grid.radial_points = radial;
    coarse.grid.angular_points = angular;
    coarse.grid.pruning = super::super::molecular_grid::GridPruning::None;
    coarse.energy_tolerance = 1e-7;
    coarse.density_tolerance = 1e-5;
    coarse.orbital_gradient_tolerance = 1e-5;
    coarse.verbosity = 0;
    let coarse_functional = functional.clone();
    let (preliminary, prepared) = run_uks_prepared(
        molecule,
        &coarse,
        name,
        fraction,
        false,
        |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedGgaXcIntegrator::new_unrestricted(
                molecule,
                coarse.basis_representation,
                grid,
                coarse_functional.clone(),
                memory_mb,
            )?))
        },
    )
    .context("preliminary-grid UKS orbital guess failed")?;
    let mut diagnostic = super::result::UksPreliminaryScf {
        total_seconds: 0.0,
        scf_seconds: preliminary.timings.scf_seconds,
        xc_seconds: preliminary.timings.fused_xc_seconds,
        jk_seconds: preliminary.timings.exact_exchange_build_seconds,
        iterations: preliminary.iterations,
        grid_points: preliminary.grid_points,
    };
    let alpha = preliminary.alpha_molecular_orbitals.clone();
    let beta = preliminary.beta_molecular_orbitals.clone();
    // Do not retain two AO caches or two RI-JK providers at once.
    drop(prepared);
    drop(preliminary);
    diagnostic.total_seconds = preliminary_start.elapsed().as_secs_f64();
    run_uks_prepared_with_timed_guess(
        molecule,
        options,
        name,
        fraction,
        true,
        Some((&alpha, &beta)),
        Some(diagnostic),
        |molecule, grid, memory_mb| {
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

pub(super) fn prepare_mgga_gradient<F: MggaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    name: &str,
    fraction: f64,
) -> Result<(UksResult, PreparedUksGradient)> {
    let requested = std::env::var("BEHEMOTH_EXPERIMENT_UKS_PRELIMINARY_GRID").ok();
    let spec = requested.as_deref().or_else(|| {
        (options.uks_mgga_preliminary_grid
            && fraction == 0.0
            && matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_))
            && options.grid_response
            && options.density_damping == 0.0
            && !options.use_open_shell_root_following
            && options.grid.radial_points >= 99
            && options.grid.angular_points >= 590)
            .then_some("35/110")
    });
    if let Some(spec) = spec.filter(|spec| *spec != "off") {
        let (radial, angular) = spec
            .split_once('/')
            .context("UKS_PRELIMINARY_GRID must be radial/angular, e.g. 35/110")?;
        return prepare_mgga_gradient_with_preliminary_grid(
            molecule,
            options,
            functional,
            name,
            fraction,
            radial.parse()?,
            angular.parse()?,
        );
    }
    run_uks_prepared(
        molecule,
        options,
        name,
        fraction,
        matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_)),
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

/// Uses a coarse meta-GGA SCF only to obtain starting orbitals, then releases
/// all coarse-grid state and reconverges on the caller's unchanged final grid.
/// The complete preliminary call remains part of the reported wall time.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_mgga_gradient_with_preliminary_grid<F: MggaFunctional + 'static>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    name: &str,
    fraction: f64,
    radial: usize,
    angular: usize,
) -> Result<(UksResult, PreparedUksGradient)> {
    let preliminary_start = Instant::now();
    options.validate()?;
    if !matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_))
        || !options.grid_response
        || options.density_damping != 0.0
    {
        bail!("preliminary-grid UKS requires RI-JK, full grid response and undamped densities");
    }
    if radial >= options.grid.radial_points || angular >= options.grid.angular_points {
        bail!("preliminary grid must be smaller than the final grid in both orders");
    }
    let mut coarse = options.clone();
    coarse.grid.radial_points = radial;
    coarse.grid.angular_points = angular;
    coarse.grid.pruning = super::super::molecular_grid::GridPruning::None;
    coarse.energy_tolerance = 1e-7;
    coarse.density_tolerance = 1e-5;
    coarse.orbital_gradient_tolerance = 1e-5;
    coarse.verbosity = 0;
    let coarse_functional = functional.clone();
    let (preliminary, prepared) = run_uks_prepared(
        molecule,
        &coarse,
        name,
        fraction,
        false,
        |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedMggaXcIntegrator::new(
                molecule,
                coarse.basis_representation,
                grid,
                coarse_functional.clone(),
                memory_mb,
            )?))
        },
    )
    .context("preliminary-grid UKS meta-GGA orbital guess failed")?;
    let mut diagnostic = super::result::UksPreliminaryScf {
        total_seconds: 0.0,
        scf_seconds: preliminary.timings.scf_seconds,
        xc_seconds: preliminary.timings.ao_evaluation_seconds
            + preliminary.timings.fused_xc_seconds
            + preliminary.timings.density_integration_seconds
            + preliminary.timings.functional_seconds
            + preliminary.timings.xc_matrix_seconds
            + preliminary.timings.tau_matrix_seconds,
        jk_seconds: preliminary.timings.coulomb_build_seconds
            + preliminary.timings.exact_exchange_build_seconds,
        iterations: preliminary.iterations,
        grid_points: preliminary.grid_points,
    };
    let alpha = preliminary.alpha_molecular_orbitals.clone();
    let beta = preliminary.beta_molecular_orbitals.clone();
    // The coarse AO cache is already released; discard its grid but transfer
    // the geometry-fixed fitting tensors to the final-grid SCF.
    let PreparedUksGradient { provider, grid } = prepared;
    drop(grid);
    drop(preliminary);
    diagnostic.total_seconds = preliminary_start.elapsed().as_secs_f64();
    run_uks_prepared_with_reused_provider(
        molecule,
        options,
        name,
        fraction,
        true,
        Some((&alpha, &beta)),
        Some(diagnostic),
        provider,
        |molecule, grid, memory_mb| {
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

struct CommonTerms {
    embedding: Option<crate::embedding::EmbeddingGradient>,
    atom_count: usize,
    one_electron_gradient: Vec<[f64; 3]>,
    two_electron_gradient: Vec<[f64; 3]>,
    pulay_gradient: Vec<[f64; 3]>,
    nuclear_repulsion_gradient: Vec<[f64; 3]>,
    eri_statistics: GradientEriStatistics,
    one_electron_seconds: f64,
    two_electron_seconds: f64,
    pulay_seconds: f64,
    nuclear_seconds: f64,
    grid_response_seconds: f64,
    grid_response_fused: bool,
}

fn prepare_common(
    molecule: &mut Molecule,
    uks: &UksResult,
    options: &RksOptions,
    provider: Option<&RiJkProvider>,
) -> Result<(CommonTerms, Instant)> {
    if (uks.nonlocal_correlation_energy != 0.0 || options.nonlocal_correlation.is_some())
        && (uks.range_separation.is_none() || !options.grid_response) {
        bail!("VV10 derivatives require a separated SCF and moving nonlocal grid");
    }
    if uks.range_separation.is_some() && options.range_cholesky_threshold.is_some() {
        bail!("analytical gradients do not differentiate a pivoted Cholesky reference");
    }
    if !uks.converged {
        bail!("an analytical UKS gradient requires a converged wavefunction");
    }
    if matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_)) {
        uks.gradient_reference.validate(molecule, options, uks)?;
    }
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let atom_count = molecule.atom.len();
    let cartesian_nao = molecule.ao_data_flat.len();
    let spherical_basis = (uks.basis_representation == RhfBasisRepresentation::Spherical)
        .then(|| MolecularSphericalBasis::new(molecule));
    let wavefunction_nao = spherical_basis
        .as_ref()
        .map(MolecularSphericalBasis::spherical_count)
        .unwrap_or(cartesian_nao);
    if uks.density.dim() != (wavefunction_nao, wavefunction_nao)
        || uks.alpha_molecular_orbitals.nrows() != wavefunction_nao
        || uks.beta_molecular_orbitals.nrows() != wavefunction_nao
    {
        bail!("UKS gradient molecule and wavefunction dimensions do not match");
    }
    let start = Instant::now();
    let cartesian_density = if let Some(basis) = &spherical_basis {
        basis.back_transform_density(&uks.density)?
    } else {
        uks.density.clone()
    };
    let one = build_one_electron_gradient(molecule, &cartesian_density)?;
    let two_start = Instant::now();
    let (mut two_electron_gradient, eri_statistics) = match &options.two_electron_mode {
        DftTwoElectronMode::Exact if uks.exact_exchange_fraction > 0.0 && uks.range_separation.is_none() => {
            build_unrestricted_two_electron_gradient(
                molecule,
                options,
                &uks.alpha_density,
                &uks.beta_density,
                atom_count,
                spherical_basis.is_some(),
                uks.exact_exchange_fraction,
            )?
        }
        DftTwoElectronMode::Exact => build_coulomb_only_gradient(
            molecule,
            options,
            &uks.density,
            atom_count,
            spherical_basis.is_some(),
        )?,
        DftTwoElectronMode::Rijk(_) if uks.range_separation.is_some() => {
            // The separated SCF fits the full and screened interactions
            // independently, so a single conventional provider cannot be reused.
            let reference = super::super::orbital_response::unrestricted(molecule, uks)?;
            let gradient = super::super::orbital_response::separated_fit(
                molecule, &reference, options, uks.range_separation,
            )?;
            (gradient, GradientEriStatistics::default())
        }
        DftTwoElectronMode::Rijk(_) => {
            let provider =
                provider.context("RI-JK UKS gradient requires its retained SCF provider")?;
            let fitted = provider.unrestricted_gradient(
                molecule,
                &uks.alpha_density,
                &uks.beta_density,
                &uks.alpha_molecular_orbitals,
                &uks.beta_molecular_orbitals,
                &(0..uks.alpha_electrons).collect::<Vec<_>>(),
                &(0..uks.beta_electrons).collect::<Vec<_>>(),
                uks.exact_exchange_fraction,
            )?;
            (
                fitted.total,
                GradientEriStatistics {
                    rijk: Some(fitted.timings),
                    ..Default::default()
                },
            )
        }
    };
    if let (DftTwoElectronMode::Exact, Some(kernel)) = (&options.two_electron_mode, uks.range_separation) {
        // Exchange is spin resolved. The Cartesian density transformations
        // preserve Tr(D K) for spherical bases, including d and higher shells.
        let (alpha,beta) = if let Some(basis)=&spherical_basis {
            (basis.back_transform_density(&uks.alpha_density)?,basis.back_transform_density(&uks.beta_density)?)
        } else {(uks.alpha_density.clone(),uks.beta_density.clone())};
        let available=crate::numeric::memory::MemoryBudget::from_megabytes(options.max_memory_mb)?.max_bytes()/2;
        let exchange=crate::integrals::range_separated_gradient::exchange_gradient(
            molecule,&alpha,&beta,kernel,available,
        )?;
        for (total,contribution) in two_electron_gradient.iter_mut().zip(exchange) {
            for axis in 0..3 {total[axis]+=contribution[axis];}
        }
    }
    let two_electron_seconds = two_start.elapsed().as_secs_f64();
    let pulay_start = Instant::now();
    let weighted = if matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_)) {
        super::gradient_reference::stationary_weighted_density(uks)?
    } else {
        energy_weighted_density(uks)?
    };
    let cartesian_weighted = if let Some(basis) = &spherical_basis {
        basis.back_transform_density(&weighted)?
    } else {
        weighted
    };
    let pulay_gradient = build_pulay_gradient(molecule, &cartesian_weighted)?;
    let pulay_seconds = pulay_start.elapsed().as_secs_f64();
    let nuclear_start = Instant::now();
    let nuclear_repulsion_gradient = build_nuclear_repulsion_gradient(molecule)?;
    let nuclear_seconds = nuclear_start.elapsed().as_secs_f64();
    Ok((
        CommonTerms {
            embedding: crate::embedding::scf_gradient(
                molecule,
                uks.embedding.as_ref(),
                &uks.density,
            )?,
            atom_count,
            one_electron_gradient: one.gradient,
            two_electron_gradient,
            pulay_gradient,
            nuclear_repulsion_gradient,
            eri_statistics,
            one_electron_seconds: one.total_seconds,
            two_electron_seconds,
            pulay_seconds,
            nuclear_seconds,
            grid_response_seconds: 0.0,
            grid_response_fused: false,
        },
        start,
    ))
}

/// Contracts unrestricted Coulomb plus scaled same-spin exact exchange in one
/// molecular ERI-derivative traversal.
fn build_unrestricted_two_electron_gradient(
    molecule: &mut Molecule,
    options: &RksOptions,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    atom_count: usize,
    spherical: bool,
    exact_exchange_fraction: f64,
) -> Result<(Vec<[f64; 3]>, GradientEriStatistics)> {
    let coefficient_density = OpenShellEriDerivativeDensity::new_with_exact_exchange_fraction(
        alpha_density,
        beta_density,
        exact_exchange_fraction,
    )?;
    let (gradient, statistics) = match options.eri_algorithm {
        RhfEriAlgorithm::ObaraSaika => {
            let mut engine = molecule.prepare_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            let gradient = if spherical {
                engine.build_direct_two_electron_gradient_spherical_with_density(
                    &coefficient_density,
                    atom_count,
                )?
            } else {
                engine.build_direct_two_electron_gradient_with_density(
                    &coefficient_density,
                    atom_count,
                )?
            };
            let statistics = engine.statistics();
            (gradient, statistics)
        }
        RhfEriAlgorithm::McMurchieDavidson | RhfEriAlgorithm::HybridObaraSaika => {
            let mut engine = molecule.prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            let gradient = if spherical {
                engine.build_direct_two_electron_gradient_spherical_with_density(
                    &coefficient_density,
                    atom_count,
                )?
            } else {
                engine.build_direct_two_electron_gradient_with_density(
                    &coefficient_density,
                    atom_count,
                )?
            };
            let statistics = engine.statistics();
            (gradient, statistics)
        }
    };
    Ok((
        gradient,
        GradientEriStatistics {
            rijk: None,
            considered: statistics.considered_shell_quartets,
            screened: statistics.schwarz_screened_shell_quartets
                + statistics.csam_screened_shell_quartets
                + statistics.density_screened_shell_quartets,
            evaluated: statistics.evaluated_shell_quartets,
        },
    ))
}

fn uks_lda_gradient_from_result<F: LdaFunctional>(
    molecule: &mut Molecule,
    uks: UksResult,
    options: &RksOptions,
    functional: &F,
    prepared: PreparedUksGradient,
) -> Result<UksGradientResult> {
    let PreparedUksGradient { provider, grid } = prepared;
    let (mut common, start) = prepare_common(molecule, &uks, options, provider.as_ref())?;
    drop(provider);
    let xc_start = Instant::now();
    let mut xc_gradient = build_lda_xc_gradient(
        molecule,
        options.basis_representation,
        &grid,
        functional,
        &uks.alpha_density,
        &uks.beta_density,
        common.atom_count,
    )?;
    if options.grid_response || uks.embedding.is_some() {
        let response_start = Instant::now();
        let correction = super::super::grid_response::lda(
            molecule,
            options,
            &grid,
            functional,
            &uks.alpha_density,
            &uks.beta_density,
        )?;
        super::super::grid_response::add(&mut xc_gradient, &correction);
        common.grid_response_seconds = response_start.elapsed().as_secs_f64();
    }
    assemble(
        uks,
        common,
        xc_gradient,
        xc_start.elapsed().as_secs_f64(),
        start,
    )
}

pub(super) fn uks_gga_gradient_from_result<F: GgaFunctional>(
    molecule: &mut Molecule,
    uks: UksResult,
    options: &RksOptions,
    functional: &F,
    prepared: PreparedUksGradient,
) -> Result<UksGradientResult> {
    let PreparedUksGradient { provider, grid } = prepared;
    let (mut common, start) = prepare_common(molecule, &uks, options, provider.as_ref())?;
    drop(provider);
    let xc_start = Instant::now();
    let partition = if options.grid_response || uks.embedding.is_some() {
        Some(BeckePartition::for_molecule(molecule, options.grid.radius_adjustment)?)
    } else {
        None
    };
    let mut xc_gradient = build_gga_xc_gradient(
        molecule,
        options.basis_representation,
        &grid,
        functional,
        &uks.alpha_density,
        &uks.beta_density,
        common.atom_count,
        partition.as_ref(),
        if matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_)) {
            Some([
                (&uks.alpha_molecular_orbitals, uks.alpha_electrons),
                (&uks.beta_molecular_orbitals, uks.beta_electrons),
            ])
        } else {
            None
        },
    )?;
    super::super::vv10::gradient::add(
        molecule, options, uks.gradient_reference.nonlocal.as_ref(),
        uks.nonlocal_correlation_energy, &uks.density, &mut xc_gradient,
    )?;
    common.grid_response_fused = partition.is_some();
    assemble(
        uks,
        common,
        xc_gradient,
        xc_start.elapsed().as_secs_f64(),
        start,
    )
}

pub(super) fn uks_mgga_gradient_from_result<F: MggaFunctional>(
    molecule: &mut Molecule,
    uks: UksResult,
    options: &RksOptions,
    functional: &F,
    prepared: PreparedUksGradient,
) -> Result<UksGradientResult> {
    let PreparedUksGradient { provider, grid } = prepared;
    let (mut common, start) = prepare_common(molecule, &uks, options, provider.as_ref())?;
    drop(provider);
    let xc_start = Instant::now();
    let partition = if options.grid_response || uks.embedding.is_some() {
        Some(BeckePartition::for_molecule(molecule, options.grid.radius_adjustment)?)
    } else {
        None
    };
    let mut xc_gradient = build_mgga_xc_gradient(
        molecule,
        options.basis_representation,
        &grid,
        functional,
        &uks.alpha_density,
        &uks.beta_density,
        common.atom_count,
        partition.as_ref(),
    )?;
    super::super::vv10::gradient::add(
        molecule, options, uks.gradient_reference.nonlocal.as_ref(),
        uks.nonlocal_correlation_energy, &uks.density, &mut xc_gradient,
    )?;
    common.grid_response_fused = partition.is_some();
    assemble(
        uks,
        common,
        xc_gradient,
        xc_start.elapsed().as_secs_f64(),
        start,
    )
}

fn assemble(
    uks: UksResult,
    common: CommonTerms,
    xc_gradient: Vec<[f64; 3]>,
    xc_seconds: f64,
    start: Instant,
) -> Result<UksGradientResult> {
    let molecular_correction_gradient = uks.molecular_corrections.gradient.clone();
    let molecular_correction_gradient_seconds = uks.timings.molecular_correction_seconds;
    if molecular_correction_gradient.len() != common.atom_count {
        bail!("UKS molecular-correction gradient has the wrong atom count");
    }
    let mut gradient = vec![[0.0; 3]; common.atom_count];
    for atom in 0..common.atom_count {
        for axis in 0..3 {
            gradient[atom][axis] = common.one_electron_gradient[atom][axis]
                + common.two_electron_gradient[atom][axis]
                + xc_gradient[atom][axis]
                + common.pulay_gradient[atom][axis]
                + common.nuclear_repulsion_gradient[atom][axis]
                + molecular_correction_gradient[atom][axis]
                + common
                    .embedding
                    .as_ref()
                    .map_or(0.0, |field| field.qm_gradient[atom][axis]);
        }
    }
    let gradient_seconds = start.elapsed().as_secs_f64();
    let wall_time_seconds = uks.timings.total_seconds + gradient_seconds;
    Ok(UksGradientResult {
        embedding: common.embedding,
        uks,
        gradient,
        one_electron_gradient: common.one_electron_gradient,
        two_electron_gradient: common.two_electron_gradient,
        xc_gradient,
        pulay_gradient: common.pulay_gradient,
        nuclear_repulsion_gradient: common.nuclear_repulsion_gradient,
        molecular_correction_gradient,
        eri_gradient_shell_quartets_considered: common.eri_statistics.considered,
        eri_gradient_shell_quartets_screened: common.eri_statistics.screened,
        eri_gradient_shell_quartets_evaluated: common.eri_statistics.evaluated,
        one_electron_gradient_seconds: common.one_electron_seconds,
        two_electron_gradient_seconds: common.two_electron_seconds,
        rijk_gradient_timings: common.eri_statistics.rijk,
        xc_gradient_seconds: xc_seconds,
        grid_response_seconds: common.grid_response_seconds,
        grid_response_fused: common.grid_response_fused,
        pulay_gradient_seconds: common.pulay_seconds,
        nuclear_repulsion_gradient_seconds: common.nuclear_seconds,
        molecular_correction_gradient_seconds,
        gradient_seconds,
        wall_time_seconds,
    })
}

fn energy_weighted_density(uks: &UksResult) -> Result<Array2<f64>> {
    let nao = uks.alpha_molecular_orbitals.nrows();
    if uks.beta_molecular_orbitals.nrows() != nao
        || uks.alpha_electrons > uks.alpha_molecular_orbitals.ncols()
        || uks.beta_electrons > uks.beta_molecular_orbitals.ncols()
        || uks.alpha_electrons > uks.alpha_orbital_energies.len()
        || uks.beta_electrons > uks.beta_orbital_energies.len()
    {
        bail!("UKS occupied-orbital data are incomplete for the Pulay term");
    }
    let mut weighted = Array2::<f64>::zeros((nao, nao));
    for (orbitals, energies, occupied) in [
        (
            &uks.alpha_molecular_orbitals,
            &uks.alpha_orbital_energies,
            uks.alpha_electrons,
        ),
        (
            &uks.beta_molecular_orbitals,
            &uks.beta_orbital_energies,
            uks.beta_electrons,
        ),
    ] {
        for mu in 0..nao {
            for nu in 0..=mu {
                let value = (0..occupied)
                    .map(|orbital| {
                        energies[orbital] * orbitals[(mu, orbital)] * orbitals[(nu, orbital)]
                    })
                    .sum::<f64>();
                weighted[(mu, nu)] += value;
                if mu != nu {
                    weighted[(nu, mu)] += value;
                }
            }
        }
    }
    Ok(weighted)
}

fn active_ao_indices(components: &[&Array2<f64>]) -> Vec<usize> {
    let (number_of_aos, point_count) = components[0].dim();
    (0..number_of_aos)
        .filter(|&ao| {
            components.iter().any(|component| {
                (0..point_count).any(|point| component[(ao, point)].abs() > AO_SCREENING_THRESHOLD)
            })
        })
        .collect()
}

fn build_lda_xc_gradient<F: LdaFunctional>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    atom_count: usize,
) -> Result<Vec<[f64; 3]>> {
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let nao = basis.number_of_aos();
    if alpha_density.dim() != (nao, nao) || beta_density.dim() != (nao, nao) {
        bail!("UKS LDA XC gradient densities do not match the AO basis");
    }
    let ao_atoms = basis.ao_atom_indices();
    let _blas_guard = SingleThreadedBlas::acquire();
    let partials = grid_ranges(grid.len())
        .par_iter()
        .map(|&(start, end)| {
            lda_gradient_batch(
                &basis,
                grid,
                functional,
                alpha_density,
                beta_density,
                &ao_atoms,
                atom_count,
                start,
                end,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(sum_gradients(atom_count, partials))
}

#[allow(clippy::too_many_arguments)]
fn lda_gradient_batch<F: LdaFunctional>(
    basis: &PreparedAoBasis,
    grid: &MolecularGrid,
    functional: &F,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    ao_atoms: &[usize],
    atom_count: usize,
    start: usize,
    end: usize,
) -> Result<Vec<[f64; 3]>> {
    let mut gradient = vec![[0.0; 3]; atom_count];
    let ao = basis.evaluate_batch_with_gradient(grid.batch(start..end));
    let active = active_ao_indices(&[
        &ao.values,
        &ao.gradient[0],
        &ao.gradient[1],
        &ao.gradient[2],
    ]);
    if active.is_empty() {
        return Ok(gradient);
    }
    let values = ao.values.select(Axis(0), &active);
    let ao_gradient: [Array2<f64>; 3] =
        std::array::from_fn(|axis| ao.gradient[axis].select(Axis(0), &active));
    let alpha = alpha_density
        .select(Axis(0), &active)
        .select(Axis(1), &active);
    let beta = beta_density
        .select(Axis(0), &active)
        .select(Axis(1), &active);
    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for UKS LDA gradient")?;
    let c_alpha = linalg.matmul(&alpha, &values);
    let c_beta = linalg.matmul(&beta, &values);
    let points = end - start;
    let mut rho_alpha = vec![0.0; points];
    let mut rho_beta = vec![0.0; points];
    for mu in 0..active.len() {
        for point in 0..points {
            rho_alpha[point] += values[(mu, point)] * c_alpha[(mu, point)];
            rho_beta[point] += values[(mu, point)] * c_beta[(mu, point)];
        }
    }
    for value in rho_alpha.iter_mut().chain(rho_beta.iter_mut()) {
        *value = value.max(0.0);
    }
    let mut outputs = vec![LdaOutput::default(); points];
    functional.evaluate_batch(&rho_alpha, &rho_beta, &mut outputs);
    for (contracted, alpha_spin) in [(&c_alpha, true), (&c_beta, false)] {
        for mu in 0..active.len() {
            let atom = ao_atoms[active[mu]];
            for point in 0..points {
                let potential = if alpha_spin {
                    outputs[point].potential_alpha
                } else {
                    outputs[point].potential_beta
                };
                let factor =
                    -2.0 * grid.weights()[start + point] * potential * contracted[(mu, point)];
                for axis in 0..3 {
                    gradient[atom][axis] += ao_gradient[axis][(mu, point)] * factor;
                }
            }
        }
    }
    Ok(gradient)
}

fn build_gga_xc_gradient<F: GgaFunctional>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
    orbitals: Option<[(&Array2<f64>, usize); 2]>,
) -> Result<Vec<[f64; 3]>> {
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let nao = basis.number_of_aos();
    if alpha_density.dim() != (nao, nao) || beta_density.dim() != (nao, nao) {
        bail!("UKS GGA XC gradient densities do not match the AO basis");
    }
    let ao_atoms = basis.ao_atom_indices();
    let _blas_guard = SingleThreadedBlas::acquire();
    let profile = std::env::var_os("BEHEMOTH_PROFILE_GGA_GRADIENT")
        .map(|_| std::array::from_fn::<_, 5, _>(|_| std::sync::atomic::AtomicU64::new(0)));
    let partials = gga_grid_ranges(grid.len())
        .par_iter()
        .map(|&(start, end)| {
            gga_gradient_batch(
                &basis,
                grid,
                functional,
                alpha_density,
                beta_density,
                &ao_atoms,
                atom_count,
                start,
                end,
                partition,
                orbitals,
                profile.as_ref(),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(profile) = profile {
        for (label, value) in ["ao", "density", "functional", "contraction", "weights"]
            .iter()
            .zip(profile)
        {
            eprintln!(
                "GGA_GRAD_WORKER {label} {:.6}",
                value.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9
            );
        }
    }
    Ok(sum_gradients(atom_count, partials))
}

fn record_uks_xc_phase(
    profile: Option<&[std::sync::atomic::AtomicU64; 5]>,
    phase: usize,
    start: &mut Instant,
) {
    if let Some(profile) = profile {
        let now = Instant::now();
        profile[phase].fetch_add(
            now.duration_since(*start).as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        *start = now;
    }
}

#[allow(clippy::too_many_arguments)]
fn gga_gradient_batch<F: GgaFunctional>(
    basis: &PreparedAoBasis,
    grid: &MolecularGrid,
    functional: &F,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    ao_atoms: &[usize],
    atom_count: usize,
    start: usize,
    end: usize,
    partition: Option<&BeckePartition>,
    orbitals: Option<[(&Array2<f64>, usize); 2]>,
    profile: Option<&[std::sync::atomic::AtomicU64; 5]>,
) -> Result<Vec<[f64; 3]>> {
    let mut clock = Instant::now();
    let points = end - start;
    let mut gradient = vec![[0.0; 3]; atom_count];
    // Same derivative-support bounds as the full evaluator, without allocating
    // zero rows for shells that cannot contribute to this spatial batch.
    let (ao_map, ao) = basis.evaluate_compact_batch_with_hessian(grid.batch(start..end));
    let local = active_ao_indices(&[
        &ao.values,
        &ao.gradient[0],
        &ao.gradient[1],
        &ao.gradient[2],
        &ao.hessian[0],
        &ao.hessian[1],
        &ao.hessian[2],
        &ao.hessian[3],
        &ao.hessian[4],
        &ao.hessian[5],
    ]);
    if local.is_empty() {
        record_uks_xc_phase(profile, 0, &mut clock);
        return Ok(gradient);
    }
    let active = local.iter().map(|&i| ao_map[i]).collect::<Vec<_>>();
    let retained = active.len();
    let AoValuesGradientAndHessian {
        values,
        gradient: ao_gradient,
        hessian: ao_hessian,
    } = if local.len() == ao.values.nrows() {
        ao
    } else {
        AoValuesGradientAndHessian {
            values: ao.values.select(Axis(0), &local),
            gradient: std::array::from_fn(|k| ao.gradient[k].select(Axis(0), &local)),
            hessian: std::array::from_fn(|k| ao.hessian[k].select(Axis(0), &local)),
        }
    };
    let alpha = GradientDensity::new(alpha_density, &active, orbitals.map(|o| o[0]));
    let beta = GradientDensity::new(beta_density, &active, orbitals.map(|o| o[1]));
    record_uks_xc_phase(profile, 0, &mut clock);
    let linalg = LinAlg::new(Backend::Auto)?;
    let ca = alpha.apply(&linalg, &values);
    let cb = beta.apply(&linalg, &values);
    let v = values.as_slice().unwrap();
    let [gx, gy, gz] = std::array::from_fn(|k| ao_gradient[k].as_slice().unwrap());
    let [hxx, hxy, hxz, hyy, hyz, hzz] = std::array::from_fn(|k| ao_hessian[k].as_slice().unwrap());
    let mut ra = vec![0.0; points];
    let mut rb = vec![0.0; points];
    let [mut ax, mut ay, mut az] = std::array::from_fn(|_| vec![0.0; points]);
    let [mut bx, mut by, mut bz] = std::array::from_fn(|_| vec![0.0; points]);
    for mu in 0..retained {
        let range = mu * points..(mu + 1) * points;
        let (v, gx, gy, gz) = (
            &v[range.clone()],
            &gx[range.clone()],
            &gy[range.clone()],
            &gz[range.clone()],
        );
        let (ca, cb) = (
            &ca.as_slice().unwrap()[range.clone()],
            &cb.as_slice().unwrap()[range],
        );
        for p in 0..points {
            ra[p] += v[p] * ca[p];
            rb[p] += v[p] * cb[p];
            ax[p] += gx[p] * ca[p];
            ay[p] += gy[p] * ca[p];
            az[p] += gz[p] * ca[p];
            bx[p] += gx[p] * cb[p];
            by[p] += gy[p] * cb[p];
            bz[p] += gz[p] * cb[p];
        }
    }
    let [mut saa, mut sab, mut sbb] = std::array::from_fn(|_| vec![0.0; points]);
    for p in 0..points {
        ra[p] = ra[p].max(0.0);
        rb[p] = rb[p].max(0.0);
        ax[p] *= 2.0;
        ay[p] *= 2.0;
        az[p] *= 2.0;
        bx[p] *= 2.0;
        by[p] *= 2.0;
        bz[p] *= 2.0;
        saa[p] = ax[p] * ax[p] + ay[p] * ay[p] + az[p] * az[p];
        sab[p] = ax[p] * bx[p] + ay[p] * by[p] + az[p] * bz[p];
        sbb[p] = bx[p] * bx[p] + by[p] * by[p] + bz[p] * bz[p];
    }
    record_uks_xc_phase(profile, 1, &mut clock);
    let mut outputs = vec![GgaOutput::default(); points];
    functional.evaluate_batch(&ra, &rb, &saa, &sab, &sbb, &mut outputs);
    record_uks_xc_phase(profile, 2, &mut clock);
    // Small atom/axis/point buffers keep all writes in contiguous rows. In
    // particular there is no irregular grid-owner scatter in the AO hot loop.
    let mut forces = vec![0.0; atom_count * 3 * points];
    for (c0, density, is_alpha) in [(&ca, &alpha, true), (&cb, &beta, false)] {
        let [mut sv, mut sx, mut sy, mut sz] = std::array::from_fn(|_| vec![0.0; points]);
        for p in 0..points {
            let o = outputs[p];
            let w = -2.0 * grid.weights()[start + p];
            let (self_sigma, cross_sigma) = if is_alpha {
                (2.0 * o.potential_sigma_aa, o.potential_sigma_ab)
            } else {
                (2.0 * o.potential_sigma_bb, o.potential_sigma_ab)
            };
            sv[p] = w * if is_alpha {
                o.potential_alpha
            } else {
                o.potential_beta
            };
            let (a, b) = if is_alpha {
                (self_sigma, cross_sigma)
            } else {
                (cross_sigma, self_sigma)
            };
            sx[p] = w * (a * ax[p] + b * bx[p]);
            sy[p] = w * (a * ay[p] + b * by[p]);
            sz[p] = w * (a * az[p] + b * bz[p]);
        }
        let mut weighted = Array2::zeros((retained, points));
        for (mu, out) in weighted
            .as_slice_mut()
            .unwrap()
            .chunks_mut(points)
            .enumerate()
        {
            let range = mu * points..(mu + 1) * points;
            let (gx, gy, gz) = (&gx[range.clone()], &gy[range.clone()], &gz[range]);
            for p in 0..points {
                out[p] = sx[p] * gx[p] + sy[p] * gy[p] + sz[p] * gz[p];
            }
        }
        let contracted = density.apply(&linalg, &weighted);
        for (mu, &ao) in active.iter().enumerate() {
            let range = mu * points..(mu + 1) * points;
            let (gx, gy, gz) = (&gx[range.clone()], &gy[range.clone()], &gz[range.clone()]);
            let (hxx, hxy, hxz) = (
                &hxx[range.clone()],
                &hxy[range.clone()],
                &hxz[range.clone()],
            );
            let (hyy, hyz, hzz) = (
                &hyy[range.clone()],
                &hyz[range.clone()],
                &hzz[range.clone()],
            );
            let c = &c0.as_slice().unwrap()[range.clone()];
            let b = &contracted.as_slice().unwrap()[range];
            let atom = ao_atoms[ao];
            let block = &mut forces[atom * 3 * points..(atom + 1) * 3 * points];
            let (fx, rest) = block.split_at_mut(points);
            let (fy, fz) = rest.split_at_mut(points);
            for p in 0..points {
                let factor = sv[p] * c[p] + b[p];
                fx[p] += gx[p] * factor + c[p] * (sx[p] * hxx[p] + sy[p] * hxy[p] + sz[p] * hxz[p]);
                fy[p] += gy[p] * factor + c[p] * (sx[p] * hxy[p] + sy[p] * hyy[p] + sz[p] * hyz[p]);
                fz[p] += gz[p] * factor + c[p] * (sx[p] * hxz[p] + sy[p] * hyz[p] + sz[p] * hzz[p]);
            }
        }
    }
    for atom in 0..atom_count {
        for axis in 0..3 {
            let row = &forces[(atom * 3 + axis) * points..(atom * 3 + axis + 1) * points];
            gradient[atom][axis] += row.iter().sum::<f64>();
            if partition.is_some() {
                for p in 0..points {
                    gradient[grid.owners()[start + p]][axis] -= row[p];
                }
            }
        }
    }
    record_uks_xc_phase(profile, 3, &mut clock);
    if let Some(partition) = partition {
        let mut scratch = BeckeGradientScratch::new(atom_count);
        let mut dw = vec![[0.0; 3]; atom_count];
        for p in 0..points {
            let global = start + p;
            partition.owner_weight_gradient(
                grid.point(global),
                grid.owners()[global],
                &mut scratch,
                &mut dw,
            );
            let factor = grid.base_weights()[global] * outputs[p].energy_density;
            for atom in 0..atom_count {
                for axis in 0..3 {
                    gradient[atom][axis] += factor * dw[atom][axis];
                }
            }
        }
    }
    record_uks_xc_phase(profile, 4, &mut clock);
    Ok(gradient)
}

/// A screened density, optionally applied as C_occ C_occ^T. Factors are
/// supplied only after the fitted-gradient reference has validated each
/// spin projector; arbitrary frozen/legacy densities keep the dense path.
enum GradientDensity {
    Dense(Array2<f64>),
    Occupied(Array2<f64>),
}

impl GradientDensity {
    fn new(
        density: &Array2<f64>,
        active: &[usize],
        orbitals: Option<(&Array2<f64>, usize)>,
    ) -> Self {
        let n = active.len();
        if let Some((c, occupied)) = orbitals.filter(|(_, occupied)| *occupied <= n / 3) {
            Self::Occupied(Array2::from_shape_fn((n, occupied), |(i, j)| {
                c[(active[i], j)]
            }))
        } else {
            Self::Dense(Array2::from_shape_fn((n, n), |(i, j)| {
                density[(active[i], active[j])]
            }))
        }
    }

    fn apply(&self, linalg: &LinAlg, values: &Array2<f64>) -> Array2<f64> {
        match self {
            Self::Dense(p) => linalg.matmul(p, values),
            Self::Occupied(c) => {
                if c.ncols() == 0 {
                    return Array2::zeros(values.dim());
                }
                let mut orbitals = Array2::zeros((c.ncols(), values.ncols()));
                crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed(
                    c.nrows(),
                    c.ncols(),
                    values.ncols(),
                    c.as_slice().unwrap(),
                    values.as_slice().unwrap(),
                    orbitals.as_slice_mut().unwrap(),
                );
                linalg.matmul(c, &orbitals)
            }
        }
    }
}

fn build_mgga_xc_gradient<F: MggaFunctional>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
) -> Result<Vec<[f64; 3]>> {
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let nao = basis.number_of_aos();
    if alpha_density.dim() != (nao, nao) || beta_density.dim() != (nao, nao) {
        bail!("UKS meta-GGA XC gradient densities do not match the AO basis");
    }
    let ao_atoms = basis.ao_atom_indices();
    let _blas_guard = SingleThreadedBlas::acquire();
    let partials = mgga_grid_ranges(grid.len())
        .par_iter()
        .map(|&(start, end)| {
            mgga_gradient_batch(
                &basis,
                grid,
                functional,
                alpha_density,
                beta_density,
                &ao_atoms,
                atom_count,
                start,
                end,
                partition,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(sum_gradients(atom_count, partials))
}

/// Spin-resolved tau-meta-GGA XC gradient from one screened grid batch.
/// Alpha and beta channels share AO values but retain independent density,
/// sigma-chain-rule, tau-potential, and atom-force contractions.
#[allow(clippy::too_many_arguments)]
fn mgga_gradient_batch<F: MggaFunctional>(
    basis: &PreparedAoBasis,
    grid: &MolecularGrid,
    functional: &F,
    alpha_density: &Array2<f64>,
    beta_density: &Array2<f64>,
    ao_atoms: &[usize],
    atom_count: usize,
    start: usize,
    end: usize,
    partition: Option<&BeckePartition>,
) -> Result<Vec<[f64; 3]>> {
    let points = end - start;
    let mut gradient = vec![[0.0; 3]; atom_count];
    let (ao_map, ao) = basis.evaluate_compact_batch_with_hessian(grid.batch(start..end));
    let local = active_ao_indices(&[
        &ao.values,
        &ao.gradient[0],
        &ao.gradient[1],
        &ao.gradient[2],
        &ao.hessian[0],
        &ao.hessian[1],
        &ao.hessian[2],
        &ao.hessian[3],
        &ao.hessian[4],
        &ao.hessian[5],
    ]);
    if local.is_empty() {
        return Ok(gradient);
    }
    let active = local.iter().map(|&i| ao_map[i]).collect::<Vec<_>>();
    let retained = active.len();
    let AoValuesGradientAndHessian {
        values,
        gradient: ao_gradient,
        hessian: ao_hessian,
    } = if local.len() == ao.values.nrows() {
        ao
    } else {
        AoValuesGradientAndHessian {
            values: ao.values.select(Axis(0), &local),
            gradient: std::array::from_fn(|axis| ao.gradient[axis].select(Axis(0), &local)),
            hessian: std::array::from_fn(|component| ao.hessian[component].select(Axis(0), &local)),
        }
    };
    let alpha = Array2::from_shape_fn((retained, retained), |(row, column)| {
        alpha_density[(active[row], active[column])]
    });
    let beta = Array2::from_shape_fn((retained, retained), |(row, column)| {
        beta_density[(active[row], active[column])]
    });
    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the UKS meta-GGA gradient")?;
    let c_alpha = linalg.matmul(&alpha, &values);
    let c_beta = linalg.matmul(&beta, &values);
    let d_alpha: [Array2<f64>; 3] =
        std::array::from_fn(|axis| linalg.matmul(&alpha, &ao_gradient[axis]));
    let d_beta: [Array2<f64>; 3] =
        std::array::from_fn(|axis| linalg.matmul(&beta, &ao_gradient[axis]));

    let mut rho_alpha = vec![0.0; points];
    let mut rho_beta = vec![0.0; points];
    let mut grad_alpha: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; points]);
    let mut grad_beta: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; points]);
    let mut tau_alpha = vec![0.0; points];
    let mut tau_beta = vec![0.0; points];
    let v = values.as_slice().unwrap();
    let ca = c_alpha.as_slice().unwrap();
    let cb = c_beta.as_slice().unwrap();
    let gradients = ao_gradient.each_ref().map(|a| a.as_slice().unwrap());
    let hessians = ao_hessian.each_ref().map(|a| a.as_slice().unwrap());
    let da = d_alpha.each_ref().map(|a| a.as_slice().unwrap());
    let db = d_beta.each_ref().map(|a| a.as_slice().unwrap());
    for mu in 0..retained {
        let range = mu * points..(mu + 1) * points;
        let (v, ca, cb) = (&v[range.clone()], &ca[range.clone()], &cb[range.clone()]);
        let [gx, gy, gz] = gradients.map(|g| &g[range.clone()]);
        let [dax, day, daz] = da.map(|g| &g[range.clone()]);
        let [dbx, dby, dbz] = db.map(|g| &g[range.clone()]);
        for point in 0..points {
            rho_alpha[point] += v[point] * ca[point];
            rho_beta[point] += v[point] * cb[point];
            grad_alpha[0][point] += gx[point] * ca[point];
            grad_alpha[1][point] += gy[point] * ca[point];
            grad_alpha[2][point] += gz[point] * ca[point];
            grad_beta[0][point] += gx[point] * cb[point];
            grad_beta[1][point] += gy[point] * cb[point];
            grad_beta[2][point] += gz[point] * cb[point];
            tau_alpha[point] += 0.5 * gx[point] * dax[point];
            tau_alpha[point] += 0.5 * gy[point] * day[point];
            tau_alpha[point] += 0.5 * gz[point] * daz[point];
            tau_beta[point] += 0.5 * gx[point] * dbx[point];
            tau_beta[point] += 0.5 * gy[point] * dby[point];
            tau_beta[point] += 0.5 * gz[point] * dbz[point];
        }
    }
    let mut sigma_aa = vec![0.0; points];
    let mut sigma_ab = vec![0.0; points];
    let mut sigma_bb = vec![0.0; points];
    for point in 0..points {
        for (label, rho, tau) in [
            ("alpha", &mut rho_alpha[point], &mut tau_alpha[point]),
            ("beta", &mut rho_beta[point], &mut tau_beta[point]),
        ] {
            if *rho < -1.0e-10 || *tau < -1.0e-10 || !rho.is_finite() || !tau.is_finite() {
                bail!(
                    "UKS meta-GGA {label} gradient descriptors are invalid at point {}: rho={:.8e}, tau={:.8e}",
                    start + point,
                    *rho,
                    *tau
                );
            }
            *rho = rho.max(0.0);
            *tau = tau.max(0.0);
        }
        for axis in 0..3 {
            grad_alpha[axis][point] *= 2.0;
            grad_beta[axis][point] *= 2.0;
            sigma_aa[point] += grad_alpha[axis][point].powi(2);
            sigma_ab[point] += grad_alpha[axis][point] * grad_beta[axis][point];
            sigma_bb[point] += grad_beta[axis][point].powi(2);
        }
        if !sigma_aa[point].is_finite()
            || !sigma_ab[point].is_finite()
            || !sigma_bb[point].is_finite()
        {
            bail!(
                "UKS meta-GGA density-gradient invariant is non-finite at point {}",
                start + point
            );
        }
    }

    let mut outputs = vec![MggaOutput::default(); points];
    functional.evaluate_batch(
        &rho_alpha,
        &rho_beta,
        &sigma_aa,
        &sigma_ab,
        &sigma_bb,
        &tau_alpha,
        &tau_beta,
        &mut outputs,
    );

    // Contiguous atom/axis/point rows avoid an irregular owner scatter in
    // every AO contraction. Translate grid owners once after both spins.
    let mut forces = vec![0.0; atom_count * 3 * points];
    for (c0, d0, alpha_spin) in [(ca, da, true), (cb, db, false)] {
        let mut s_val = vec![0.0; points];
        let mut s_grad: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; points]);
        let mut s_tau = vec![0.0; points];
        for point in 0..points {
            let output = outputs[point];
            let weight = grid.weights()[start + point];
            let potential = if alpha_spin {
                output.potential_alpha
            } else {
                output.potential_beta
            };
            let tau_potential = if alpha_spin {
                output.potential_tau_alpha
            } else {
                output.potential_tau_beta
            };
            if !potential.is_finite() || !tau_potential.is_finite() {
                bail!(
                    "UKS meta-GGA functional derivative is non-finite at point {}",
                    start + point
                );
            }
            s_val[point] = -2.0 * weight * potential;
            s_tau[point] = -weight * tau_potential;
            for axis in 0..3 {
                let conjugate_gradient = if alpha_spin {
                    2.0 * output.potential_sigma_aa * grad_alpha[axis][point]
                        + output.potential_sigma_ab * grad_beta[axis][point]
                } else {
                    2.0 * output.potential_sigma_bb * grad_beta[axis][point]
                        + output.potential_sigma_ab * grad_alpha[axis][point]
                };
                if !conjugate_gradient.is_finite() {
                    bail!(
                        "UKS meta-GGA sigma derivative is non-finite at point {}",
                        start + point
                    );
                }
                s_grad[axis][point] = -2.0 * weight * conjugate_gradient;
            }
        }

        for mu in 0..retained {
            let atom = ao_atoms[active[mu]];
            let range = mu * points..(mu + 1) * points;
            let c0 = &c0[range.clone()];
            let [gx, gy, gz] = gradients.map(|g| &g[range.clone()]);
            let [dx, dy, dz] = d0.map(|g| &g[range.clone()]);
            let [hxx, hxy, hxz, hyy, hyz, hzz] = hessians.map(|h| &h[range.clone()]);
            let block = &mut forces[atom * 3 * points..(atom + 1) * 3 * points];
            let (fx, rest) = block.split_at_mut(points);
            let (fy, fz) = rest.split_at_mut(points);
            for point in 0..points {
                let sx = s_grad[0][point];
                let sy = s_grad[1][point];
                let sz = s_grad[2][point];
                let c0_value = c0[point];
                let weighted_gradient = s_val[point] * c0_value
                    + sx * dx[point] + sy * dy[point] + sz * dz[point];
                let t = s_tau[point];
                fx[point] += gx[point] * weighted_gradient
                    + c0_value * (sx * hxx[point] + sy * hxy[point] + sz * hxz[point])
                    + t * (hxx[point] * dx[point] + hxy[point] * dy[point] + hxz[point] * dz[point]);
                fy[point] += gy[point] * weighted_gradient
                    + c0_value * (sx * hxy[point] + sy * hyy[point] + sz * hyz[point])
                    + t * (hxy[point] * dx[point] + hyy[point] * dy[point] + hyz[point] * dz[point]);
                fz[point] += gz[point] * weighted_gradient
                    + c0_value * (sx * hxz[point] + sy * hyz[point] + sz * hzz[point])
                    + t * (hxz[point] * dx[point] + hyz[point] * dy[point] + hzz[point] * dz[point]);
            }
        }
    }
    for atom in 0..atom_count {
        for axis in 0..3 {
            let row = &forces[(atom * 3 + axis) * points..(atom * 3 + axis + 1) * points];
            gradient[atom][axis] += row.iter().sum::<f64>();
            if partition.is_some() {
                for point in 0..points {
                    gradient[grid.owners()[start + point]][axis] -= row[point];
                }
            }
        }
    }
    if let Some(partition) = partition {
        let mut scratch = BeckeGradientScratch::new(atom_count);
        let mut dw = vec![[0.0; 3]; atom_count];
        for point in 0..points {
            let global = start + point;
            partition.owner_weight_gradient(
                grid.point(global),
                grid.owners()[global],
                &mut scratch,
                &mut dw,
            );
            let factor = grid.base_weights()[global] * outputs[point].energy_density;
            for atom in 0..atom_count {
                for axis in 0..3 {
                    gradient[atom][axis] += factor * dw[atom][axis];
                }
            }
        }
    }
    Ok(gradient)
}

fn grid_ranges(grid_len: usize) -> Vec<(usize, usize)> {
    (0..grid_len)
        .step_by(XC_GRADIENT_BATCH_POINTS)
        .map(|start| (start, (start + XC_GRADIENT_BATCH_POINTS).min(grid_len)))
        .collect()
}

fn mgga_grid_ranges(grid_len: usize) -> Vec<(usize, usize)> {
    let batch = match std::env::var("BEHEMOTH_EXPERIMENT_UKS_MGGA_GRAD_BATCH").as_deref() {
        Ok("64") => 64,
        Ok("128") => 128,
        Ok("256") => 256,
        _ if rayon::current_num_threads() >= 8 => 64,
        _ => XC_GRADIENT_BATCH_POINTS,
    };
    (0..grid_len)
        .step_by(batch)
        .map(|start| (start, (start + batch).min(grid_len)))
        .collect()
}

fn gga_grid_ranges(grid_len: usize) -> Vec<(usize, usize)> {
    // Eight-core TZVP measurements favor 64-point Hessian batches: the
    // smaller AO/derivative working set and tighter spatial support outweigh
    // additional batch overhead. Other thread counts retain their old size.
    let batch = match std::env::var("BEHEMOTH_EXPERIMENT_UKS_GRAD_BATCH").as_deref() {
        Ok("64") => 64,
        Ok("128") => 128,
        Ok("256") => 256,
        _ if rayon::current_num_threads() >= 8 => 64,
        _ => XC_GRADIENT_BATCH_POINTS,
    };
    (0..grid_len)
        .step_by(batch)
        .map(|start| (start, (start + batch).min(grid_len)))
        .collect()
}

fn sum_gradients(atom_count: usize, partials: Vec<Vec<[f64; 3]>>) -> Vec<[f64; 3]> {
    let mut gradient = vec![[0.0; 3]; atom_count];
    for partial in partials {
        for atom in 0..atom_count {
            for axis in 0..3 {
                gradient[atom][axis] += partial[atom][axis];
            }
        }
    }
    gradient
}

fn print_gradient(molecule: &Molecule, functional_name: &str, result: &UksGradientResult) {
    println!();
    println!("Analytical UKS ({functional_name}) nuclear gradient");
    println!("Units: Hartree/bohr");
    println!("--------------------------------------------------------------------------");
    println!(" Atom  Element             X                  Y                  Z");
    println!("--------------------------------------------------------------------------");
    for (atom, components) in result.gradient.iter().enumerate() {
        println!(
            "{:5}  {:>7}  {:18.10e} {:18.10e} {:18.10e}",
            atom + 1,
            molecule.atom[atom].element,
            components[0],
            components[1],
            components[2]
        );
    }
    println!("--------------------------------------------------------------------------");
    println!();
    println!(
        "Maximum component:                 {:14.6e} Hartree/bohr",
        result.maximum_component()
    );
    println!(
        "Complete gradient time:            {:14.6} s",
        result.gradient_seconds
    );
    for (label, seconds) in [
        (
            "One-electron gradient time",
            result.one_electron_gradient_seconds,
        ),
        (
            "Two-electron ERI gradient time",
            result.two_electron_gradient_seconds,
        ),
        (
            "Exchange-correlation gradient time",
            result.xc_gradient_seconds,
        ),
        ("Pulay overlap gradient time", result.pulay_gradient_seconds),
        (
            "Nuclear repulsion gradient time",
            result.nuclear_repulsion_gradient_seconds,
        ),
    ] {
        println!("{label}: {seconds:.6} s");
    }
    if result.grid_response_fused {
        println!("XC grid response: fused into XC gradient");
    } else {
        println!(
            "XC grid response time: {:.6} s",
            result.grid_response_seconds
        );
    }
    if let Some(t) = &result.rijk_gradient_timings {
        println!(
            "RI gradient additional setup time: {:.6} s",
            t.setup_seconds
        );
        println!("RI density projection time: {:.6} s", t.projection_seconds);
        println!(
            "RI occupied transform time: {:.6} s",
            t.occupied_transform_seconds
        );
        println!(
            "RI gradient metric solve time: {:.6} s",
            t.metric_solve_seconds
        );
        println!("RI metric adjoint time: {:.6} s", t.metric_adjoint_seconds);
        println!(
            "RI three-center adjoint time: {:.6} s",
            t.three_center_adjoint_seconds
        );
        println!(
            "RI three-center derivative time: {:.6} s",
            t.three_center_derivative_seconds
        );
        println!(
            "RI metric derivative time: {:.6} s",
            t.metric_derivative_seconds
        );
        println!("RI auxiliary functions: {}", t.auxiliary_functions);
        println!("RI metric rank: {}", t.metric_rank);
    }
    println!(
        "UKS plus gradient wall time:       {:14.6} s",
        result.wall_time_seconds
    );
    println!();
}

impl Molecule {
    pub fn density_functional_unrestricted_gradient(
        &mut self,
        options: &RksOptions,
    ) -> Result<UksGradientResult> {
        unrestricted_kohn_sham_lda_gradient(self, options)
    }

    pub fn density_functional_unrestricted_gga_gradient<F: GgaFunctional + 'static>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
    ) -> Result<UksGradientResult> {
        unrestricted_kohn_sham_gga_gradient(self, options, functional, functional_name)
    }

    pub fn density_functional_unrestricted_hybrid_gga_gradient<F: GgaFunctional + 'static>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
        exact_exchange_fraction: f64,
    ) -> Result<UksGradientResult> {
        unrestricted_kohn_sham_hybrid_gga_gradient(
            self,
            options,
            functional,
            functional_name,
            exact_exchange_fraction,
        )
    }

    pub fn density_functional_unrestricted_mgga_gradient<F: MggaFunctional + 'static>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
    ) -> Result<UksGradientResult> {
        unrestricted_kohn_sham_mgga_gradient(self, options, functional, functional_name)
    }

    pub fn density_functional_unrestricted_hybrid_mgga_gradient<F: MggaFunctional + 'static>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
        exact_exchange_fraction: f64,
    ) -> Result<UksGradientResult> {
        unrestricted_kohn_sham_hybrid_mgga_gradient(
            self,
            options,
            functional,
            functional_name,
            exact_exchange_fraction,
        )
    }

    #[cfg(feature = "libxc")]
    pub fn density_functional_unrestricted_libxc_gradient(
        &mut self,
        options: &RksOptions,
        spec: &str,
    ) -> Result<UksGradientResult> {
        use super::super::functionals::{
            libxc_semilocal_family, LibxcAssembledGga, LibxcAssembledHybridMgga, LibxcAssembledLda,
            LibxcAssembledMgga, LibxcHybridGga, LibxcSemilocalFamily,
        };
        // Resolve names identically for an energy, an analytical force
        // and a Hessian stencil. This also handles assembled M11-like XC.
        let recipe = options.functional_display_name.as_deref()
            .and_then(super::super::range_separated_methods::resolve)
            .or_else(|| super::super::range_separated_methods::resolve(spec));
        let spec = recipe.map_or(spec, |r| r.libxc);
        match libxc_semilocal_family(spec)? {
            LibxcSemilocalFamily::Lda => {
                let functional = LibxcAssembledLda::parse(spec)?;
                let name = options.display_functional_name(functional.name());
                unrestricted_kohn_sham_lda_gradient_with_functional(self, options, functional, name)
            }
            LibxcSemilocalFamily::Gga => {
                let functional = LibxcAssembledGga::parse(spec)?;
                let name = options.display_functional_name(functional.name());
                unrestricted_kohn_sham_gga_gradient(self, options, functional, name)
            }
            LibxcSemilocalFamily::HybridGga => {
                let functional = LibxcHybridGga::new_for_scf(spec)?;
                if let Some(kernel)=functional.range_separation() {
                    let mut configured=options.clone();
                    // Re-resolving the shared LibXC identifier here
                    // would reinstate VV10 on wB97X-D3BJ and wB97X-D4.
                    if let Some(recipe) = recipe {
                        recipe.configure(&mut configured)?;
                    }
                    configured.nonlocal_correlation = if configured.nonlocal.enabled {
                        functional.vv10_parameters()?
                    } else { None };
                    let name=configured.display_functional_name(functional.name()).to_string();
                    let scf_functional=functional.clone();
                    let started=Instant::now();
                    // Use the ordinary derivative-ready UKS convergence
                    // contract and retain the exact grid prepared during SCF.
                    let (uks,prepared)=super::scf::run_uks_with_range_separation(
                        self,&configured,&name,functional.exact_exchange_fraction(),true,None,None,None,
                        |molecule,grid,memory_mb| Ok(Box::new(PreparedGgaXcIntegrator::new_unrestricted(
                            molecule,configured.basis_representation,grid,scf_functional.clone(),memory_mb,
                        )?)),Some(kernel),
                    )?;
                    let mut result=uks_gga_gradient_from_result(self,uks,&configured,&functional,prepared)?;
                    result.wall_time_seconds=started.elapsed().as_secs_f64();
                    if configured.verbosity>0 {print_gradient(self,&name,&result);}
                    return Ok(result);
                }
                let functional = LibxcHybridGga::new(spec)?;
                let name = options.display_functional_name(functional.name());
                let exact_exchange_fraction = functional.exact_exchange_fraction();
                unrestricted_kohn_sham_hybrid_gga_gradient(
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
                unrestricted_kohn_sham_mgga_gradient(self, options, functional, name)
            }
            LibxcSemilocalFamily::HybridMgga => {
                let functional = LibxcAssembledHybridMgga::parse_for_scf(spec)?;
                let exact_exchange_fraction = functional.exact_exchange_fraction();
                if let Some(kernel) = functional.range_separation() {
                    anyhow::ensure!(options.range_cholesky_threshold.is_none(),
                        "Cholesky range-separated gradients are unavailable");
                    let mut configured = options.clone();
                    if let Some(recipe) = recipe {
                        recipe.configure(&mut configured)?;
                    }
                    configured.nonlocal_correlation = if configured.nonlocal.enabled {
                        functional.vv10_parameters()?
                    } else { None };
                    let name = configured.display_functional_name(functional.name());
                    let start = Instant::now();
                    let (uks, prepared) = super::scf::run_uks_with_range_separation(
                        self, &configured, name, exact_exchange_fraction, true, None, None, None,
                        |molecule, grid, memory_mb| Ok(Box::new(PreparedMggaXcIntegrator::new(
                            molecule, configured.basis_representation, grid, functional.clone(), memory_mb,
                        )?)), Some(kernel),
                    )?;
                    let mut result = uks_mgga_gradient_from_result(
                        self, uks, &configured, &functional, prepared,
                    )?;
                    result.wall_time_seconds = start.elapsed().as_secs_f64();
                    if configured.verbosity > 0 {
                        print_gradient(self, name, &result);
                    }
                    return Ok(result);
                }
                anyhow::ensure!(functional.vv10_parameters()?.is_none(),
                    "global hybrid meta-GGA with VV10 is unavailable");
                let name = options.display_functional_name(functional.name());
                unrestricted_kohn_sham_hybrid_mgga_gradient(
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
    /// (see `Pbeh3cGga`), followed by its analytical nuclear gradient.
    #[cfg(feature = "libxc")]
    pub fn density_functional_unrestricted_pbeh_3c_gradient(
        &mut self,
        options: &RksOptions,
    ) -> Result<UksGradientResult> {
        use super::super::functionals::Pbeh3cGga;
        let functional = Pbeh3cGga::new()?;
        let name = options.display_functional_name("PBEh-3c");
        unrestricted_kohn_sham_hybrid_gga_gradient(
            self,
            options,
            functional,
            name,
            Pbeh3cGga::EXACT_EXCHANGE_FRACTION,
        )
    }
}
