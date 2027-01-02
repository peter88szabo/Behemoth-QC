//! Self-consistent restricted Kohn-Sham driver for local-density functionals.
//!
//! Every energy is evaluated from J, E_xc, and V_xc belonging to the same
//! spin-summed output density. Pulay DIIS accelerates only the matrix used for
//! diagonalization; it is never substituted into the energy functional.

use std::time::Instant;

mod corrected_grid;

#[cfg(all(test, feature = "libxc"))]
mod grid_compression;

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Array4};

use crate::correlation::rijk::RiJkProvider;
use crate::dispersion::{evaluate_molecular_corrections, MolecularCorrectionResult};
use crate::hamiltonian::hartree_fock::{
    build_initial_density, RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::lowdin_gendiag::lowdin_orthogonalizer_divide_conquer as lowdin_orthogonalizer;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use super::direct_fallback::run_rks_scf;
use crate::solver::restricted_scf::RestrictedScfBuild;
use crate::utils::calculation_output::{
    print_molecular_integral_timings, MolecularIntegralTimings,
};

use super::super::coulomb::CoulombBuild;
use super::super::direct_fock::{
    fock_build, prepare_rijk_start, reserved_start_bytes, uses_direct_fock, DirectDftFock, ExactTwoElectron,
};
use super::super::functionals::{
    GgaFunctional, LdaFunctional, LdaFunctionalChoice, MggaFunctional, Pbe,
};
use super::super::gga_xc_integrator::PreparedGgaXcIntegrator;
use super::super::mgga_xc_integrator::PreparedMggaXcIntegrator;
use super::super::molecular_grid::MolecularGrid;
use super::super::xc_integrator::{PreparedXcIntegrator, XcIntegrationResult};
use super::gradient_reference::{FunctionalIdentity, GradientReference};
use super::matrices::{density_operator_energy, nuclear_repulsion_energy};
use super::options::{DftTwoElectronMode, RksOptions};
use super::output::{print_header, print_iteration, print_result};
use super::result::{FittedExchangeReference, RksIteration, RksResult, RksTimings};

/// Density-dependent matrices and energies produced by one exact RKS build.
pub(super) struct KohnShamBuild {
    nonlocal_correlation_energy: f64,
    coulomb: Option<CoulombBuild>,
    xc_matrix: Array2<f64>,
    pub(super) kohn_sham_matrix: Array2<f64>,
    two_electron_energy: f64,
    xc_energy: f64,
    pub(super) electronic_energy: f64,
    integrated_electron_count: f64,
}

/// Runs the selected production or explicitly requested legacy LDA method.
pub fn restricted_kohn_sham_lda(
    molecule: &mut Molecule,
    options: &RksOptions,
) -> Result<RksResult> {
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
            let name = options.functional.name();
            return restricted_kohn_sham_lda_with_functional(molecule, options, functional, name);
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
    restricted_kohn_sham_lda_with_functional(
        molecule,
        options,
        options.functional,
        options.functional.name(),
    )
}

/// Runs a closed-shell local-density restricted Kohn-Sham calculation.
pub fn restricted_kohn_sham_lda_with_functional<F: LdaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<RksResult> {
    restricted_kohn_sham_lda_with_prepared_rijk(molecule, options, functional, functional_name)
        .map(|(result, _)| result)
}

/// Retain the SCF fitting domain and the exact quadrature for the combined
/// analytical LDA gradient, including geometry-dependent shell pruning.
pub(crate) fn restricted_kohn_sham_lda_with_prepared_rijk<F: LdaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<(RksResult, PreparedRksGradient)> {
    let calculation_start = Instant::now();
    options.validate()?;
    anyhow::ensure!(options.range_cholesky_threshold.is_none(), "Cholesky DFT currently requires a range-separated functional");
    if molecule.multi != 1 {
        bail!("restricted closed-shell Kohn-Sham requires multiplicity one");
    }
    let electron_count = molecule.electron_count()?;
    if electron_count == 0 || electron_count % 2 != 0 {
        bail!("restricted closed-shell Kohn-Sham requires a positive even electron count");
    }

    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian_aos = molecule.ao_data_flat.len();
    if cartesian_aos == 0 {
        bail!("RKS requires a molecular basis");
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
    let occupied_orbitals = electron_count / 2;
    if occupied_orbitals > number_of_aos {
        bail!("RKS occupation exceeds the molecular AO dimension");
    }

    let memory_budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    let direct_run = uses_direct_fock(options, number_of_aos, false)?;
    let packed_bytes = match options.two_electron_mode {
        _ if direct_run => reserved_start_bytes(molecule, options, &memory_budget),
        DftTwoElectronMode::Exact => {
            packed_eri_bytes(number_of_aos).context("RKS packed ERI storage size overflow")?
        }
        DftTwoElectronMode::Rijk(_) => 0,
    };
    if packed_bytes >= memory_budget.max_bytes() {
        bail!(
            "RKS packed ERIs require {} MiB but max_memory_mb is {}; increase the memory, or use \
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
    crate::hamiltonian::hartree_fock::uniform_field::add_uniform_field(molecule, spherical_basis.as_ref(), &mut core_hamiltonian)?;
    let embedding = crate::embedding::prepare_scf(
        molecule,
        options.basis_representation,
        &mut core_hamiltonian,
    )?;
    let basis_transformation_seconds = basis_transformation_start.elapsed().as_secs_f64();
    timings.one_electron_integral_seconds = one_electron_start.elapsed().as_secs_f64();

    let eri_start = Instant::now();
    let packed_eris = (matches!(options.two_electron_mode, DftTwoElectronMode::Exact) && !direct_run)
        .then(|| build_packed_eris(molecule, options, spherical_basis.is_some()))
        .transpose()?;
    let ri_jk = prepare_rijk(molecule, options)?;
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
    timings.molecular_grid_seconds = grid_start.elapsed().as_secs_f64();
    let remaining_bytes = memory_budget.remaining_after(packed_bytes);
    let remaining_mb = (remaining_bytes / (1024 * 1024)).max(1);
    let gradient_reference = GradientReference::new(
        molecule, options, &grid, FunctionalIdentity::lda(&functional),
        0.0, None, None,
    );
    let (remaining_mb, auxiliary_mb) = corrected_grid::split_budget(remaining_mb, options)?;
    let xc_integrator = PreparedXcIntegrator::new(
        molecule,
        options.basis_representation,
        grid,
        functional,
        remaining_mb,
    )?;
    timings.ao_grid_preparation_seconds = xc_integrator.ao_preparation_seconds();
    let grid_points = xc_integrator.grid_point_count();

    let rijk_start = direct.as_ref().and_then(|_| prepare_rijk_start(molecule, options));
    if options.verbosity > 0 {
        print_header(
            electron_count,
            occupied_orbitals,
            number_of_aos,
            grid_points,
            xc_integrator.has_cached_ao_values(),
            functional_name,
            options,
            &fock_build(options, direct.is_some(), rijk_start.is_some(), false),
        );
    }

    let linalg =
        LinAlg::new(Backend::Auto).context("failed to initialize linear algebra for RKS")?;
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("failed to construct the RKS Löwdin orthogonalizer")?;
    let initial_start = Instant::now();
    let guess_options = RhfOptions {
        basis_representation: options.basis_representation,
        initial_guess: options.initial_guess,
        initial_guess_minimal_basis: options.initial_guess_minimal_basis.clone(),
        overlap_eigenvalue_floor: options.overlap_eigenvalue_floor,
        ..RhfOptions::default()
    };
    // A supplied or extrapolated density is already in the representation the
    // SCF solves in, so it skips both the Cartesian construction below and the
    // projection that follows it. During dynamics this is where the previous
    // steps enter: it is the only point that knows the new geometry's overlap,
    // which the prediction needs.
    let extrapolated = match options.initial_density.as_ref() {
        Some(density) => Some(density.clone()),
        None => crate::moldyn::scf_guess::hook::predict(
            molecule,
            &overlap,
            &orthogonalizer,
            occupied_orbitals,
        )?,
    };
    let density = if let Some(density) = extrapolated {
        let n = overlap.nrows();
        anyhow::ensure!(
            density.dim() == (n, n),
            "the starting density is {:?} but the basis has {n} functions",
            density.dim()
        );
        density
    } else if let Some(basis) = &spherical_basis {
        let cartesian_orthogonalizer =
            lowdin_orthogonalizer(&cartesian_overlap, options.overlap_eigenvalue_floor)
                .context("failed to construct the Cartesian RKS initial-guess orthogonalizer")?;
        let cartesian_density = build_initial_density(
            molecule,
            &cartesian_overlap,
            &cartesian_core,
            &cartesian_orthogonalizer,
            electron_count,
            &guess_options,
        )
        .with_context(|| {
            format!(
                "failed to construct the {} spherical RKS initial guess",
                options.initial_guess.name()
            )
        })?;
        basis.project_initial_density(&cartesian_density, &overlap, electron_count)?
    } else {
        build_initial_density(
            molecule,
            &overlap,
            &core_hamiltonian,
            &orthogonalizer,
            electron_count,
            &guess_options,
        )
        .with_context(|| {
            format!(
                "failed to construct the {} RKS initial guess",
                options.initial_guess.name()
            )
        })?
    };
    timings.initial_guess_seconds = initial_start.elapsed().as_secs_f64();

    let nuclear_repulsion = nuclear_repulsion_energy(molecule)?
        + crate::hamiltonian::hartree_fock::uniform_field::nuclear_uniform_field_energy(molecule)
        + embedding.as_ref().map_or(0.0, |field| field.nuclear_energy());
    let scf_start = Instant::now();
    let mut history = Vec::with_capacity(options.max_iterations);
    let exact = ExactTwoElectron::select(packed_eris.as_ref(), direct.as_ref());
    let scf = corrected_grid::run(
        &linalg,
        &overlap,
        &orthogonalizer,
        occupied_orbitals,
        density,
        nuclear_repulsion,
        options,
        direct.as_ref(),
        rijk_start,
        molecule,
        &xc_integrator,
        auxiliary_mb,
        &mut timings,
        &mut history,
        |input, start_fit, integration, clock| {
            build_kohn_sham(
                molecule,
                input.density,
                input.molecular_orbitals,
                input.occupied_orbitals,
                &core_hamiltonian,
                exact,
                start_fit.or(ri_jk.as_ref()),
                integration,
                clock,
            )
        },
    )?;
    if let (Some(_), Some(last)) = (&direct, history.last_mut()) {
        // The complete rebuild at convergence supersedes the last increment.
        last.total_energy = scf.total_energy;
        last.electronic_energy = scf.electronic_energy;
    }
    timings.fock_diagonalization_seconds = scf.diagonalization_seconds;
    timings.scf_residual_seconds = scf.residual_seconds;
    timings.scf_acceleration_seconds = scf.acceleration_seconds;
    timings.scf_density_seconds = scf.density_seconds;
    timings.scf_seconds = scf_start.elapsed().as_secs_f64();
    timings.total_seconds = calculation_start.elapsed().as_secs_f64();
    store_wavefunction(
        molecule,
        scf.total_energy,
        occupied_orbitals,
        &scf.orbital_energies,
        &scf.molecular_orbitals,
    );
    let final_build = scf.final_build.method_data;
    let final_coulomb = final_build
        .coulomb
        .expect("a pure RKS build always retains its Coulomb result");
    let mut result = RksResult {
        range_separation: None,
        gradient_reference,
        embedding,
        basis_representation: options.basis_representation,
        converged: true,
        total_energy: scf.total_energy,
        electronic_energy: scf.electronic_energy,
        nuclear_repulsion_energy: nuclear_repulsion,
        coulomb_energy: final_coulomb.energy,
        exact_exchange_fraction: 0.0,
        exact_exchange_energy: 0.0,
        xc_energy: final_build.xc_energy,
        nonlocal_correlation_energy: final_build.nonlocal_correlation_energy,
        molecular_corrections: MolecularCorrectionResult::default(),
        occupied_orbitals,
        orbital_energies: scf.orbital_energies,
        molecular_orbitals: scf.molecular_orbitals,
        density: scf.density,
        core_hamiltonian,
        overlap,
        coulomb_matrix: final_coulomb.matrix,
        xc_matrix: final_build.xc_matrix,
        kohn_sham_matrix: final_build.kohn_sham_matrix,
        packed_ao_electron_repulsion_integrals: packed_eris,
        fitted_exchange_reference: None,
        iterations: history.len(),
        grid_points,
        integrated_electron_count: final_build.integrated_electron_count,
        history,
        timings,
    };
    cache_fitted_exchange_reference(molecule, options, ri_jk.as_ref(), &mut result)?;
    add_molecular_corrections(molecule, options, &mut result)?;
    if options.verbosity > 0 {
        print_result(&result);
    }
    Ok((result, PreparedRksGradient { provider: ri_jk, grid: xc_integrator.into_grid() }))
}

/// Runs a closed-shell PBE generalized-gradient restricted Kohn-Sham calculation.
///
/// This mirrors `restricted_kohn_sham_lda` exactly except for the functional
/// layer: PBE needs the density gradient, so it is integrated by
/// `PreparedGgaXcIntegrator` instead of `PreparedXcIntegrator`. Every other
/// stage -- one-electron integrals, packed ERIs, the molecular grid, the
/// initial guess, and the shared restricted SCF solver -- is the identical
/// code used by the LDA driver. `options.functional` is not read here: PBE is
/// presently the only generalized-gradient choice, so no selector is needed
/// yet, exactly as `LdaFunctionalChoice` was introduced only once a second
/// LDA parameterization existed.
///
/// The orbital-factored density shortcut used by the LDA path is not yet
/// implemented for the gradient integrator, so every iteration here uses the
/// ordinary AO-density contraction. This is a correctness-preserving
/// simplification, not an approximation: the same identical density enters
/// the energy and potential either way.
/// PBE is Behemoth's own hand-derived, independently validated GGA. This
/// thin wrapper keeps its established name and signature; every other GGA
/// functional (including ones assembled from LibXC) reaches the same
/// self-consistent driver through `restricted_kohn_sham_gga`.
pub fn restricted_kohn_sham_pbe(
    molecule: &mut Molecule,
    options: &RksOptions,
) -> Result<RksResult> {
    restricted_kohn_sham_gga(molecule, options, Pbe, "PBE-GGA")
}

/// Restricted closed-shell Kohn-Sham with an arbitrary generalized-gradient
/// functional. `functional_name` is used only for the calculation header and
/// summary; it does not affect the physics.
pub fn restricted_kohn_sham_gga<F: GgaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<RksResult> {
    restricted_kohn_sham_gga_with_prepared_rijk(molecule, options, functional, functional_name)
        .map(|(result, _)| result)
}

pub(crate) struct PreparedRksGradient {
    pub(crate) provider: Option<RiJkProvider>,
    pub(crate) grid: MolecularGrid,
}

/// Retains the fitting domain and quadrature for the analytical GGA gradient.
pub(crate) fn restricted_kohn_sham_gga_with_prepared_rijk<F: GgaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<(RksResult, PreparedRksGradient)> {
    restricted_kohn_sham_gga_with_exact_exchange(
        molecule,
        options,
        functional,
        functional_name,
        0.0,
        None,
    )
}

/// Restricted global-hybrid GGA with a full-range exact-exchange fraction.
pub fn restricted_kohn_sham_hybrid_gga<F: GgaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<RksResult> {
    restricted_kohn_sham_hybrid_gga_with_prepared_rijk(
        molecule, options, functional, functional_name, exact_exchange_fraction,
    ).map(|(result, _)| result)
}

/// Retains the same fitting domain and grid for the hybrid analytical gradient.
pub(crate) fn restricted_kohn_sham_hybrid_gga_with_prepared_rijk<F: GgaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<(RksResult, PreparedRksGradient)> {
    if !exact_exchange_fraction.is_finite() || exact_exchange_fraction <= 0.0
        || exact_exchange_fraction > 1.0 {
        bail!("a global-hybrid RKS calculation requires an exact-exchange fraction in (0, 1]");
    }
    restricted_kohn_sham_gga_with_exact_exchange(
        molecule,
        options,
        functional,
        functional_name,
        exact_exchange_fraction,
        None,
    )
}

/// Restricted erf-separated hybrid SCF. The functional supplies the already
/// mixed semilocal XC density; `kernel` supplies its matching nonlocal exchange.
/// Full Coulomb J is retained. The energy and every Fock build use the same
/// weighted exchange ERIs, including direct-minimisation fallback evaluations.
pub fn restricted_kohn_sham_range_separated_gga<F: GgaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    kernel: crate::integrals::range_separated::CoulombKernel,
) -> Result<RksResult> {
    let crate::integrals::range_separated::CoulombKernel::Separated { short_range, .. } = kernel
    else {
        bail!("range-separated SCF requires an explicit separated kernel");
    };
    restricted_kohn_sham_gga_with_exact_exchange(
        molecule,
        options,
        functional,
        functional_name,
        short_range,
        Some(kernel),
    )
    .map(|(result, _)| result)
}

fn restricted_kohn_sham_gga_with_exact_exchange<F: GgaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
    range_separation: Option<crate::integrals::range_separated::CoulombKernel>,
) -> Result<(RksResult, PreparedRksGradient)> {
    let calculation_start = Instant::now();
    options.validate()?;
    anyhow::ensure!(range_separation.is_some() || options.range_cholesky_threshold.is_none(), "Cholesky DFT currently requires a range-separated functional");
    let use_factors=range_separation.is_some() && super::super::separated_integrals::factorized(options);
    if let Some(kernel) = range_separation {
        kernel.validate()?;
    }
    if molecule.multi != 1 {
        bail!("restricted closed-shell Kohn-Sham requires multiplicity one");
    }
    let electron_count = molecule.electron_count()?;
    if electron_count == 0 || electron_count % 2 != 0 {
        bail!("restricted closed-shell Kohn-Sham requires a positive even electron count");
    }

    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian_aos = molecule.ao_data_flat.len();
    if cartesian_aos == 0 {
        bail!("RKS requires a molecular basis");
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
    let occupied_orbitals = electron_count / 2;
    if occupied_orbitals > number_of_aos {
        bail!("RKS occupation exceeds the molecular AO dimension");
    }

    let memory_budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    let direct_run = uses_direct_fock(options, number_of_aos, range_separation.is_some())?;
    let packed_bytes = if direct_run {
        reserved_start_bytes(molecule, options, &memory_budget)
    } else if use_factors { memory_budget.max_bytes()/2 } else { match options.two_electron_mode {
        DftTwoElectronMode::Exact => {
            packed_eri_bytes(number_of_aos).context("RKS packed ERI storage size overflow")?
                .checked_mul(if range_separation.is_some() { 2 } else { 1 }).context("RKS range-separated ERI storage overflow")?
        }
        DftTwoElectronMode::Rijk(_) => 0,
    }};
    if packed_bytes >= memory_budget.max_bytes() {
        bail!(
            "RKS packed ERIs require {} MiB but max_memory_mb is {}; increase the memory, or use \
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
    crate::hamiltonian::hartree_fock::uniform_field::add_uniform_field(molecule, spherical_basis.as_ref(), &mut core_hamiltonian)?;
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
    let ri_jk = if range_separation.is_none() {prepare_rijk(molecule, options)?} else {None};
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
    // Preserve all quadrature tuples and match the integrator's batch size,
    // placing nearby points together so its products retain fewer AO rows.
    let grid = grid.spatially_ordered(super::super::gga_xc_integrator::preferred_gga_batch_points(number_of_aos));
    timings.molecular_grid_seconds = grid_start.elapsed().as_secs_f64();
    let remaining_bytes = memory_budget.remaining_after(packed_bytes);
    let nonlocal_integrator = options.nonlocal_correlation.map(|parameters| {
        anyhow::ensure!(range_separation.is_some(), "VV10 currently requires the separated ground-state adapter");
        super::super::vv10_integrator::PreparedVv10::new(molecule, options.basis_representation,
            &options.nonlocal, parameters, remaining_bytes)
    }).transpose()?;
    let nonlocal_bytes = nonlocal_integrator.as_ref().map_or(0, |v| v.reserved_bytes);
    let remaining_mb = ((remaining_bytes - nonlocal_bytes) / (1024 * 1024)).max(1);
    let gradient_reference = GradientReference::new(
        molecule, options, &grid, FunctionalIdentity::gga(&functional),
        exact_exchange_fraction, range_separation, nonlocal_integrator.as_ref(),
    );
    let (remaining_mb, auxiliary_mb) = corrected_grid::split_budget(remaining_mb, options)?;
    let xc_integrator = PreparedGgaXcIntegrator::new(
        molecule,
        options.basis_representation,
        grid,
        functional,
        remaining_mb,
    )?;
    timings.ao_grid_preparation_seconds = xc_integrator.ao_preparation_seconds();
    let grid_points = xc_integrator.grid_point_count();

    let rijk_start = direct.as_ref().and_then(|_| prepare_rijk_start(molecule, options));
    if options.verbosity > 0 {
        print_header(
            electron_count,
            occupied_orbitals,
            number_of_aos,
            grid_points,
            xc_integrator.has_cached_ao_values(),
            functional_name,
            options,
            &fock_build(options, direct.is_some(), rijk_start.is_some(), use_factors),
        );
    }

    let linalg =
        LinAlg::new(Backend::Auto).context("failed to initialize linear algebra for RKS")?;
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("failed to construct the RKS Löwdin orthogonalizer")?;
    let initial_start = Instant::now();
    let guess_options = RhfOptions {
        basis_representation: options.basis_representation,
        initial_guess: options.initial_guess,
        initial_guess_minimal_basis: options.initial_guess_minimal_basis.clone(),
        overlap_eigenvalue_floor: options.overlap_eigenvalue_floor,
        ..RhfOptions::default()
    };
    // A supplied or extrapolated density is already in the representation the
    // SCF solves in, so it skips both the Cartesian construction below and the
    // projection that follows it. During dynamics this is where the previous
    // steps enter: it is the only point that knows the new geometry's overlap,
    // which the prediction needs.
    let extrapolated = match options.initial_density.as_ref() {
        Some(density) => Some(density.clone()),
        None => crate::moldyn::scf_guess::hook::predict(
            molecule,
            &overlap,
            &orthogonalizer,
            occupied_orbitals,
        )?,
    };
    let density = if let Some(density) = extrapolated {
        let n = overlap.nrows();
        anyhow::ensure!(
            density.dim() == (n, n),
            "the starting density is {:?} but the basis has {n} functions",
            density.dim()
        );
        density
    } else if let Some(basis) = &spherical_basis {
        let cartesian_orthogonalizer =
            lowdin_orthogonalizer(&cartesian_overlap, options.overlap_eigenvalue_floor)
                .context("failed to construct the Cartesian RKS initial-guess orthogonalizer")?;
        let cartesian_density = build_initial_density(
            molecule,
            &cartesian_overlap,
            &cartesian_core,
            &cartesian_orthogonalizer,
            electron_count,
            &guess_options,
        )
        .with_context(|| {
            format!(
                "failed to construct the {} spherical RKS initial guess",
                options.initial_guess.name()
            )
        })?;
        basis.project_initial_density(&cartesian_density, &overlap, electron_count)?
    } else {
        build_initial_density(
            molecule,
            &overlap,
            &core_hamiltonian,
            &orthogonalizer,
            electron_count,
            &guess_options,
        )
        .with_context(|| {
            format!(
                "failed to construct the {} RKS initial guess",
                options.initial_guess.name()
            )
        })?
    };
    timings.initial_guess_seconds = initial_start.elapsed().as_secs_f64();

    let nuclear_repulsion = nuclear_repulsion_energy(molecule)?
        + crate::hamiltonian::hartree_fock::uniform_field::nuclear_uniform_field_energy(molecule)
        + embedding.as_ref().map_or(0.0, |field| field.nuclear_energy());
    let scf_start = Instant::now();
    let mut history = Vec::with_capacity(options.max_iterations);
    let exact = ExactTwoElectron::select(packed_eris.as_ref(), direct.as_ref());
    let scf = corrected_grid::run(
        &linalg,
        &overlap,
        &orthogonalizer,
        occupied_orbitals,
        density,
        nuclear_repulsion,
        options,
        direct.as_ref(),
        rijk_start,
        molecule,
        &xc_integrator,
        auxiliary_mb,
        &mut timings,
        &mut history,
        |input, start_fit, integration, clock| {
            build_kohn_sham_gga(
                molecule,
                input.density,
                input.molecular_orbitals,
                input.occupied_orbitals,
                &core_hamiltonian,
                exact,
                start_fit.or(ri_jk.as_ref()),
                integration,
                exact_exchange_fraction,
                clock,
                range_exchange_integrals.as_ref(),
                nonlocal_integrator.as_ref(),
            )
        },
    )?;
    if let (Some(_), Some(last)) = (&direct, history.last_mut()) {
        // The complete rebuild at convergence supersedes the last increment.
        last.total_energy = scf.total_energy;
        last.electronic_energy = scf.electronic_energy;
    }
    timings.fock_diagonalization_seconds = scf.diagonalization_seconds;
    timings.scf_residual_seconds = scf.residual_seconds;
    timings.scf_acceleration_seconds = scf.acceleration_seconds;
    timings.scf_density_seconds = scf.density_seconds;
    timings.scf_seconds = scf_start.elapsed().as_secs_f64();
    timings.total_seconds = calculation_start.elapsed().as_secs_f64();
    store_wavefunction(
        molecule,
        scf.total_energy,
        occupied_orbitals,
        &scf.orbital_energies,
        &scf.molecular_orbitals,
    );
    let final_build = scf.final_build.method_data;
    let final_coulomb = if let Some(coulomb) = final_build.coulomb {
        coulomb
    } else {
        let coulomb_start = Instant::now();
        let coulomb = exact
            .context("final exact RKS Coulomb build requires four-centre integrals")?
            .coulomb(&scf.density)?;
        timings.coulomb_build_seconds += coulomb_start.elapsed().as_secs_f64();
        coulomb
    };
    let exact_exchange_energy = final_build.two_electron_energy - final_coulomb.energy;
    let final_electronic_energy = scf.electronic_energy;
    let final_total_energy = scf.total_energy;
    let final_kohn_sham_matrix = final_build.kohn_sham_matrix;
    timings.total_seconds = calculation_start.elapsed().as_secs_f64();
    let mut result = RksResult {
        range_separation,
        gradient_reference,
        embedding,
        basis_representation: options.basis_representation,
        converged: true,
        total_energy: final_total_energy,
        electronic_energy: final_electronic_energy,
        nuclear_repulsion_energy: nuclear_repulsion,
        coulomb_energy: final_coulomb.energy,
        exact_exchange_fraction,
        exact_exchange_energy,
        xc_energy: final_build.xc_energy,
        nonlocal_correlation_energy: final_build.nonlocal_correlation_energy,
        molecular_corrections: MolecularCorrectionResult::default(),
        occupied_orbitals,
        orbital_energies: scf.orbital_energies,
        molecular_orbitals: scf.molecular_orbitals,
        density: scf.density,
        core_hamiltonian,
        overlap,
        coulomb_matrix: final_coulomb.matrix,
        xc_matrix: final_build.xc_matrix,
        kohn_sham_matrix: final_kohn_sham_matrix,
        packed_ao_electron_repulsion_integrals: packed_eris,
        fitted_exchange_reference: None,
        iterations: history.len(),
        grid_points,
        integrated_electron_count: final_build.integrated_electron_count,
        history,
        timings,
    };
    cache_fitted_exchange_reference(molecule, options, ri_jk.as_ref(), &mut result)?;
    add_molecular_corrections(molecule, options, &mut result)?;
    if options.verbosity > 0 {
        print_result(&result);
    }
    Ok((result, PreparedRksGradient { provider: ri_jk, grid: xc_integrator.into_grid() }))
}

/// Restricted closed-shell Kohn-Sham with a tau-meta-GGA functional.
pub fn restricted_kohn_sham_mgga<F: MggaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<RksResult> {
    restricted_kohn_sham_mgga_with_prepared_rijk(molecule, options, functional, functional_name)
        .map(|(result, _)| result)
}

/// Retains the pure tau-meta-GGA SCF fitting domain and quadrature for forces.
pub(crate) fn restricted_kohn_sham_mgga_with_prepared_rijk<F: MggaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<(RksResult, PreparedRksGradient)> {
    restricted_kohn_sham_mgga_with_exact_exchange(
        molecule,
        options,
        functional,
        functional_name,
        0.0,
        None,
    )
}

/// Restricted closed-shell Kohn--Sham with a full-range hybrid tau-meta-GGA.
pub fn restricted_kohn_sham_hybrid_mgga<F: MggaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<RksResult> {
    restricted_kohn_sham_hybrid_mgga_with_prepared_rijk(
        molecule, options, functional, functional_name, exact_exchange_fraction,
    ).map(|(result, _)| result)
}

/// Retain the original hybrid meta-GGA grid for the combined derivative.
/// The exchange fraction is dimensionless and multiplies full-range K.
pub(super) fn restricted_kohn_sham_hybrid_mgga_with_prepared_rijk<F: MggaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<(RksResult, PreparedRksGradient)> {
    if !exact_exchange_fraction.is_finite() || exact_exchange_fraction <= 0.0 {
        bail!(
            "a hybrid meta-GGA RKS calculation requires a positive finite exact-exchange fraction"
        );
    }
    restricted_kohn_sham_mgga_with_exact_exchange(
        molecule,
        options,
        functional,
        functional_name,
        exact_exchange_fraction,
        None,
    )
}

pub(super) fn restricted_kohn_sham_mgga_with_exact_exchange<F: MggaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
    range_separation: Option<crate::integrals::range_separated::CoulombKernel>,
) -> Result<(RksResult, PreparedRksGradient)> {
    let calculation_start = Instant::now();
    options.validate()?;
    anyhow::ensure!(range_separation.is_some() || options.range_cholesky_threshold.is_none(), "Cholesky DFT currently requires a range-separated functional");
    let use_factors=range_separation.is_some() && super::super::separated_integrals::factorized(options);
    if let Some(kernel) = range_separation {
        kernel.validate()?;
    }
    if molecule.multi != 1 {
        bail!("restricted closed-shell Kohn-Sham requires multiplicity one");
    }
    let electron_count = molecule.electron_count()?;
    if electron_count == 0 || electron_count % 2 != 0 {
        bail!("restricted closed-shell Kohn-Sham requires a positive even electron count");
    }

    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let cartesian_aos = molecule.ao_data_flat.len();
    if cartesian_aos == 0 {
        bail!("RKS requires a molecular basis");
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
    let occupied_orbitals = electron_count / 2;
    if occupied_orbitals > number_of_aos {
        bail!("RKS occupation exceeds the molecular AO dimension");
    }

    let memory_budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    let direct_run = uses_direct_fock(options, number_of_aos, range_separation.is_some())?;
    let packed_bytes = if direct_run {
        reserved_start_bytes(molecule, options, &memory_budget)
    } else if use_factors { memory_budget.max_bytes()/2 } else { match options.two_electron_mode {
        DftTwoElectronMode::Exact => {
            packed_eri_bytes(number_of_aos).context("RKS packed ERI storage size overflow")?
                .checked_mul(if range_separation.is_some() {2} else {1}).context("RKS separated ERI storage overflow")?
        }
        DftTwoElectronMode::Rijk(_) => 0,
    }};
    if packed_bytes >= memory_budget.max_bytes() {
        bail!(
            "RKS packed ERIs require {} MiB but max_memory_mb is {}; increase the memory, or use \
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
    crate::hamiltonian::hartree_fock::uniform_field::add_uniform_field(molecule, spherical_basis.as_ref(), &mut core_hamiltonian)?;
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
    let ri_jk = if range_separation.is_none() {prepare_rijk(molecule, options)?} else {None};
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
    timings.molecular_grid_seconds = grid_start.elapsed().as_secs_f64();
    let remaining_bytes = memory_budget.remaining_after(packed_bytes);
    let nonlocal_integrator = options.nonlocal_correlation.map(|parameters| {
        anyhow::ensure!(range_separation.is_some(), "VV10 currently requires the separated ground-state adapter");
        super::super::vv10_integrator::PreparedVv10::new(molecule, options.basis_representation,
            &options.nonlocal, parameters, remaining_bytes)
    }).transpose()?;
    let nonlocal_bytes = nonlocal_integrator.as_ref().map_or(0, |v| v.reserved_bytes);
    let remaining_mb = ((remaining_bytes - nonlocal_bytes) / (1024 * 1024)).max(1);
    let gradient_reference = GradientReference::new(
        molecule, options, &grid, FunctionalIdentity::mgga(&functional),
        exact_exchange_fraction, range_separation, nonlocal_integrator.as_ref(),
    );
    let (remaining_mb, auxiliary_mb) = corrected_grid::split_budget(remaining_mb, options)?;
    let xc_integrator = PreparedMggaXcIntegrator::new(
        molecule,
        options.basis_representation,
        grid,
        functional,
        remaining_mb,
    )?;
    timings.ao_grid_preparation_seconds = xc_integrator.ao_preparation_seconds();
    let grid_points = xc_integrator.grid_point_count();

    let rijk_start = direct.as_ref().and_then(|_| prepare_rijk_start(molecule, options));
    if options.verbosity > 0 {
        print_header(
            electron_count,
            occupied_orbitals,
            number_of_aos,
            grid_points,
            xc_integrator.has_cached_ao_values(),
            functional_name,
            options,
            &fock_build(options, direct.is_some(), rijk_start.is_some(), use_factors),
        );
    }

    let linalg =
        LinAlg::new(Backend::Auto).context("failed to initialize linear algebra for RKS")?;
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("failed to construct the RKS Löwdin orthogonalizer")?;
    let initial_start = Instant::now();
    let guess_options = RhfOptions {
        basis_representation: options.basis_representation,
        initial_guess: options.initial_guess,
        initial_guess_minimal_basis: options.initial_guess_minimal_basis.clone(),
        overlap_eigenvalue_floor: options.overlap_eigenvalue_floor,
        ..RhfOptions::default()
    };
    // A supplied or extrapolated density is already in the representation the
    // SCF solves in, so it skips both the Cartesian construction below and the
    // projection that follows it. During dynamics this is where the previous
    // steps enter: it is the only point that knows the new geometry's overlap,
    // which the prediction needs.
    let extrapolated = match options.initial_density.as_ref() {
        Some(density) => Some(density.clone()),
        None => crate::moldyn::scf_guess::hook::predict(
            molecule,
            &overlap,
            &orthogonalizer,
            occupied_orbitals,
        )?,
    };
    let density = if let Some(density) = extrapolated {
        let n = overlap.nrows();
        anyhow::ensure!(
            density.dim() == (n, n),
            "the starting density is {:?} but the basis has {n} functions",
            density.dim()
        );
        density
    } else if let Some(basis) = &spherical_basis {
        let cartesian_orthogonalizer =
            lowdin_orthogonalizer(&cartesian_overlap, options.overlap_eigenvalue_floor)
                .context("failed to construct the Cartesian RKS initial-guess orthogonalizer")?;
        let cartesian_density = build_initial_density(
            molecule,
            &cartesian_overlap,
            &cartesian_core,
            &cartesian_orthogonalizer,
            electron_count,
            &guess_options,
        )
        .with_context(|| {
            format!(
                "failed to construct the {} spherical RKS initial guess",
                options.initial_guess.name()
            )
        })?;
        basis.project_initial_density(&cartesian_density, &overlap, electron_count)?
    } else {
        build_initial_density(
            molecule,
            &overlap,
            &core_hamiltonian,
            &orthogonalizer,
            electron_count,
            &guess_options,
        )
        .with_context(|| {
            format!(
                "failed to construct the {} RKS initial guess",
                options.initial_guess.name()
            )
        })?
    };
    timings.initial_guess_seconds = initial_start.elapsed().as_secs_f64();

    let nuclear_repulsion = nuclear_repulsion_energy(molecule)?
        + crate::hamiltonian::hartree_fock::uniform_field::nuclear_uniform_field_energy(molecule)
        + embedding.as_ref().map_or(0.0, |field| field.nuclear_energy());
    let scf_start = Instant::now();
    let mut history = Vec::with_capacity(options.max_iterations);
    let exact = ExactTwoElectron::select(packed_eris.as_ref(), direct.as_ref());
    let scf = corrected_grid::run(
        &linalg,
        &overlap,
        &orthogonalizer,
        occupied_orbitals,
        density,
        nuclear_repulsion,
        options,
        direct.as_ref(),
        rijk_start,
        molecule,
        &xc_integrator,
        auxiliary_mb,
        &mut timings,
        &mut history,
        |input, start_fit, integration, clock| {
            build_kohn_sham_mgga(
                molecule,
                input.density,
                input.molecular_orbitals,
                input.occupied_orbitals,
                &core_hamiltonian,
                exact,
                start_fit.or(ri_jk.as_ref()),
                integration,
                exact_exchange_fraction,
                clock,
                range_exchange_integrals.as_ref(),
                nonlocal_integrator.as_ref(),
            )
        },
    )?;
    if let (Some(_), Some(last)) = (&direct, history.last_mut()) {
        // The complete rebuild at convergence supersedes the last increment.
        last.total_energy = scf.total_energy;
        last.electronic_energy = scf.electronic_energy;
    }
    timings.fock_diagonalization_seconds = scf.diagonalization_seconds;
    timings.scf_residual_seconds = scf.residual_seconds;
    timings.scf_acceleration_seconds = scf.acceleration_seconds;
    timings.scf_density_seconds = scf.density_seconds;
    timings.scf_seconds = scf_start.elapsed().as_secs_f64();
    store_wavefunction(
        molecule,
        scf.total_energy,
        occupied_orbitals,
        &scf.orbital_energies,
        &scf.molecular_orbitals,
    );
    let final_build = scf.final_build.method_data;
    let final_coulomb = if let Some(coulomb) = final_build.coulomb {
        coulomb
    } else {
        let coulomb_start = Instant::now();
        let coulomb = exact
            .context("final exact RKS Coulomb build requires four-centre integrals")?
            .coulomb(&scf.density)?;
        timings.coulomb_build_seconds += coulomb_start.elapsed().as_secs_f64();
        coulomb
    };
    let exact_exchange_energy = final_build.two_electron_energy - final_coulomb.energy;
    let final_electronic_energy = scf.electronic_energy;
    let final_total_energy = scf.total_energy;
    let final_kohn_sham_matrix = final_build.kohn_sham_matrix;
    timings.total_seconds = calculation_start.elapsed().as_secs_f64();
    let mut result = RksResult {
        range_separation,
        gradient_reference,
        embedding,
        basis_representation: options.basis_representation,
        converged: true,
        total_energy: final_total_energy,
        electronic_energy: final_electronic_energy,
        nuclear_repulsion_energy: nuclear_repulsion,
        coulomb_energy: final_coulomb.energy,
        exact_exchange_fraction,
        exact_exchange_energy,
        xc_energy: final_build.xc_energy,
        nonlocal_correlation_energy: final_build.nonlocal_correlation_energy,
        molecular_corrections: MolecularCorrectionResult::default(),
        occupied_orbitals,
        orbital_energies: scf.orbital_energies,
        molecular_orbitals: scf.molecular_orbitals,
        density: scf.density,
        core_hamiltonian,
        overlap,
        coulomb_matrix: final_coulomb.matrix,
        xc_matrix: final_build.xc_matrix,
        kohn_sham_matrix: final_kohn_sham_matrix,
        packed_ao_electron_repulsion_integrals: packed_eris,
        fitted_exchange_reference: None,
        iterations: history.len(),
        grid_points,
        integrated_electron_count: final_build.integrated_electron_count,
        history,
        timings,
    };
    cache_fitted_exchange_reference(molecule, options, ri_jk.as_ref(), &mut result)?;
    add_molecular_corrections(molecule, options, &mut result)?;
    if options.verbosity > 0 {
        print_result(&result);
    }
    Ok((result, PreparedRksGradient { provider: ri_jk, grid: xc_integrator.into_grid() }))
}

/// Evaluate the frozen determinant once before releasing the SCF fit.
/// With P = 2 Cocc Cocc^T, E = Tr[Ph] + Tr[P(J[P] - K[P]/2)]/2 + E_nn.
/// The restricted provider contracts K with Cocc (one spin). Its unit
/// exchange fraction therefore gives the complete exchange energy.
/// See Weigend, PCCP 4, 4285 (2002) for RI-JK auxiliary basis fitting.
fn cache_fitted_exchange_reference(
    molecule: &Molecule,
    options: &RksOptions,
    provider: Option<&RiJkProvider>,
    result: &mut RksResult,
) -> Result<()> {
    if !options.evaluate_rijk_reference_exchange {
        return Ok(());
    }
    let DftTwoElectronMode::Rijk(fit) = &options.two_electron_mode else {
        bail!("A fitted exchange reference requires the RI-JK mode");
    };
    // Range-separated functionals fit attenuated operators in the SCF; the
    // exchange functional needs the full Coulomb operator in the same basis.
    let full_range = match provider {
        Some(_) => None,
        None => prepare_rijk(molecule, options)?,
    };
    let provider = provider.or(full_range.as_ref()).context("no RI-JK provider for the exchange reference")?;
    let occupied: Vec<usize> = (0..result.occupied_orbitals).collect();
    let jk = provider.build_restricted(&result.density, &result.molecular_orbitals, &occupied, 1.0)?;
    let energy = (&result.density * &result.core_hamiltonian).sum()
        + jk.two_electron_energy + result.nuclear_repulsion_energy;
    anyhow::ensure!(energy.is_finite(), "non-finite fitted exchange reference energy");
    result.fitted_exchange_reference = Some(FittedExchangeReference { energy, options: fit.clone() });
    Ok(())
}

fn add_molecular_corrections(
    molecule: &mut Molecule,
    options: &RksOptions,
    result: &mut RksResult,
) -> Result<()> {
    let correction = evaluate_molecular_corrections(molecule, &options.molecular_corrections)?;
    result.total_energy += correction.energy;
    result.timings.molecular_correction_seconds = correction.seconds;
    result.timings.total_seconds += correction.seconds;
    result.molecular_corrections = correction;
    molecule.energy = result.total_energy;
    Ok(())
}

/// Builds retained packed ERIs in the selected AO representation.
pub(crate) fn prepare_rijk(molecule: &Molecule, options: &RksOptions) -> Result<Option<RiJkProvider>> {
    match &options.two_electron_mode {
        DftTwoElectronMode::Rijk(provider_options) => Ok(Some(RiJkProvider::prepare_with_memory_budget(
            molecule,
            options.basis_representation,
            provider_options,
            options.max_memory_mb,
        )?)),
        DftTwoElectronMode::Exact => Ok(None),
    }
}

pub(crate) fn build_packed_eris(
    molecule: &mut Molecule,
    options: &RksOptions,
    spherical: bool,
) -> Result<PackedAoEri> {
    Ok(match options.eri_algorithm {
        RhfEriAlgorithm::McMurchieDavidson => molecule.build_packed_eri(),
        RhfEriAlgorithm::ObaraSaika => {
            let mut prepared = molecule.prepare_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            if spherical {
                prepared.build_packed_eri_spherical()
            } else {
                prepared.build_packed_eri()
            }
        }
        RhfEriAlgorithm::HybridObaraSaika => {
            let mut prepared = molecule.prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            if spherical {
                prepared.build_packed_eri_spherical()
            } else {
                prepared.build_packed_eri()
            }
        }
    })
}

/// Constructs J, E_xc, V_xc, F, and the energy from one common density.
fn build_kohn_sham<F: LdaFunctional>(
    _molecule: &Molecule,
    density: &Array2<f64>,
    molecular_orbitals: Option<&Array2<f64>>,
    occupied_orbitals: usize,
    core_hamiltonian: &Array2<f64>,
    exact: Option<ExactTwoElectron<'_>>,
    ri_jk: Option<&RiJkProvider>,
    xc_integrator: &PreparedXcIntegrator<F>,
    timings: &mut RksTimings,
) -> Result<KohnShamBuild> {
    let coulomb_start = Instant::now();
    let coulomb = if let Some(provider) = ri_jk {
        // LDA has no exact exchange, so RI-JK degrades to a pure RI-J
        // Coulomb build here; no orbitals are needed.
        let build = provider.build_restricted(density, density, &[], 0.0)?;
        CoulombBuild {
            matrix: build.coulomb_matrix,
            energy: build.coulomb_energy,
        }
    } else {
        exact.context("exact RKS Coulomb build requires four-centre integrals")?.scf_coulomb(density)?
    };
    timings.coulomb_build_seconds += coulomb_start.elapsed().as_secs_f64();
    let xc: XcIntegrationResult = if let Some(coefficients) = molecular_orbitals {
        xc_integrator.integrate_with_orbitals(density, coefficients, occupied_orbitals)?
    } else {
        xc_integrator.integrate(density)?
    };
    timings.ao_evaluation_seconds += xc.timings.ao_evaluation_seconds;
    timings.density_integration_seconds += xc.timings.density_seconds;
    timings.functional_seconds += xc.timings.functional_seconds;
    timings.xc_matrix_seconds += xc.timings.xc_matrix_seconds;

    let kohn_sham_matrix = core_hamiltonian + &coulomb.matrix + &xc.xc_matrix;
    let electronic_energy =
        density_operator_energy(density, core_hamiltonian)? + coulomb.energy + xc.xc_energy;
    Ok(KohnShamBuild {
        nonlocal_correlation_energy: 0.0,
        two_electron_energy: coulomb.energy,
        coulomb: Some(coulomb),
        xc_matrix: xc.xc_matrix,
        kohn_sham_matrix,
        xc_energy: xc.xc_energy,
        electronic_energy,
        integrated_electron_count: xc.integrated_electron_count,
    })
}

/// Constructs J, E_xc, V_xc, F, and the energy from one common density,
/// using the generalized-gradient integrator.
#[allow(clippy::too_many_arguments)]
fn build_kohn_sham_gga<F: GgaFunctional>(
    _molecule: &Molecule,
    density: &Array2<f64>,
    molecular_orbitals: Option<&Array2<f64>>,
    occupied_orbitals: usize,
    core_hamiltonian: &Array2<f64>,
    exact: Option<ExactTwoElectron<'_>>,
    ri_jk: Option<&RiJkProvider>,
    xc_integrator: &PreparedGgaXcIntegrator<F>,
    exact_exchange_fraction: f64,
    timings: &mut RksTimings,
    range_exchange_integrals: Option<&super::super::separated_integrals::SeparatedIntegrals>,
    nonlocal_integrator: Option<&super::super::vv10_integrator::PreparedVv10>,
) -> Result<KohnShamBuild> {
    let mut xc: XcIntegrationResult = if let Some(coefficients) = molecular_orbitals {
        xc_integrator.integrate_with_orbitals(density, coefficients, occupied_orbitals)?
    } else {
        xc_integrator.integrate(density)?
    };
    timings.fused_xc_seconds += xc.timings.fused_xc_seconds;
    let nonlocal_correlation_energy = if let Some(nlc) = nonlocal_integrator {
        let start = Instant::now();
        let (energy, potential) = nlc.integrate(density)?;
        xc.xc_energy += energy; xc.xc_matrix += &potential;
        timings.functional_seconds += start.elapsed().as_secs_f64();
        energy
    } else {0.0};
    timings.ao_evaluation_seconds += xc.timings.ao_evaluation_seconds;
    timings.density_integration_seconds += xc.timings.density_seconds;
    timings.functional_seconds += xc.timings.functional_seconds;
    timings.xc_matrix_seconds += xc.timings.xc_matrix_seconds;

    let (two_electron_matrix, two_electron_energy, coulomb) = if let Some(exchange) = range_exchange_integrals {
        let start = Instant::now();
        let coulomb = exchange.coulomb(density, exact.and_then(ExactTwoElectron::stored))?;
        let k = exchange.exchange(density, molecular_orbitals.map(|c|(c,occupied_orbitals,2.0)))?;
        let matrix = &coulomb.matrix - &(0.5 * k);
        let energy = 0.5 * density_operator_energy(density, &matrix)?;
        timings.exact_exchange_build_seconds += start.elapsed().as_secs_f64();
        (matrix, energy, Some(coulomb))
    } else if let Some(provider) = ri_jk {
        let build_start = Instant::now();
        let build = match molecular_orbitals {
            Some(orbitals) => {
                let occupied_columns = (0..occupied_orbitals).collect::<Vec<_>>();
                provider.build_restricted(
                    density,
                    orbitals,
                    &occupied_columns,
                    exact_exchange_fraction,
                )?
            }
            // No orbitals exist yet (the very first SCF Fock build): a
            // Coulomb-only bootstrap is correct here, exactly as for plain
            // RI-JK Hartree-Fock -- every later iteration has real orbitals
            // (`RksOptions::validate` rejects damping/Broyden settings that
            // would prevent that).
            None => provider.build_restricted(density, density, &[], 0.0)?,
        };
        let build_seconds = build_start.elapsed().as_secs_f64();
        if exact_exchange_fraction > 0.0 && molecular_orbitals.is_some() {
            timings.exact_exchange_build_seconds += build_seconds;
        } else {
            timings.coulomb_build_seconds += build_seconds;
        }
        let coulomb = CoulombBuild {
            matrix: build.coulomb_matrix,
            energy: build.coulomb_energy,
        };
        (build.matrix, build.two_electron_energy, Some(coulomb))
    } else if exact_exchange_fraction > 0.0 {
        let exact_exchange_start = Instant::now();
        let matrix = exact
            .context("exact hybrid RKS build requires four-centre integrals")?
            .restricted(density, exact_exchange_fraction)?;
        timings.exact_exchange_build_seconds += exact_exchange_start.elapsed().as_secs_f64();
        let energy = 0.5 * density_operator_energy(density, &matrix)?;
        (matrix, energy, None)
    } else {
        let coulomb_start = Instant::now();
        let coulomb = exact
            .context("exact RKS Coulomb build requires four-centre integrals")?
            .scf_coulomb(density)?;
        timings.coulomb_build_seconds += coulomb_start.elapsed().as_secs_f64();
        let matrix = coulomb.matrix.clone();
        let energy = coulomb.energy;
        (matrix, energy, Some(coulomb))
    };
    let kohn_sham_matrix = core_hamiltonian + &two_electron_matrix + &xc.xc_matrix;
    let electronic_energy =
        density_operator_energy(density, core_hamiltonian)? + two_electron_energy + xc.xc_energy;
    Ok(KohnShamBuild {
        nonlocal_correlation_energy,
        two_electron_energy,
        coulomb,
        xc_matrix: xc.xc_matrix,
        kohn_sham_matrix,
        xc_energy: xc.xc_energy,
        electronic_energy,
        integrated_electron_count: xc.integrated_electron_count,
    })
}

/// Constructs J, Exc, Vxc, F, and the energy for a tau-meta-GGA.
#[allow(clippy::too_many_arguments)]
fn build_kohn_sham_mgga<F: MggaFunctional>(
    _molecule: &Molecule,
    density: &Array2<f64>,
    molecular_orbitals: Option<&Array2<f64>>,
    occupied_orbitals: usize,
    core_hamiltonian: &Array2<f64>,
    exact: Option<ExactTwoElectron<'_>>,
    ri_jk: Option<&RiJkProvider>,
    xc_integrator: &PreparedMggaXcIntegrator<F>,
    exact_exchange_fraction: f64,
    timings: &mut RksTimings,
    range_exchange_integrals: Option<&super::super::separated_integrals::SeparatedIntegrals>,
    nonlocal_integrator: Option<&super::super::vv10_integrator::PreparedVv10>,
) -> Result<KohnShamBuild> {
    let mut xc = if let Some(coefficients) = molecular_orbitals {
        xc_integrator.integrate_with_orbitals(density, coefficients, occupied_orbitals)?
    } else {
        xc_integrator.integrate(density)?
    };
    let nonlocal_correlation_energy = if let Some(nlc) = nonlocal_integrator {
        let start = Instant::now();
        let (energy, potential) = nlc.integrate(density)?;
        xc.xc_energy += energy; xc.xc_matrix += &potential;
        timings.functional_seconds += start.elapsed().as_secs_f64();
        energy
    } else {0.0};
    timings.ao_evaluation_seconds += xc.timings.ao_evaluation_seconds;
    timings.density_integration_seconds += xc.timings.density_seconds;
    timings.functional_seconds += xc.timings.functional_seconds;
    timings.xc_matrix_seconds += xc.timings.xc_matrix_seconds;
    timings.tau_matrix_seconds += xc.timings.tau_matrix_seconds;
    timings.fused_xc_seconds += xc.timings.fused_xc_seconds;

    let (two_electron_matrix, two_electron_energy, coulomb) = if let Some(exchange) = range_exchange_integrals {
        let start = Instant::now();
        let coulomb = exchange.coulomb(density, exact.and_then(ExactTwoElectron::stored))?;
        let k = exchange.exchange(density, molecular_orbitals.map(|c|(c,occupied_orbitals,2.0)))?;
        let matrix = &coulomb.matrix - &(0.5 * k);
        let energy = 0.5 * density_operator_energy(density, &matrix)?;
        timings.exact_exchange_build_seconds += start.elapsed().as_secs_f64();
        (matrix, energy, Some(coulomb))
    } else if let Some(provider) = ri_jk {
        let build_start = Instant::now();
        let build = match molecular_orbitals {
            Some(orbitals) => {
                let occupied_columns = (0..occupied_orbitals).collect::<Vec<_>>();
                provider.build_restricted(
                    density,
                    orbitals,
                    &occupied_columns,
                    exact_exchange_fraction,
                )?
            }
            // No orbitals exist yet (the very first SCF Fock build): a
            // Coulomb-only bootstrap is correct here, exactly as for plain
            // RI-JK Hartree-Fock -- every later iteration has real orbitals
            // (`RksOptions::validate` rejects damping/Broyden settings that
            // would prevent that).
            None => provider.build_restricted(density, density, &[], 0.0)?,
        };
        let build_seconds = build_start.elapsed().as_secs_f64();
        if exact_exchange_fraction > 0.0 && molecular_orbitals.is_some() {
            timings.exact_exchange_build_seconds += build_seconds;
        } else {
            timings.coulomb_build_seconds += build_seconds;
        }
        let coulomb = CoulombBuild {
            matrix: build.coulomb_matrix,
            energy: build.coulomb_energy,
        };
        (build.matrix, build.two_electron_energy, Some(coulomb))
    } else if exact_exchange_fraction > 0.0 {
        let exact_exchange_start = Instant::now();
        let matrix = exact
            .context("exact hybrid RKS build requires four-centre integrals")?
            .restricted(density, exact_exchange_fraction)?;
        timings.exact_exchange_build_seconds += exact_exchange_start.elapsed().as_secs_f64();
        let energy = 0.5 * density_operator_energy(density, &matrix)?;
        (matrix, energy, None)
    } else {
        let coulomb_start = Instant::now();
        let coulomb = exact
            .context("exact RKS Coulomb build requires four-centre integrals")?
            .scf_coulomb(density)?;
        timings.coulomb_build_seconds += coulomb_start.elapsed().as_secs_f64();
        let matrix = coulomb.matrix.clone();
        let energy = coulomb.energy;
        (matrix, energy, Some(coulomb))
    };
    let kohn_sham_matrix = core_hamiltonian + &two_electron_matrix + &xc.xc_matrix;
    let electronic_energy =
        density_operator_energy(density, core_hamiltonian)? + two_electron_energy + xc.xc_energy;
    Ok(KohnShamBuild {
        nonlocal_correlation_energy,
        two_electron_energy,
        coulomb,
        xc_matrix: xc.xc_matrix,
        kohn_sham_matrix,
        xc_energy: xc.xc_energy,
        electronic_energy,
        integrated_electron_count: xc.integrated_electron_count,
    })
}

/// Stores the converged Kohn-Sham wavefunction in the common Molecule fields.
fn store_wavefunction(
    molecule: &mut Molecule,
    total_energy: f64,
    occupied_orbitals: usize,
    orbital_energies: &[f64],
    molecular_orbitals: &Array2<f64>,
) {
    molecule.energy = total_energy;
    molecule.moenergy = orbital_energies.to_vec();
    molecule.moocc = (0..orbital_energies.len())
        .map(|orbital| if orbital < occupied_orbitals { 2 } else { 0 })
        .collect();
    molecule.mocoeff = molecular_orbitals.iter().copied().collect();
}

impl Molecule {
    /// Convenience method for the public restricted LDA driver.
    pub fn density_functional_closed_shell(&mut self, options: &RksOptions) -> Result<RksResult> {
        restricted_kohn_sham_lda(self, options)
    }

    /// Convenience method for the public restricted PBE driver.
    pub fn density_functional_closed_shell_pbe(
        &mut self,
        options: &RksOptions,
    ) -> Result<RksResult> {
        restricted_kohn_sham_pbe(self, options)
    }

    /// Runs a full closed-shell Kohn-Sham self-consistent calculation with an
    /// arbitrary generalized-gradient functional, native or externally
    /// sourced. This is the single entry point every specific GGA driver
    /// (including `density_functional_closed_shell_pbe`) is built from: pass
    /// any type implementing `GgaFunctional` and its calculation converges
    /// exactly as PBE's does, using the same SCF machinery.
    pub fn density_functional_closed_shell_gga<F: GgaFunctional>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
    ) -> Result<RksResult> {
        restricted_kohn_sham_gga(self, options, functional, functional_name)
    }

    /// Runs a closed-shell full-range global-hybrid GGA calculation.
    pub fn density_functional_closed_shell_hybrid_gga<F: GgaFunctional>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
        exact_exchange_fraction: f64,
    ) -> Result<RksResult> {
        restricted_kohn_sham_hybrid_gga(
            self,
            options,
            functional,
            functional_name,
            exact_exchange_fraction,
        )
    }

    /// Runs a full closed-shell Kohn-Sham self-consistent calculation with a
    /// tau-dependent meta-GGA functional. Use the corresponding gradient API
    /// when an analytical nuclear gradient is required.
    pub fn density_functional_closed_shell_mgga<F: MggaFunctional>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
    ) -> Result<RksResult> {
        restricted_kohn_sham_mgga(self, options, functional, functional_name)
    }

    /// Runs a closed-shell full-range hybrid tau-meta-GGA calculation.
    pub fn density_functional_closed_shell_hybrid_mgga<F: MggaFunctional>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
        exact_exchange_fraction: f64,
    ) -> Result<RksResult> {
        restricted_kohn_sham_hybrid_mgga(
            self,
            options,
            functional,
            functional_name,
            exact_exchange_fraction,
        )
    }

    /// Runs a full closed-shell Kohn-Sham self-consistent calculation with a
    /// complete LibXC LDA, GGA, tau-meta-GGA or hybrid named by `spec`.
    /// Complete named range-separated recipes also configure their matching
    /// exact-exchange kernel, VV10 and geometry dispersion automatically.
    ///
    /// `spec` is either a single LibXC name that is already a complete method
    /// on its own (for example `"gga_xc_hcth_407"`), or two LibXC names
    /// joined by `+` that together supply both exchange and correlation, in
    /// either order (for example `"gga_x_b88+gga_c_lyp"` for BLYP, or
    /// `"gga_x_pbe+gga_c_pbe"` for PBE through LibXC rather than Behemoth's
    /// own implementation). A name that supplies only exchange or only
    /// correlation is rejected when given alone, since running it by itself
    /// would silently omit half of the exchange-correlation energy; see
    /// `LibxcAssembledLda::parse`, `LibxcAssembledGga::parse`, and
    /// `LibxcAssembledMgga::parse` for the exact rules. Studying a single
    /// exchange or correlation piece on its own remains possible through
    /// `LibxcGga` directly, just not through this entry point.
    #[cfg(feature = "libxc")]
    pub fn density_functional_closed_shell_libxc(
        &mut self,
        options: &RksOptions,
        spec: &str,
    ) -> Result<RksResult> {
        let result = self.density_functional_closed_shell_libxc_inner(options, spec)?;
        record_for_dynamics(self, &result);
        Ok(result)
    }

    #[cfg(feature = "libxc")]
    fn density_functional_closed_shell_libxc_inner(
        &mut self,
        options: &RksOptions,
        spec: &str,
    ) -> Result<RksResult> {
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
                restricted_kohn_sham_lda_with_functional(self, options, functional, name)
            }
            LibxcSemilocalFamily::Gga => {
                let functional = LibxcAssembledGga::parse(spec)?;
                let name = options.display_functional_name(functional.name());
                restricted_kohn_sham_gga(self, options, functional, name)
            }
            LibxcSemilocalFamily::HybridGga => {
                let functional = LibxcHybridGga::new_for_scf(spec)?;
                let mut configured = options.clone();
                configured.nonlocal_correlation = if options.nonlocal.enabled {functional.vv10_parameters()?} else {None};
                let options = &configured;
                if let Some(kernel) = functional.range_separation() {
                    let name = options.display_functional_name(functional.name());
                    return restricted_kohn_sham_range_separated_gga(self, options, functional, name, kernel);
                }
                let exact_exchange_fraction = functional.exact_exchange_fraction();
                let name = options.display_functional_name(functional.name());
                restricted_kohn_sham_hybrid_gga(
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
                restricted_kohn_sham_mgga(self, options, functional, name)
            }
            LibxcSemilocalFamily::HybridMgga => {
                // A separated exchange component may be delivered either
                // alone in a complete XC recipe or paired with correlation.
                let functional = LibxcAssembledHybridMgga::parse_for_scf(spec)?;
                let exact_exchange_fraction = functional.exact_exchange_fraction();
                let name = options.display_functional_name(functional.name());
                if let Some(kernel) = functional.range_separation() {
                    let mut configured = options.clone();
                    configured.nonlocal_correlation = if options.nonlocal.enabled {
                        functional.vv10_parameters()?
                    } else { None };
                    return restricted_kohn_sham_mgga_with_exact_exchange(
                        self, &configured, functional, name, exact_exchange_fraction, Some(kernel),
                    ).map(|(r, _)| r);
                }
                anyhow::ensure!(functional.vv10_parameters()?.is_none(),
                    "global hybrid meta-GGA with VV10 is unavailable");
                restricted_kohn_sham_hybrid_mgga(
                    self,
                    options,
                    functional,
                    name,
                    exact_exchange_fraction,
                )
            }
        }
    }

    /// Runs closed-shell RKS with PBEh-3c's hand-reparametrized PBE hybrid
    /// (see `Pbeh3cGga`), since it cannot be expressed as a LibXC spec
    /// string the way every other supported method is.
    #[cfg(feature = "libxc")]
    pub fn density_functional_closed_shell_pbeh_3c(
        &mut self,
        options: &RksOptions,
    ) -> Result<RksResult> {
        use super::super::functionals::Pbeh3cGga;
        let functional = Pbeh3cGga::new()?;
        let name = options.display_functional_name("PBEh-3c");
        restricted_kohn_sham_hybrid_gga(
            self,
            options,
            functional,
            name,
            Pbeh3cGga::EXACT_EXCHANGE_FRACTION,
        )
    }
}

/// Hands a converged Kohn-Sham step to the molecule's guess history.
///
/// A no-op outside molecular dynamics. The Kohn-Sham matrix plays the role of
/// the Fock matrix for the `fock` target -- it is the same object for this
/// purpose, the one-particle Hamiltonian the orbitals diagonalise.
pub(crate) fn record_for_dynamics(molecule: &mut Molecule, result: &RksResult) {
    crate::moldyn::scf_guess::hook::record(
        molecule,
        &result.density,
        &result.kohn_sham_matrix,
        &result.molecular_orbitals,
        &result.overlap,
        result.occupied_orbitals,
    );
}
