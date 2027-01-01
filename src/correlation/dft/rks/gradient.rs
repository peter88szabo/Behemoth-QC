//! Analytical nuclear gradients for restricted closed-shell Kohn-Sham DFT.
//!
//! A converged Kohn-Sham energy is stationary in the orbitals exactly like
//! RHF, so no coupled-perturbed (Z-vector) response is needed here either: the
//! complete gradient is the sum of the same one-electron, Pulay-overlap, and
//! nuclear-repulsion terms already implemented for RHF, plus a two-electron
//! term containing classical Coulomb and, for a global hybrid, scaled
//! full-range Hartree--Fock exchange, plus an exchange-correlation term
//! contracted directly on the molecular grid.
//!
//! The exchange-correlation term needs only the first-order functional
//! derivatives already produced by every `LdaFunctional`, `GgaFunctional`, or
//! `MggaFunctional` (`vrho`, `vsigma`, and for a tau-meta-GGA also `vtau`) --
//! never second functional derivatives, which matter only for response
//! properties such as TDDFT. A GGA's density gradient and a meta-GGA's tau
//! depend on nuclear position through AO derivatives, so their nuclear
//! derivatives need the AO Hessian (the electron-coordinate second derivative
//! built in `ao_grid.rs`), not just the AO gradient alone.
//!
//! `RksOptions::grid_response` additionally differentiates quadrature-point
//! motion and normalized Becke weights. Enable it for derivatives of the
//! discretized SCF energy. Embedded calculations always include grid response;
//! false retains the historical approximation only for bare library calculations.

use std::time::Instant;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};
use rayon::prelude::*;
use crate::correlation::rijk::RiJkProvider;
use crate::integrals::ri_jk_gradient::RiJkGradientTimings;

use crate::hamiltonian::hartree_fock::{
    build_nuclear_repulsion_gradient, build_one_electron_gradient, build_pulay_gradient,
    RhfBasisRepresentation, RhfEriAlgorithm,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::molecule_integrals::CanonicalEriDerivativeDensity;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};

use super::super::ao_grid::PreparedAoBasis;
use super::super::functionals::{
    GgaFunctional, GgaOutput, LdaFunctional, LdaFunctionalChoice, LdaOutput, MggaFunctional,
    MggaOutput,
};
use super::super::molecular_grid::MolecularGrid;
use super::super::partition::{BeckeGradientScratch, BeckePartition};
use super::gradient_reference::FunctionalIdentity;
use super::gradient_result::RksGradientResult;
use super::options::{DftTwoElectronMode, RksOptions};
use super::result::RksResult;
#[cfg(test)]
use super::scf::{restricted_kohn_sham_gga, restricted_kohn_sham_mgga};
use super::scf::{
    prepare_rijk, restricted_kohn_sham_gga_with_prepared_rijk,
    restricted_kohn_sham_hybrid_gga_with_prepared_rijk,
    restricted_kohn_sham_hybrid_mgga_with_prepared_rijk,
    restricted_kohn_sham_lda, restricted_kohn_sham_lda_with_functional,
    restricted_kohn_sham_lda_with_prepared_rijk,
    restricted_kohn_sham_mgga_with_prepared_rijk, PreparedRksGradient,
};

/// Screening counters returned with a directly contracted Coulomb derivative.
#[derive(Clone, Debug, Default)]
pub(crate) struct GradientEriStatistics {
    pub(crate) considered: usize,
    pub(crate) screened: usize,
    pub(crate) evaluated: usize,
    pub(crate) rijk: Option<RiJkGradientTimings>,
}

/// Runs closed-shell RKS with a generalized-gradient functional and evaluates
/// its analytical Cartesian gradient.
pub fn restricted_kohn_sham_gga_gradient<F: GgaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<RksGradientResult> {
    let calculation_start = Instant::now();
    let (rks, prepared) = restricted_kohn_sham_gga_with_prepared_rijk(
        molecule, options, functional.clone(), functional_name,
    )?;
    let mut result = restricted_kohn_sham_gga_gradient_with_provider(
        molecule, rks, options, functional, GradientSource::Combined(prepared),
    )?;
    result.wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        print_gradient_result(molecule, functional_name, &result);
    }
    Ok(result)
}

/// Runs closed-shell RKS with a full-range global-hybrid GGA and evaluates
/// its analytical Cartesian gradient.
pub fn restricted_kohn_sham_hybrid_gga_gradient<F: GgaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<RksGradientResult> {
    let calculation_start = Instant::now();
    let (rks, prepared) = restricted_kohn_sham_hybrid_gga_with_prepared_rijk(
        molecule,
        options,
        functional.clone(),
        functional_name,
        exact_exchange_fraction,
    )?;
    let mut result = restricted_kohn_sham_gga_gradient_with_provider(
        molecule, rks, options, functional, GradientSource::Combined(prepared),
    )?;
    result.wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        print_gradient_result(molecule, functional_name, &result);
    }
    Ok(result)
}

/// Evaluates an analytical GGA Kohn-Sham gradient from an already converged
/// RKS wavefunction, without repeating the self-consistent calculation.
pub fn restricted_kohn_sham_gga_gradient_from_result<F: GgaFunctional>(
    molecule: &mut Molecule,
    rks: RksResult,
    options: &RksOptions,
    functional: F,
) -> Result<RksGradientResult> {
    let source = GradientSource::Standalone(FunctionalIdentity::gga(&functional));
    restricted_kohn_sham_gga_gradient_with_provider(molecule, rks, options, functional, source)
}

fn restricted_kohn_sham_gga_gradient_with_provider<F: GgaFunctional>(
    molecule: &mut Molecule,
    rks: RksResult,
    options: &RksOptions,
    functional: F,
    source: GradientSource,
) -> Result<RksGradientResult> {
    let GradientInputs { common, grid, grid_seconds, gradient_start } =
        prepare_gradient_inputs(molecule, &rks, options, source)?;
    let xc_start = Instant::now();
    let grid = grid.spatially_ordered(XC_GRADIENT_BATCH_POINTS);
    let partition = if options.grid_response || rks.embedding.is_some() {
        Some(BeckePartition::for_molecule(molecule, options.grid.radius_adjustment)?)
    } else { None };
    let mut xc_gradient = build_gga_xc_gradient(
        molecule,
        options.basis_representation,
        &grid,
        &functional,
        &rks.density,
        common.atom_count,
        partition.as_ref(),
    )?;
    super::super::vv10::gradient::add(
        molecule, options, rks.gradient_reference.nonlocal.as_ref(),
        rks.nonlocal_correlation_energy, &rks.density, &mut xc_gradient,
    )?;
    let xc_gradient_seconds = grid_seconds + xc_start.elapsed().as_secs_f64();

    assemble_gradient_result(
        rks,
        common,
        xc_gradient,
        xc_gradient_seconds,
        gradient_start,
    )
}

/// Runs closed-shell generalized Kohn--Sham SCF with a pure tau-dependent
/// meta-GGA and evaluates its analytical Cartesian gradient.
pub fn restricted_kohn_sham_mgga_gradient<F: MggaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<RksGradientResult> {
    let calculation_start = Instant::now();
    let (rks, prepared) = restricted_kohn_sham_mgga_with_prepared_rijk(
        molecule, options, functional.clone(), functional_name,
    )?;
    let mut result = restricted_kohn_sham_mgga_gradient_with_provider(
        molecule, rks, options, functional, GradientSource::Combined(prepared),
    )?;
    result.wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        print_gradient_result(molecule, functional_name, &result);
    }
    Ok(result)
}

/// Runs closed-shell RKS with a full-range hybrid tau-meta-GGA and evaluates
/// its analytical Cartesian gradient.
pub fn restricted_kohn_sham_hybrid_mgga_gradient<F: MggaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
    exact_exchange_fraction: f64,
) -> Result<RksGradientResult> {
    let calculation_start = Instant::now();
    let (rks, prepared) = restricted_kohn_sham_hybrid_mgga_with_prepared_rijk(
        molecule, options, functional.clone(), functional_name, exact_exchange_fraction,
    )?;
    let mut result = restricted_kohn_sham_mgga_gradient_with_provider(
        molecule, rks, options, functional, GradientSource::Combined(prepared),
    )?;
    result.wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        print_gradient_result(molecule, functional_name, &result);
    }
    Ok(result)
}

/// Evaluates an analytical tau-meta-GGA gradient from an already converged
/// RKS generalized-Kohn--Sham wavefunction.
pub fn restricted_kohn_sham_mgga_gradient_from_result<F: MggaFunctional>(
    molecule: &mut Molecule,
    rks: RksResult,
    options: &RksOptions,
    functional: F,
) -> Result<RksGradientResult> {
    let source = GradientSource::Standalone(FunctionalIdentity::mgga(&functional));
    restricted_kohn_sham_mgga_gradient_with_provider(molecule, rks, options, functional, source)
}

fn restricted_kohn_sham_mgga_gradient_with_provider<F: MggaFunctional>(
    molecule: &mut Molecule,
    rks: RksResult,
    options: &RksOptions,
    functional: F,
    source: GradientSource,
) -> Result<RksGradientResult> {
    // The common RI-JK derivative uses the SCF exchange fraction, also
    // for a global hybrid meta-GGA. The tau term stays on the moving grid.
    let GradientInputs { common, grid, grid_seconds, gradient_start } =
        prepare_gradient_inputs(molecule, &rks, options, source)?;
    let xc_start = Instant::now();
    let grid = grid.spatially_ordered(XC_GRADIENT_BATCH_POINTS);
    let partition = if options.grid_response || rks.embedding.is_some() {
        Some(BeckePartition::for_molecule(molecule, options.grid.radius_adjustment)?)
    } else { None };
    let mut xc_gradient = build_mgga_xc_gradient(
        molecule,
        options.basis_representation,
        &grid,
        &functional,
        &rks.density,
        common.atom_count,
        partition.as_ref(),
    )?;
    super::super::vv10::gradient::add(
        molecule, options, rks.gradient_reference.nonlocal.as_ref(),
        rks.nonlocal_correlation_energy, &rks.density, &mut xc_gradient,
    )?;
    let xc_gradient_seconds = grid_seconds + xc_start.elapsed().as_secs_f64();

    assemble_gradient_result(
        rks,
        common,
        xc_gradient,
        xc_gradient_seconds,
        gradient_start,
    )
}

/// Runs closed-shell RKS with a local-density functional and evaluates its
/// analytical Cartesian gradient.
pub fn restricted_kohn_sham_lda_gradient(
    molecule: &mut Molecule,
    options: &RksOptions,
) -> Result<RksGradientResult> {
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
            return restricted_kohn_sham_lda_gradient_with_functional(
                molecule, options, functional, name,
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
    restricted_kohn_sham_lda_gradient_with_functional(
        molecule,
        options,
        options.functional,
        options.functional.name(),
    )
}

/// Runs LDA RKS and its analytical gradient with one explicitly supplied kernel.
pub fn restricted_kohn_sham_lda_gradient_with_functional<F: LdaFunctional>(
    molecule: &mut Molecule,
    options: &RksOptions,
    functional: F,
    functional_name: &str,
) -> Result<RksGradientResult> {
    let calculation_start = Instant::now();
    let (rks, prepared) = restricted_kohn_sham_lda_with_prepared_rijk(
        molecule,
        options,
        functional.clone(),
        functional_name,
    )?;
    let mut result = restricted_kohn_sham_lda_gradient_from_result_with_functional(
        molecule,
        rks,
        options,
        &functional,
        GradientSource::Combined(prepared),
    )?;
    result.wall_time_seconds = calculation_start.elapsed().as_secs_f64();
    if options.verbosity > 0 {
        print_gradient_result(molecule, functional_name, &result);
    }
    Ok(result)
}

/// Dispatches the LDA gradient through the same functional implementation as SCF.
pub fn restricted_kohn_sham_lda_gradient_from_result(
    molecule: &mut Molecule,
    rks: RksResult,
    options: &RksOptions,
) -> Result<RksGradientResult> {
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
            return rebuild_lda_gradient(molecule, rks, options, &functional);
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
    rebuild_lda_gradient(molecule, rks, options, &options.functional)
}

/// Resolve the same LDA kernel as the SCF before rebuilding the quadrature
/// and any RI-JK provider for a standalone wavefunction.
fn rebuild_lda_gradient<F: LdaFunctional>(
    molecule: &mut Molecule,
    rks: RksResult,
    options: &RksOptions,
    functional: &F,
) -> Result<RksGradientResult> {
    let source = GradientSource::Standalone(FunctionalIdentity::lda(functional));
    restricted_kohn_sham_lda_gradient_from_result_with_functional(
        molecule, rks, options, functional, source,
    )
}

/// Evaluates an analytical LDA Kohn-Sham gradient from an already converged
/// RKS wavefunction, without repeating the self-consistent calculation.
fn restricted_kohn_sham_lda_gradient_from_result_with_functional<F: LdaFunctional>(
    molecule: &mut Molecule,
    rks: RksResult,
    options: &RksOptions,
    functional: &F,
    source: GradientSource,
) -> Result<RksGradientResult> {
    let GradientInputs { common, grid, grid_seconds, gradient_start } =
        prepare_gradient_inputs(molecule, &rks, options, source)?;
    let xc_start = Instant::now();
    let mut xc_gradient = build_lda_xc_gradient(
        molecule,
        options.basis_representation,
        &grid,
        functional,
        &rks.density,
        common.atom_count,
    )?;
    if options.grid_response || rks.embedding.is_some() {
        let spin_density = &rks.density * 0.5;
        let correction = super::super::grid_response::lda(
            molecule, options, &grid, functional, &spin_density, &spin_density,
        )?;
        super::super::grid_response::add(&mut xc_gradient, &correction);
    }
    let xc_gradient_seconds = grid_seconds + xc_start.elapsed().as_secs_f64();

    assemble_gradient_result(
        rks,
        common,
        xc_gradient,
        xc_gradient_seconds,
        gradient_start,
    )
}

/// Check reference identity and dimensions before preparing any derivative
/// integrals. In RI-JK also test occupied FC = SCε since its exchange
/// derivatives use the canonical occupied coefficients directly.
fn validate_rks_reference(molecule: &Molecule, rks: &RksResult, options: &RksOptions) -> Result<()> {
    if rks.range_separation.is_some() && options.range_cholesky_threshold.is_some() {
        bail!("analytical gradients do not differentiate a pivoted Cholesky reference");
    }
    rks.gradient_reference.validate(molecule, options, rks.exact_exchange_fraction, rks.range_separation)?;
    let fitted = matches!(options.two_electron_mode, DftTwoElectronMode::Rijk(_));
    // An exact reference without retained integrals was built directly; its
    // derivative integrals are computed on the fly in either case. The fitting
    // model itself was compared by `gradient_reference.validate` above.
    if fitted && rks.packed_ao_electron_repulsion_integrals.is_some() {
        bail!("RKS gradient two-electron model does not match the SCF reference");
    }
    if !rks.converged || !rks.exact_exchange_fraction.is_finite()
        || (fitted && !(0.0..=1.0).contains(&rks.exact_exchange_fraction)) {
        bail!("RKS gradients require a converged supported functional reference");
    }
    let n = rks.density.nrows();
    let o = rks.occupied_orbitals;
    if n == 0 || o == 0 || rks.density.ncols() != n || rks.kohn_sham_matrix.dim() != (n, n)
        || rks.overlap.dim() != (n, n) || rks.molecular_orbitals.nrows() != n
        || rks.molecular_orbitals.ncols() < o || rks.orbital_energies.len() != rks.molecular_orbitals.ncols()
        || o.checked_mul(2) != Some(molecule.electron_count()?)
        || rks.basis_representation != options.basis_representation {
        bail!("invalid RKS gradient reference dimensions or AO representation");
    }
    if !fitted { return Ok(()); }
    let c = rks.molecular_orbitals.slice(ndarray::s![.., ..o]);
    let algebra = LinAlg::new(Backend::Auto)?;
    let fc = algebra.matmul_views(rks.kohn_sham_matrix.view(), c);
    let sc = algebra.matmul_views(rks.overlap.view(), c);
    let mut residual = 0.0;
    for mu in 0..n { for i in 0..o {
        residual += (fc[(mu, i)] - sc[(mu, i)] * rks.orbital_energies[i]).powi(2);
    }}
    let rms = (residual / (n * o) as f64).sqrt();
    if !rms.is_finite() || rms > 1.0e-6 {
        bail!("RI-JK RKS gradient requires stationary canonical orbitals (RMS={rms:e}); tighten SCF thresholds");
    }
    Ok(())
}

/// Terms shared by every RKS gradient regardless of functional family: the
/// one-electron, Coulomb/exchange two-electron, Pulay, and nuclear-repulsion
/// pieces. Only the exchange-correlation term differs between functional rungs.
struct CommonGradientTerms {
    embedding: Option<crate::embedding::EmbeddingGradient>,
    atom_count: usize,
    one_electron_gradient: Vec<[f64; 3]>,
    one_electron_gradient_seconds: f64,
    two_electron_gradient: Vec<[f64; 3]>,
    two_electron_gradient_seconds: f64,
    eri_gradient_statistics: GradientEriStatistics,
    pulay_gradient: Vec<[f64; 3]>,
    pulay_gradient_seconds: f64,
    nuclear_repulsion_gradient: Vec<[f64; 3]>,
    nuclear_repulsion_gradient_seconds: f64,
}

/// The combined driver owns the kernel clone, fitting domain and grid
/// from the SCF. A separate call must prove its kernel's identity before
/// reconstructing the other two inputs.
enum GradientSource {
    Combined(PreparedRksGradient),
    Standalone(FunctionalIdentity),
}

/// Fixed-geometry grid experiment only. Differentiate the verified parent
/// determinant with its original RI provider and parent quadrature, exactly
/// as in the combined GGA driver. Explicitly check the supplied kernel too.
#[cfg(all(test, feature = "libxc"))]
pub(super) fn verified_grid_gga_gradient<F: GgaFunctional>(
    molecule: &mut Molecule,
    result: RksResult,
    options: &RksOptions,
    functional: F,
    prepared: PreparedRksGradient,
) -> Result<RksGradientResult> {
    result
        .gradient_reference
        .validate_functional(FunctionalIdentity::gga(&functional))?;
    restricted_kohn_sham_gga_gradient_with_provider(
        molecule,
        result,
        options,
        functional,
        GradientSource::Combined(prepared),
    )
}

/// Meta-GGA counterpart of the GGA test adapter. The moving-grid tau
/// terms use the same parent grid as the stationary Kohn–Sham operator.
#[cfg(all(test, feature = "libxc"))]
pub(super) fn verified_grid_mgga_gradient<F: MggaFunctional>(
    molecule: &mut Molecule,
    result: RksResult,
    options: &RksOptions,
    functional: F,
    prepared: PreparedRksGradient,
) -> Result<RksGradientResult> {
    result
        .gradient_reference
        .validate_functional(FunctionalIdentity::mgga(&functional))?;
    restricted_kohn_sham_mgga_gradient_with_provider(
        molecule,
        result,
        options,
        functional,
        GradientSource::Combined(prepared),
    )
}

struct GradientInputs {
    common: CommonGradientTerms,
    grid: MolecularGrid,
    grid_seconds: f64,
    gradient_start: Instant,
}

/// Check the stationary state once for every rung. Differentiate the
/// quadrature used in the SCF, including the actual frozen angular orders.
/// Validate it before computing ERI derivatives. An independent RI-JK
/// calculation reconstructs its fitted domain only after these checks.
/// Record setup times in seconds within the single gradient wall clock.
fn prepare_gradient_inputs(
    molecule: &mut Molecule,
    rks: &RksResult,
    options: &RksOptions,
    source: GradientSource,
) -> Result<GradientInputs> {
    validate_rks_reference(molecule, rks, options)?;
    // The core derivative contains no uniform-field dipole derivative.
    if molecule.method.elec_field != [0.0; 3] {
        bail!("RKS nuclear gradients in a uniform electric field are not implemented");
    }
    if (rks.nonlocal_correlation_energy != 0.0 || options.nonlocal_correlation.is_some())
        && (rks.range_separation.is_none() || !options.grid_response) {
        bail!("VV10 derivatives require a separated SCF and moving nonlocal grid");
    }
    let gradient_start = Instant::now();
    let (grid, provider, grid_seconds, fit_seconds) = match source {
        GradientSource::Combined(prepared) => {
            rks.gradient_reference.validate_topology(&prepared.grid)?;
            (prepared.grid, prepared.provider, 0.0, 0.0)
        }
        GradientSource::Standalone(identity) => {
            rks.gradient_reference.validate_functional(identity)?;
            let grid_start = Instant::now();
            let grid = MolecularGrid::build(molecule, &options.grid)?;
            rks.gradient_reference.validate_topology(&grid)?;
            let grid_seconds = grid_start.elapsed().as_secs_f64();
            let fit_start = Instant::now();
            let provider = if rks.range_separation.is_some() {
                None
            } else {
                prepare_rijk(molecule, options)?
            };
            (grid, provider, grid_seconds, fit_start.elapsed().as_secs_f64())
        }
    };
    let mut common = prepare_common_gradient_terms(molecule, rks, options, provider.as_ref())?;
    if let Some(timings) = &mut common.eri_gradient_statistics.rijk {
        timings.setup_seconds = fit_seconds;
    }
    Ok(GradientInputs { common, grid, grid_seconds, gradient_start })
}

/// Form the one- and two-electron, Pulay and nuclear terms in Eh/bohr for
/// a validated wavefunction. Only the XC quadrature remains rung-specific.
fn prepare_common_gradient_terms(
    molecule: &mut Molecule,
    rks: &RksResult,
    options: &RksOptions,
    provider: Option<&RiJkProvider>,
) -> Result<CommonGradientTerms> {
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let atom_count = molecule.atom.len();
    let cartesian_nao = molecule.ao_data_flat.len();
    let spherical_basis = (rks.basis_representation == RhfBasisRepresentation::Spherical)
        .then(|| MolecularSphericalBasis::new(molecule));
    let wavefunction_nao = spherical_basis
        .as_ref()
        .map(MolecularSphericalBasis::spherical_count)
        .unwrap_or(cartesian_nao);
    if rks.density.dim() != (wavefunction_nao, wavefunction_nao)
        || rks.molecular_orbitals.nrows() != wavefunction_nao
    {
        bail!("RKS gradient molecule and wavefunction dimensions do not match");
    }

    let cartesian_density = if let Some(basis) = &spherical_basis {
        basis.back_transform_density(&rks.density)?
    } else {
        rks.density.clone()
    };
    let one_electron_build = build_one_electron_gradient(molecule, &cartesian_density)?;

    // The ERI-derivative engine indexes AOs in the *wavefunction* basis, so it
    // takes the untransformed density: the spherical one on the spherical path,
    // where `cartesian_density` above has a different AO dimension entirely once
    // any shell reaches angular momentum two (six Cartesian d components versus
    // five spherical ones). Only the one-electron and Pulay terms below, which
    // run over `molecule.ao_data_flat`, want the back-transformed density.
    let two_electron_start = Instant::now();
    let (mut two_electron_gradient, eri_gradient_statistics) = match &options.two_electron_mode {
        DftTwoElectronMode::Exact => build_restricted_two_electron_gradient(
            molecule,
            options,
            &rks.density,
            atom_count,
            spherical_basis.is_some(),
            if rks.range_separation.is_some() {0.0} else {rks.exact_exchange_fraction},
        )?,
        DftTwoElectronMode::Rijk(_) if rks.range_separation.is_some() => {
            // The separated SCF fits the full and screened interactions
            // independently, so a single conventional provider cannot be reused.
            let reference = super::super::orbital_response::restricted(molecule, rks)?;
            let gradient = super::super::orbital_response::separated_fit(
                molecule, &reference, options, rks.range_separation,
            )?;
            (gradient, GradientEriStatistics::default())
        }
        DftTwoElectronMode::Rijk(_) => {
            let provider = provider.ok_or_else(|| anyhow::anyhow!(
                "RI-JK RKS gradient requires the matching fitting provider"
            ))?;
            let occupied = (0..rks.occupied_orbitals).collect::<Vec<_>>();
            let fitted = provider.restricted_gradient(
                molecule, &rks.density, &rks.molecular_orbitals, &occupied,
                rks.exact_exchange_fraction,
            )?;
            (fitted.total, GradientEriStatistics {
                rijk: Some(fitted.timings), ..Default::default()
            })
        }
    };
    if let (DftTwoElectronMode::Exact, Some(kernel)) = (&options.two_electron_mode, rks.range_separation) {
        // J always uses full Coulomb ERIs. The weighted SR/LR exchange
        // derivative is added once; do not also retain the SR fraction of
        // full-range exchange in the OS contraction above.
        let spin_density = &cartesian_density * 0.5;
        let available = crate::numeric::memory::MemoryBudget::from_megabytes(options.max_memory_mb)?.max_bytes()/2;
        let exchange = crate::integrals::range_separated_gradient::exchange_gradient(
            molecule, &spin_density, &spin_density, kernel, available,
        )?;
        for (total, contribution) in two_electron_gradient.iter_mut().zip(exchange) {
            for axis in 0..3 {total[axis] += contribution[axis];}
        }
    }
    let two_electron_gradient_seconds = two_electron_start.elapsed().as_secs_f64();

    let pulay_start = Instant::now();
    let weighted_density = energy_weighted_density(rks)?;
    let cartesian_weighted_density = if let Some(basis) = &spherical_basis {
        basis.back_transform_density(&weighted_density)?
    } else {
        weighted_density
    };
    let pulay_gradient = build_pulay_gradient(molecule, &cartesian_weighted_density)?;
    let pulay_gradient_seconds = pulay_start.elapsed().as_secs_f64();

    let nuclear_start = Instant::now();
    let nuclear_repulsion_gradient = build_nuclear_repulsion_gradient(molecule)?;
    let nuclear_repulsion_gradient_seconds = nuclear_start.elapsed().as_secs_f64();

    Ok(CommonGradientTerms {
        embedding: crate::embedding::scf_gradient(molecule, rks.embedding.as_ref(), &rks.density)?,
        atom_count,
        one_electron_gradient: one_electron_build.gradient,
        one_electron_gradient_seconds: one_electron_build.total_seconds,
        two_electron_gradient,
        two_electron_gradient_seconds,
        eri_gradient_statistics,
        pulay_gradient,
        pulay_gradient_seconds,
        nuclear_repulsion_gradient,
        nuclear_repulsion_gradient_seconds,
    })
}

/// Sums every gradient term and finishes the returned result's timings.
fn assemble_gradient_result(
    rks: RksResult,
    common: CommonGradientTerms,
    xc_gradient: Vec<[f64; 3]>,
    xc_gradient_seconds: f64,
    gradient_start: Instant,
) -> Result<RksGradientResult> {
    let atom_count = common.atom_count;
    let molecular_correction_gradient = rks.molecular_corrections.gradient.clone();
    let molecular_correction_gradient_seconds = rks.timings.molecular_correction_seconds;
    if molecular_correction_gradient.len() != atom_count {
        bail!("RKS molecular-correction gradient has the wrong atom count");
    }
    let mut gradient = vec![[0.0; 3]; atom_count];
    for atom in 0..atom_count {
        for axis in 0..3 {
            gradient[atom][axis] = common.one_electron_gradient[atom][axis]
                + common.two_electron_gradient[atom][axis]
                + xc_gradient[atom][axis]
                + common.pulay_gradient[atom][axis]
                + common.nuclear_repulsion_gradient[atom][axis]
                + molecular_correction_gradient[atom][axis]
                + common.embedding.as_ref().map_or(0.0, |field| field.qm_gradient[atom][axis]);
        }
    }

    // `gradient_start` is taken before the shared terms and the exchange-
    // correlation term alike, so its elapsed time already covers the XC stage;
    // adding `xc_gradient_seconds` on top would count that stage twice.
    let gradient_seconds = gradient_start.elapsed().as_secs_f64();
    let wall_time_seconds = rks.timings.total_seconds + gradient_seconds;
    Ok(RksGradientResult {
        embedding: common.embedding,
        rks,
        gradient,
        one_electron_gradient: common.one_electron_gradient,
        two_electron_gradient: common.two_electron_gradient,
        xc_gradient,
        pulay_gradient: common.pulay_gradient,
        nuclear_repulsion_gradient: common.nuclear_repulsion_gradient,
        molecular_correction_gradient,
        eri_gradient_shell_quartets_considered: common.eri_gradient_statistics.considered,
        eri_gradient_shell_quartets_screened: common.eri_gradient_statistics.screened,
        eri_gradient_shell_quartets_evaluated: common.eri_gradient_statistics.evaluated,
        rijk_gradient_timings: common.eri_gradient_statistics.rijk,
        one_electron_gradient_seconds: common.one_electron_gradient_seconds,
        two_electron_gradient_seconds: common.two_electron_gradient_seconds,
        xc_gradient_seconds,
        pulay_gradient_seconds: common.pulay_gradient_seconds,
        nuclear_repulsion_gradient_seconds: common.nuclear_repulsion_gradient_seconds,
        molecular_correction_gradient_seconds,
        gradient_seconds,
        wall_time_seconds,
    })
}

/// Builds the occupied-orbital energy-weighted AO density used by the Pulay
/// term, exactly as RHF's does from its own result type.
fn energy_weighted_density(rks: &RksResult) -> Result<Array2<f64>> {
    let (nao, number_of_orbitals) = rks.molecular_orbitals.dim();
    if rks.occupied_orbitals > number_of_orbitals
        || rks.occupied_orbitals > rks.orbital_energies.len()
    {
        bail!("RKS occupied-orbital data are incomplete for the Pulay term");
    }

    let mut weighted = Array2::<f64>::zeros((nao, nao));
    for mu in 0..nao {
        for nu in 0..=mu {
            let mut value = 0.0;
            for orbital in 0..rks.occupied_orbitals {
                value += 2.0
                    * rks.orbital_energies[orbital]
                    * rks.molecular_orbitals[(mu, orbital)]
                    * rks.molecular_orbitals[(nu, orbital)];
            }
            weighted[(mu, nu)] = value;
            weighted[(nu, mu)] = value;
        }
    }
    Ok(weighted)
}

/// Supplies the Coulomb plus scaled exact-exchange coefficient of one
/// canonical AO ERI derivative. `a_x = 0` is pure RKS and `a_x = 1` is the
/// closed-shell Hartree--Fock coefficient.
struct RestrictedEriDerivativeDensity<'a> {
    density: &'a Array2<f64>,
    exact_exchange_fraction: f64,
}

impl CanonicalEriDerivativeDensity for RestrictedEriDerivativeDensity<'_> {
    fn canonical_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let mut symmetry_factor = 1.0;
        if mu == nu {
            symmetry_factor *= 0.5;
        }
        if lambda == sigma {
            symmetry_factor *= 0.5;
        }
        if mu == lambda && nu == sigma {
            symmetry_factor *= 0.5;
        }
        symmetry_factor
            * (4.0 * self.density[(mu, nu)] * self.density[(lambda, sigma)]
                - self.exact_exchange_fraction
                    * (self.density[(mu, lambda)] * self.density[(nu, sigma)]
                        + self.density[(mu, sigma)] * self.density[(nu, lambda)]))
    }

    fn canonical_coefficient_with_pair_indices(
        &self,
        _pair_ab: usize,
        _pair_cd: usize,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        self.canonical_coefficient(mu, nu, lambda, sigma)
    }

    fn pure_coulomb_density(&self) -> Option<&Array2<f64>> {
        (self.exact_exchange_fraction == 0.0).then_some(self.density)
    }

    fn restricted_hybrid_density(&self) -> Option<(&Array2<f64>, f64)> {
        Some((self.density, self.exact_exchange_fraction))
    }
}

/// Contracts the restricted Coulomb plus scaled exact-exchange ERI derivative
/// in one traversal, using whichever OS-family engine the calculation requested.
fn build_restricted_two_electron_gradient(
    molecule: &mut Molecule,
    options: &RksOptions,
    density: &Array2<f64>,
    atom_count: usize,
    spherical: bool,
    exact_exchange_fraction: f64,
) -> Result<(Vec<[f64; 3]>, GradientEriStatistics)> {
    if !exact_exchange_fraction.is_finite() || exact_exchange_fraction < 0.0 {
        bail!("RKS gradient exact-exchange fraction must be finite and nonnegative");
    }
    let coefficient_density = RestrictedEriDerivativeDensity {
        density,
        exact_exchange_fraction,
    };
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
            considered: statistics.considered_shell_quartets,
            screened: statistics.schwarz_screened_shell_quartets
                + statistics.csam_screened_shell_quartets
                + statistics.density_screened_shell_quartets,
            evaluated: statistics.evaluated_shell_quartets,
            rijk: None,
        },
    ))
}

/// Pure-Coulomb compatibility entry point used by semilocal UKS gradients.
pub(crate) fn build_coulomb_only_gradient(
    molecule: &mut Molecule,
    options: &RksOptions,
    density: &Array2<f64>,
    atom_count: usize,
    spherical: bool,
) -> Result<(Vec<[f64; 3]>, GradientEriStatistics)> {
    build_restricted_two_electron_gradient(molecule, options, density, atom_count, spherical, 0.0)
}

/// Grid batch size for the XC gradient contraction. A gradient is evaluated
/// once, not once per SCF iteration, so no AO cache is retained here -- only
/// enough batching to spread the work and keep one batch's Hessian block a
/// modest size.
///
/// This is deliberately a quarter of the energy integrator's 512, because a
/// GGA gradient batch holds ten AO arrays (values, three gradients, six
/// Hessian components) where the energy path holds four, so the same point
/// count is two-and-a-half times the working set. On the propanal/def2-SVP
/// benchmark this module is validated against, 128 points was fastest at both
/// ends and scaled best -- 0.61 s at one core and 0.16 s at eight (3.8x),
/// against 0.65/0.25 s (2.6x) at 512 and 0.72/0.28 s at 1024. Larger batches
/// lose on both axes: the block stops fitting in cache, so the several passes
/// each batch makes over it start missing, and the extra memory traffic is
/// exactly what stops the stage scaling past four cores. This is a
/// cache-residency tuning constant, not a correctness one -- retuning it for
/// materially different hardware or AO counts is expected and safe.
const XC_GRADIENT_BATCH_POINTS: usize = 128;

/// AO magnitude below which a basis function is treated as absent from a grid
/// batch, matching `gga_xc_integrator`'s own screening threshold.
///
/// A grid batch is a contiguous run of points on an atom-centred grid, so it is
/// spatially localized and most of a molecule's basis functions are numerically
/// zero across all of its points. Every dominant cost here -- the density
/// contractions, which grow with the square of the AO count, and the per-AO
/// accumulation loops -- shrinks with the retained count instead of the full
/// one, which is why the energy integrator calls this its single largest
/// available saving. The gradient benefits at least as much: it forms four
/// density contractions per batch rather than one.
const AO_SCREENING_THRESHOLD: f64 = 1.0e-14;

/// Basis-function indices that are numerically present somewhere in a batch.
///
/// Screening tests every supplied component, never the value alone: a p-type
/// function vanishes exactly at its own nucleus while its derivative there is
/// maximal, so a value-only test would discard functions that dominate the
/// density gradient and, through it, this gradient's sigma term.
fn active_ao_indices(components: &[&Array2<f64>], threshold: f64) -> Vec<usize> {
    let (number_of_aos, point_count) = components[0].dim();
    (0..number_of_aos)
        .filter(|&ao_index| {
            components.iter().any(|component| {
                (0..point_count).any(|point| component[(ao_index, point)].abs() > threshold)
            })
        })
        .collect()
}

/// Contracts the local-density (LDA) exchange-correlation gradient term.
///
/// Only the density-derivative (`vrho`) piece is needed: an LDA functional's
/// energy density does not depend on the density gradient, so there is no
/// sigma-derivative term and no AO Hessian is evaluated.
fn build_lda_xc_gradient<F: LdaFunctional>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    atom_count: usize,
) -> Result<Vec<[f64; 3]>> {
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    if density.dim() != (number_of_aos, number_of_aos) {
        bail!("RKS LDA XC gradient density does not match the prepared AO basis");
    }
    let ao_atom_indices = basis.ao_atom_indices();

    // Each Rayon worker below calls BLAS inside its own batch. Letting BLAS
    // spawn threads there multiplies the two layers of parallelism together and
    // oversubscribes the machine; pinning it to one thread for the duration of
    // the region leaves all concurrency to Rayon, exactly as the energy-side
    // integrators already do.
    let _blas_guard = SingleThreadedBlas::acquire();

    let ranges = grid_batch_ranges(grid.len());
    let partials = ranges
        .par_iter()
        .map(|&(start, end)| {
            build_lda_xc_gradient_batch(
                &basis,
                grid,
                functional,
                density,
                &ao_atom_indices,
                atom_count,
                start,
                end,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(sum_atom_gradients(atom_count, partials))
}

/// LDA XC gradient contribution from one grid batch.
fn build_lda_xc_gradient_batch<F: LdaFunctional>(
    basis: &PreparedAoBasis,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    ao_atom_indices: &[usize],
    atom_count: usize,
    start: usize,
    end: usize,
) -> Result<Vec<[f64; 3]>> {
    let point_count = end - start;
    let mut gradient = vec![[0.0; 3]; atom_count];
    let ao = basis.evaluate_batch_with_gradient(grid.batch(start..end));

    // A batch far from every nucleus retains no basis function at all, so its
    // density is identically zero and it contributes nothing. Returning early
    // is what makes screening pay off most in the diffuse outer grid regions,
    // which hold a large share of the points.
    let active = active_ao_indices(
        &[
            &ao.values,
            &ao.gradient[0],
            &ao.gradient[1],
            &ao.gradient[2],
        ],
        AO_SCREENING_THRESHOLD,
    );
    if active.is_empty() {
        return Ok(gradient);
    }
    let retained = active.len();

    let values = ao.values.select(Axis(0), &active);
    let ao_gradient = [
        ao.gradient[0].select(Axis(0), &active),
        ao.gradient[1].select(Axis(0), &active),
        ao.gradient[2].select(Axis(0), &active),
    ];
    // Only the retained rows and columns of the density can contribute: every
    // discarded function multiplies a numerically zero AO value and gradient
    // throughout this batch.
    let screened_density = density.select(Axis(0), &active).select(Axis(1), &active);

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the RKS LDA XC gradient")?;
    let c0 = linalg.matmul(&screened_density, &values);

    // Accessed as flat row slices rather than through two-dimensional indexing:
    // that removes a bounds check per element per array and leaves a shape the
    // compiler can vectorize, with every access a contiguous scan along the
    // point axis.
    let values_flat = values
        .as_slice()
        .expect("screened AO values are contiguous");
    let c0_flat = c0
        .as_slice()
        .expect("the density contraction is contiguous");

    let mut rho = vec![0.0; point_count];
    for mu in 0..retained {
        let row = mu * point_count;
        let values_row = &values_flat[row..row + point_count];
        let c0_row = &c0_flat[row..row + point_count];
        for point in 0..point_count {
            rho[point] += values_row[point] * c0_row[point];
        }
    }
    let rho_clamped: Vec<f64> = rho.iter().map(|value| value.max(0.0)).collect();

    let mut outputs = vec![LdaOutput::default(); point_count];
    functional.evaluate_restricted_batch(&rho_clamped, &mut outputs);

    let mut s_val = vec![0.0; point_count];
    for point in 0..point_count {
        let weight = grid.weights()[start + point];
        s_val[point] = -2.0 * weight * outputs[point].restricted_potential();
    }

    let gradient_x = ao_gradient[0]
        .as_slice()
        .expect("screened AO gradients are contiguous");
    let gradient_y = ao_gradient[1]
        .as_slice()
        .expect("screened AO gradients are contiguous");
    let gradient_z = ao_gradient[2]
        .as_slice()
        .expect("screened AO gradients are contiguous");
    for mu in 0..retained {
        let atom = ao_atom_indices[active[mu]];
        let row = mu * point_count;
        let gradient_x_row = &gradient_x[row..row + point_count];
        let gradient_y_row = &gradient_y[row..row + point_count];
        let gradient_z_row = &gradient_z[row..row + point_count];
        let c0_row = &c0_flat[row..row + point_count];
        let mut local = [0.0; 3];
        for point in 0..point_count {
            let factor = s_val[point] * c0_row[point];
            local[0] += gradient_x_row[point] * factor;
            local[1] += gradient_y_row[point] * factor;
            local[2] += gradient_z_row[point] * factor;
        }
        gradient[atom][0] += local[0];
        gradient[atom][1] += local[1];
        gradient[atom][2] += local[2];
    }
    Ok(gradient)
}

/// Contracts the generalized-gradient (GGA) exchange-correlation gradient
/// term, including the density-gradient (sigma) piece that needs the AO
/// Hessian.
fn build_gga_xc_gradient<F: GgaFunctional>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
) -> Result<Vec<[f64; 3]>> {
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    if density.dim() != (number_of_aos, number_of_aos) {
        bail!("RKS GGA XC gradient density does not match the prepared AO basis");
    }
    let ao_atom_indices = basis.ao_atom_indices();

    // See the matching comment in `build_lda_xc_gradient`: BLAS is pinned to one
    // thread so Rayon is the only layer of parallelism inside the region.
    let _blas_guard = SingleThreadedBlas::acquire();

    let profile = std::env::var_os("BEHEMOTH_PROFILE_GGA_GRADIENT")
        .map(|_| std::array::from_fn::<_, 4, _>(|_| AtomicU64::new(0)));
    let ranges = grid_batch_ranges(grid.len());
    let partials = ranges
        .par_iter()
        .map(|&(start, end)| {
            build_gga_xc_gradient_batch(
                &basis,
                grid,
                functional,
                density,
                &ao_atom_indices,
                atom_count,
                start,
                end,
                partition,
                profile.as_ref(),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(profile) = profile {
        for (label, value) in ["ao", "density", "contraction", "weights"].iter().zip(profile) {
            eprintln!("GGA_GRAD_WORKER {label} {:.6}", value.load(Ordering::Relaxed) as f64 * 1e-9);
        }
    }
    Ok(sum_atom_gradients(atom_count, partials))
}

fn record_gga_phase(profile: Option<&[AtomicU64; 4]>, phase: usize, start: &mut Instant) {
    if let Some(profile) = profile {
        let now = Instant::now();
        profile[phase].fetch_add(now.duration_since(*start).as_nanos() as u64, Ordering::Relaxed);
        *start = now;
    }
}

/// GGA XC gradient contribution from one grid batch.
///
/// For a density-matrix element weighted bilinear form built from AOs
/// belonging to two atoms, the nuclear derivative has one piece from
/// differentiating each atom's own basis functions. Differentiating the
/// "bra" AO turns its value into a gradient (for the density term) or its
/// gradient into a Hessian (for the density-gradient term); differentiating
/// the "ket" AO instead turns the *other* factor's value or gradient into a
/// derivative. Both pieces are attributed to the atom of the AO whose
/// position was actually varied. See `d0` below for the second, easily
/// overlooked piece the plain density term does not need.
#[allow(clippy::too_many_arguments)]
fn build_gga_xc_gradient_batch<F: GgaFunctional>(
    basis: &PreparedAoBasis,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    ao_atom_indices: &[usize],
    atom_count: usize,
    start: usize,
    end: usize,
    partition: Option<&BeckePartition>,
    profile: Option<&[AtomicU64; 4]>,
) -> Result<Vec<[f64; 3]>> {
    let mut phase_start = Instant::now();
    let point_count = end - start;
    let mut gradient = vec![[0.0; 3]; atom_count];
    // The compact evaluator uses the full evaluator's shell support test.
    // Keep the separate per-AO test on all ten components as well. A p
    // function can vanish on the centre with a nonzero first derivative.
    let (global, ao) = basis.evaluate_compact_batch_with_hessian(grid.batch(start..end));
    let selected = active_ao_indices(
        &[
            &ao.values,
            &ao.gradient[0],
            &ao.gradient[1],
            &ao.gradient[2],
            &ao.hessian[0], &ao.hessian[1], &ao.hessian[2],
            &ao.hessian[3], &ao.hessian[4], &ao.hessian[5],
        ],
        AO_SCREENING_THRESHOLD,
    );
    if selected.is_empty() {
        record_gga_phase(profile, 0, &mut phase_start);
        return Ok(gradient);
    }
    let retained = selected.len();
    let active: Vec<_> = selected.iter().map(|&i| global[i]).collect();

    // Only the value matrix enters a GEMM. All nine derivative rows can
    // be consumed in place through the same local-to-global row map.
    let packed;
    let values = if retained == global.len() {
        &ao.values
    } else {
        packed = ao.values.select(Axis(0), &selected);
        &packed
    };
    let screened_density = Array2::from_shape_fn((retained, retained), |(r, c)| {
        density[(active[r], active[c])]
    });
    record_gga_phase(profile, 0, &mut phase_start);
    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the RKS GGA XC gradient")?;
    // c0 = P . phi contracts the density against AO values, exactly as the
    // energy integrator's density phase does. The three derivative-AO
    // contractions are combined below after the sigma weights are known.
    let c0 = linalg.matmul(&screened_density, values);

    // Flat row slices rather than two-dimensional indexing: one fewer bounds
    // check per element per array, and every access a contiguous scan along the
    // point axis (see `build_lda_xc_gradient_batch`).
    let values_flat = values
        .as_slice()
        .expect("screened AO values are contiguous");
    let gradient_x = ao.gradient[0]
        .as_slice()
        .expect("screened AO gradients are contiguous");
    let gradient_y = ao.gradient[1]
        .as_slice()
        .expect("screened AO gradients are contiguous");
    let gradient_z = ao.gradient[2]
        .as_slice()
        .expect("screened AO gradients are contiguous");
    let c0_flat = c0
        .as_slice()
        .expect("the density contraction is contiguous");
    let hessian_flat = ao.hessian.each_ref().map(|a| a.as_slice().unwrap());

    let mut rho = vec![0.0; point_count];
    let mut grad = [
        vec![0.0; point_count],
        vec![0.0; point_count],
        vec![0.0; point_count],
    ];
    for (mu, &local) in selected.iter().enumerate() {
        let source = local * point_count;
        let row = mu * point_count;
        let values_row = &values_flat[row..row + point_count];
        let gradient_x_row = &gradient_x[source..source + point_count];
        let gradient_y_row = &gradient_y[source..source + point_count];
        let gradient_z_row = &gradient_z[source..source + point_count];
        let c0_row = &c0_flat[row..row + point_count];
        for point in 0..point_count {
            let c0_value = c0_row[point];
            rho[point] += values_row[point] * c0_value;
            grad[0][point] += gradient_x_row[point] * c0_value;
            grad[1][point] += gradient_y_row[point] * c0_value;
            grad[2][point] += gradient_z_row[point] * c0_value;
        }
    }
    for point in 0..point_count {
        for axis in 0..3 {
            grad[axis][point] *= 2.0;
        }
    }
    let rho_clamped: Vec<f64> = rho.iter().map(|value| value.max(0.0)).collect();
    let sigma: Vec<f64> = (0..point_count)
        .map(|point| {
            (grad[0][point].powi(2) + grad[1][point].powi(2) + grad[2][point].powi(2)).max(0.0)
        })
        .collect();

    let mut outputs = vec![GgaOutput::default(); point_count];
    functional.evaluate_restricted_batch(&rho_clamped, &sigma, &mut outputs);

    // s_val and s_grad already fold in the constant factors of the vrho and
    // vsigma contractions, so the per-AO loop below only multiplies AO
    // quantities by these two precomputed per-point scalars.
    let mut s_val = vec![0.0; point_count];
    let mut s_grad = [
        vec![0.0; point_count],
        vec![0.0; point_count],
        vec![0.0; point_count],
    ];
    for point in 0..point_count {
        let weight = grid.weights()[start + point];
        let output = outputs[point];
        s_val[point] = -2.0 * weight * output.restricted_potential();
        // The density-gradient invariant (∇ρ) itself already carries a factor
        // of two relative to the raw bilinear form Σ_mu g_mu c0_mu that Loop
        // A/Loop B below differentiate (see the module documentation), so
        // propagating a further nuclear derivative through it needs a second
        // factor of two beyond the vrho term's single one.
        let factor = -4.0 * weight * output.restricted_sigma_potential();
        for axis in 0..3 {
            s_grad[axis][point] = factor * grad[axis][point];
        }
    }

    // Hessian components in the fixed xx, xy, xz, yy, yz, zz order used by
    // `AoValuesGradientAndHessian`.
    // Pointwise weights commute with the AO-index density contraction:
    // sum_k s_k (P grad_k phi) = P (sum_k s_k grad_k phi).
    // One GEMM replaces three, with no approximation or density threshold.
    let mut weighted_gradient = Array2::<f64>::zeros((retained, point_count));
    for (mu, row) in weighted_gradient.as_slice_mut().unwrap().chunks_mut(point_count).enumerate() {
        let base = selected[mu] * point_count;
        for point in 0..point_count {
            row[point] = s_grad[0][point]*gradient_x[base+point]
                + s_grad[1][point]*gradient_y[base+point]
                + s_grad[2][point]*gradient_z[base+point];
        }
    }
    let beta = linalg.matmul(&screened_density, &weighted_gradient);
    let beta_flat = beta.as_slice().expect("weighted derivative contraction is contiguous");
    record_gga_phase(profile, 1, &mut phase_start);
    let (hessian_xx, hessian_xy, hessian_xz) = (hessian_flat[0], hessian_flat[1], hessian_flat[2]);
    let (hessian_yy, hessian_yz, hessian_zz) = (hessian_flat[3], hessian_flat[4], hessian_flat[5]);

    for (mu, &local) in selected.iter().enumerate() {
        let source = local * point_count;
        let atom = ao_atom_indices[active[mu]];
        let row = mu * point_count;
        let gradient_x_row = &gradient_x[source..source + point_count];
        let gradient_y_row = &gradient_y[source..source + point_count];
        let gradient_z_row = &gradient_z[source..source + point_count];
        let c0_row = &c0_flat[row..row + point_count];
        let beta_row = &beta_flat[row..row + point_count];
        let hessian_xx_row = &hessian_xx[source..source + point_count];
        let hessian_xy_row = &hessian_xy[source..source + point_count];
        let hessian_xz_row = &hessian_xz[source..source + point_count];
        let hessian_yy_row = &hessian_yy[source..source + point_count];
        let hessian_yz_row = &hessian_yz[source..source + point_count];
        let hessian_zz_row = &hessian_zz[source..source + point_count];
        let mut local = [0.0; 3];
        for point in 0..point_count {
            let c0_value = c0_row[point];
            let sx = s_grad[0][point];
            let sy = s_grad[1][point];
            let sz = s_grad[2][point];

            // Density term plus the "ket AO moved" piece of the sigma term:
            // both multiply this AO's own gradient.
            let weighted_beta_factor = s_val[point] * c0_value + beta_row[point];
            let mut contribution = [gradient_x_row[point] * weighted_beta_factor,
                gradient_y_row[point] * weighted_beta_factor,
                gradient_z_row[point] * weighted_beta_factor];

            // The "bra AO moved" piece of the sigma term: this AO's own
            // Hessian, contracted with the same per-point sigma weights.
            contribution[0] += c0_value
                * (sx * hessian_xx_row[point]
                    + sy * hessian_xy_row[point]
                    + sz * hessian_xz_row[point]);
            contribution[1] += c0_value
                * (sx * hessian_xy_row[point]
                    + sy * hessian_yy_row[point]
                    + sz * hessian_yz_row[point]);
            contribution[2] += c0_value
                * (sx * hessian_xz_row[point]
                    + sy * hessian_yz_row[point]
                    + sz * hessian_zz_row[point]);
            for axis in 0..3 {
                local[axis] += contribution[axis];
                if partition.is_some() {
                    // Translating the point is the negative sum of the AO
                    // centre derivatives: reuse the very same contraction.
                    gradient[grid.owners()[start + point]][axis] -= contribution[axis];
                }
            }
        }
        gradient[atom][0] += local[0];
        gradient[atom][1] += local[1];
        gradient[atom][2] += local[2];
    }
    record_gga_phase(profile, 2, &mut phase_start);
    if let Some(partition) = partition {
        let mut scratch = BeckeGradientScratch::new(atom_count);
        let mut dw = vec![[0.0; 3]; atom_count];
        for point in 0..point_count {
            let global = start + point;
            partition.owner_weight_gradient(grid.point(global), grid.owners()[global],
                &mut scratch, &mut dw);
            let factor = grid.base_weights()[global] * outputs[point].energy_density;
            for atom in 0..atom_count { for axis in 0..3 {
                gradient[atom][axis] += factor * dw[atom][axis];
            }}
        }
    }
    record_gga_phase(profile, 3, &mut phase_start);
    Ok(gradient)
}

/// Contracts the complete tau-meta-GGA XC gradient. The rho and sigma
/// pieces deliberately follow Behemoth's established GGA path; the additional
/// tau derivative contracts AO Hessians against `P grad(phi)` for the AO whose
/// nuclear center is displaced.
fn build_mgga_xc_gradient<F: MggaFunctional>(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    atom_count: usize,
    partition: Option<&BeckePartition>,
) -> Result<Vec<[f64; 3]>> {
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let number_of_aos = basis.number_of_aos();
    if density.dim() != (number_of_aos, number_of_aos) {
        bail!("RKS meta-GGA XC gradient density does not match the prepared AO basis");
    }
    let ao_atom_indices = basis.ao_atom_indices();
    let _blas_guard = SingleThreadedBlas::acquire();
    let profile = std::env::var_os("BEHEMOTH_PROFILE_GGA_GRADIENT")
        .map(|_| std::array::from_fn::<_, 4, _>(|_| AtomicU64::new(0)));
    let partials = grid_batch_ranges(grid.len())
        .par_iter()
        .map(|&(start, end)| {
            build_mgga_xc_gradient_batch(
                &basis,
                grid,
                functional,
                density,
                &ao_atom_indices,
                atom_count,
                start,
                end,
                partition,
                profile.as_ref(),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(profile) = profile {
        for (label, value) in ["ao", "density", "contraction", "weights"].iter().zip(profile) {
            eprintln!("GGA_GRAD_WORKER {label} {:.6}", value.load(Ordering::Relaxed) as f64 * 1e-9);
        }
    }
    Ok(sum_atom_gradients(atom_count, partials))
}

/// Pure tau-meta-GGA XC gradient contribution from one grid batch.
///
/// At fixed density matrix and fixed quadrature weights,
///
/// `d tau / d R_Ai = - sum_{mu in A,k} Hessian_mu(i,k) (P grad_k(phi))_mu`.
///
/// This is the same independent AO-center contraction used by MRCC's `grtau`
/// routine, expressed here in Behemoth's screened batch representation. The
/// factor of one follows from the two symmetric differentiated AO positions
/// cancelling tau's defining factor of one half.
#[allow(clippy::too_many_arguments)]
fn build_mgga_xc_gradient_batch<F: MggaFunctional>(
    basis: &PreparedAoBasis,
    grid: &MolecularGrid,
    functional: &F,
    density: &Array2<f64>,
    ao_atom_indices: &[usize],
    atom_count: usize,
    start: usize,
    end: usize,
    partition: Option<&BeckePartition>,
    profile: Option<&[AtomicU64; 4]>,
) -> Result<Vec<[f64; 3]>> {
    let mut phase_start = Instant::now();
    let point_count = end - start;
    let mut gradient = vec![[0.0; 3]; atom_count];
    let (global_aos, ao) = basis.evaluate_compact_batch_with_hessian(grid.batch(start..end));
    let selected = active_ao_indices(
        &[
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
        ],
        AO_SCREENING_THRESHOLD,
    );
    if selected.is_empty() {
        record_gga_phase(profile, 0, &mut phase_start);
        return Ok(gradient);
    }
    let active = selected.iter().map(|&local| global_aos[local]).collect::<Vec<_>>();
    let retained = active.len();
    let values = ao.values.select(Axis(0), &selected);
    let ao_gradient: [Array2<f64>; 3] =
        std::array::from_fn(|axis| ao.gradient[axis].select(Axis(0), &selected));
    let ao_hessian: [Array2<f64>; 6] =
        std::array::from_fn(|component| ao.hessian[component].select(Axis(0), &selected));
    let screened_density = Array2::from_shape_fn((retained, retained), |(r,c)|
        density[(active[r], active[c])]);
    record_gga_phase(profile, 0, &mut phase_start);
    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the RKS meta-GGA XC gradient")?;
    let c0 = linalg.matmul(&screened_density, &values);
    let d0: [Array2<f64>; 3] =
        std::array::from_fn(|axis| linalg.matmul(&screened_density, &ao_gradient[axis]));

    let values_flat = values.as_slice().expect("screened values are row-major");
    let c0_flat = c0.as_slice().expect("density contraction is row-major");
    let gradient_flat = ao_gradient.each_ref().map(|a| a.as_slice().unwrap());
    let d0_flat = d0.each_ref().map(|a| a.as_slice().unwrap());
    let hessian_flat = ao_hessian.each_ref().map(|a| a.as_slice().unwrap());

    let mut rho = vec![0.0; point_count];
    let mut density_gradient: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
    let mut tau = vec![0.0; point_count];
    for mu in 0..retained {
        let row = mu*point_count..(mu+1)*point_count;
        let values = &values_flat[row.clone()];
        let c0 = &c0_flat[row.clone()];
        let [gx,gy,gz] = gradient_flat.map(|a| &a[row.clone()]);
        let [dx,dy,dz] = d0_flat.map(|a| &a[row.clone()]);
        for point in 0..point_count {
            rho[point] += values[point] * c0[point];
            density_gradient[0][point] += gx[point] * c0[point];
            density_gradient[1][point] += gy[point] * c0[point];
            density_gradient[2][point] += gz[point] * c0[point];
            tau[point] += 0.5 * gx[point] * dx[point];
            tau[point] += 0.5 * gy[point] * dy[point];
            tau[point] += 0.5 * gz[point] * dz[point];
        }
    }
    let mut sigma = vec![0.0; point_count];
    for point in 0..point_count {
        if rho[point] < -1.0e-10 || tau[point] < -1.0e-10 {
            bail!(
                "RKS meta-GGA gradient descriptors are invalid at point {}: rho={:.8e}, tau={:.8e}",
                start + point,
                rho[point],
                tau[point]
            );
        }
        rho[point] = rho[point].max(0.0);
        tau[point] = tau[point].max(0.0);
        for component in &mut density_gradient {
            component[point] *= 2.0;
        }
        sigma[point] = (0..3)
            .map(|axis| density_gradient[axis][point].powi(2))
            .sum::<f64>()
            .max(0.0);
        if !rho[point].is_finite() || !sigma[point].is_finite() || !tau[point].is_finite() {
            bail!(
                "RKS meta-GGA gradient descriptor is non-finite at point {}",
                start + point
            );
        }
    }

    let mut outputs = vec![MggaOutput::default(); point_count];
    functional.evaluate_restricted_batch(&rho, &sigma, &tau, &mut outputs);
    let mut s_val = vec![0.0; point_count];
    let mut s_grad: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
    let mut s_tau = vec![0.0; point_count];
    for point in 0..point_count {
        let output = outputs[point];
        let weight = grid.weights()[start + point];
        if !output.restricted_potential().is_finite()
            || !output.restricted_sigma_potential().is_finite()
            || !output.restricted_tau_potential().is_finite()
        {
            bail!(
                "RKS meta-GGA functional derivative is non-finite at point {}",
                start + point
            );
        }
        s_val[point] = -2.0 * weight * output.restricted_potential();
        let sigma_factor = -4.0 * weight * output.restricted_sigma_potential();
        for axis in 0..3 {
            s_grad[axis][point] = sigma_factor * density_gradient[axis][point];
        }
        s_tau[point] = -weight * output.restricted_tau_potential();
    }
    record_gga_phase(profile, 1, &mut phase_start);

    for mu in 0..retained {
        let atom = ao_atom_indices[active[mu]];
        let row = mu*point_count..(mu+1)*point_count;
        let c0_row = &c0_flat[row.clone()];
        let [gx,gy,gz] = gradient_flat.map(|a| &a[row.clone()]);
        let [dx_row,dy_row,dz_row] = d0_flat.map(|a| &a[row.clone()]);
        let [hxx_row,hxy_row,hxz_row,hyy_row,hyz_row,hzz_row] =
            hessian_flat.map(|a| &a[row.clone()]);
        let mut local = [0.0; 3];
        for point in 0..point_count {
            let sx = s_grad[0][point];
            let sy = s_grad[1][point];
            let sz = s_grad[2][point];
            let c0_value = c0_row[point];
            let weighted_gradient = s_val[point] * c0_value
                + sx * dx_row[point]
                + sy * dy_row[point]
                + sz * dz_row[point];
            let mut contribution = [gx[point]*weighted_gradient,
                gy[point]*weighted_gradient, gz[point]*weighted_gradient];

            let hxx = hxx_row[point];
            let hxy = hxy_row[point];
            let hxz = hxz_row[point];
            let hyy = hyy_row[point];
            let hyz = hyz_row[point];
            let hzz = hzz_row[point];
            contribution[0] += c0_value * (sx * hxx + sy * hxy + sz * hxz);
            contribution[1] += c0_value * (sx * hxy + sy * hyy + sz * hyz);
            contribution[2] += c0_value * (sx * hxz + sy * hyz + sz * hzz);

            let tau_weight = s_tau[point];
            let dx = dx_row[point];
            let dy = dy_row[point];
            let dz = dz_row[point];
            contribution[0] += tau_weight * (hxx * dx + hxy * dy + hxz * dz);
            contribution[1] += tau_weight * (hxy * dx + hyy * dy + hyz * dz);
            contribution[2] += tau_weight * (hxz * dx + hyz * dy + hzz * dz);
            for axis in 0..3 {
                local[axis] += contribution[axis];
                if partition.is_some() {
                    // Moving the point differentiates every AO with the
                    // opposite sign to moving its center, including tau.
                    gradient[grid.owners()[start + point]][axis] -= contribution[axis];
                }
            }
        }
        for axis in 0..3 {
            gradient[atom][axis] += local[axis];
        }
    }
    record_gga_phase(profile, 2, &mut phase_start);
    if let Some(partition) = partition {
        let mut scratch = BeckeGradientScratch::new(atom_count);
        let mut dw = vec![[0.0; 3]; atom_count];
        for point in 0..point_count {
            let global = start + point;
            partition.owner_weight_gradient(grid.point(global), grid.owners()[global],
                &mut scratch, &mut dw);
            let factor = grid.base_weights()[global] * outputs[point].energy_density;
            for atom in 0..atom_count { for axis in 0..3 {
                gradient[atom][axis] += factor * dw[atom][axis];
            }}
        }
    }
    record_gga_phase(profile, 3, &mut phase_start);
    Ok(gradient)
}

/// Splits a grid of the given length into fixed-size contiguous batches.
fn grid_batch_ranges(grid_len: usize) -> Vec<(usize, usize)> {
    (0..grid_len)
        .step_by(XC_GRADIENT_BATCH_POINTS)
        .map(|start| (start, (start + XC_GRADIENT_BATCH_POINTS).min(grid_len)))
        .collect()
}

/// Reduces one atom-indexed gradient partial per batch into a single total.
fn sum_atom_gradients(atom_count: usize, partials: Vec<Vec<[f64; 3]>>) -> Vec<[f64; 3]> {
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

fn print_gradient_result(molecule: &Molecule, functional_name: &str, result: &RksGradientResult) {
    println!();
    println!("Analytical RKS ({functional_name}) nuclear gradient");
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
        "One-electron gradient time:        {:14.6} s",
        result.one_electron_gradient_seconds
    );
    println!(
        "Two-electron ERI gradient time:    {:14.6} s",
        result.two_electron_gradient_seconds
    );
    if let Some(t) = &result.rijk_gradient_timings {
        println!("RI gradient additional setup time: {:12.6} s", t.setup_seconds);
        println!("RI density projection time:      {:14.6} s", t.projection_seconds);
        println!("RI occupied transform time:      {:14.6} s", t.occupied_transform_seconds);
        println!("RI gradient metric solve time:   {:14.6} s", t.metric_solve_seconds);
        println!("RI metric adjoint time:          {:14.6} s", t.metric_adjoint_seconds);
        println!("RI three-center adjoint time:    {:14.6} s", t.three_center_adjoint_seconds);
        println!("RI three-center derivative time: {:14.6} s", t.three_center_derivative_seconds);
        println!("RI metric derivative time:       {:14.6} s", t.metric_derivative_seconds);
    } else {
        println!(
            "ERI-gradient shell quartets:      {:14} evaluated / {} considered",
            result.eri_gradient_shell_quartets_evaluated, result.eri_gradient_shell_quartets_considered
        );
    }
    println!(
        "Exchange-correlation gradient time: {:12.6} s",
        result.xc_gradient_seconds
    );
    println!(
        "Pulay overlap gradient time:       {:14.6} s",
        result.pulay_gradient_seconds
    );
    println!(
        "Nuclear repulsion gradient time:   {:14.6} s",
        result.nuclear_repulsion_gradient_seconds
    );
    println!(
        "Complete gradient time:            {:14.6} s",
        result.gradient_seconds
    );
    println!(
        "RKS plus gradient wall time:       {:14.6} s",
        result.wall_time_seconds
    );
    println!();
}

impl Molecule {
    /// Runs closed-shell RKS with an arbitrary generalized-gradient functional
    /// followed by its analytical nuclear gradient.
    pub fn density_functional_closed_shell_gga_gradient<F: GgaFunctional>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
    ) -> Result<RksGradientResult> {
        restricted_kohn_sham_gga_gradient(self, options, functional, functional_name)
    }

    /// Runs closed-shell RKS with a full-range global-hybrid GGA followed by
    /// its analytical nuclear gradient.
    pub fn density_functional_closed_shell_hybrid_gga_gradient<F: GgaFunctional>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
        exact_exchange_fraction: f64,
    ) -> Result<RksGradientResult> {
        restricted_kohn_sham_hybrid_gga_gradient(
            self,
            options,
            functional,
            functional_name,
            exact_exchange_fraction,
        )
    }

    /// Runs closed-shell generalized Kohn--Sham SCF with an arbitrary pure
    /// tau-meta-GGA followed by its analytical nuclear gradient.
    pub fn density_functional_closed_shell_mgga_gradient<F: MggaFunctional>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
    ) -> Result<RksGradientResult> {
        restricted_kohn_sham_mgga_gradient(self, options, functional, functional_name)
    }

    /// Runs closed-shell RKS with a full-range hybrid tau-meta-GGA followed by
    /// its analytical nuclear gradient.
    pub fn density_functional_closed_shell_hybrid_mgga_gradient<F: MggaFunctional>(
        &mut self,
        options: &RksOptions,
        functional: F,
        functional_name: &str,
        exact_exchange_fraction: f64,
    ) -> Result<RksGradientResult> {
        restricted_kohn_sham_hybrid_mgga_gradient(
            self,
            options,
            functional,
            functional_name,
            exact_exchange_fraction,
        )
    }

    /// Runs closed-shell RKS with a local-density functional followed by its
    /// analytical nuclear gradient.
    pub fn density_functional_closed_shell_gradient(
        &mut self,
        options: &RksOptions,
    ) -> Result<RksGradientResult> {
        restricted_kohn_sham_lda_gradient(self, options)
    }

    /// Runs closed-shell RKS with a complete LibXC exchange-correlation
    /// method, named by `spec`, followed by its analytical nuclear gradient.
    /// See `density_functional_closed_shell_libxc` for the exact meaning of
    /// `spec`.
    #[cfg(feature = "libxc")]
    pub fn density_functional_closed_shell_libxc_gradient(
        &mut self,
        options: &RksOptions,
        spec: &str,
    ) -> Result<RksGradientResult> {
        let result = self.density_functional_closed_shell_libxc_gradient_inner(options, spec)?;
        super::scf::record_for_dynamics(self, &result.rks);
        Ok(result)
    }

    #[cfg(feature = "libxc")]
    fn density_functional_closed_shell_libxc_gradient_inner(
        &mut self,
        options: &RksOptions,
        spec: &str,
    ) -> Result<RksGradientResult> {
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
                restricted_kohn_sham_lda_gradient_with_functional(self, options, functional, name)
            }
            LibxcSemilocalFamily::Gga => {
                let functional = LibxcAssembledGga::parse(spec)?;
                let name = options.display_functional_name(functional.name());
                restricted_kohn_sham_gga_gradient(self, options, functional, name)
            }
            LibxcSemilocalFamily::HybridGga => {
                let functional = LibxcHybridGga::new_for_scf(spec)?;
                if let Some(kernel) = functional.range_separation() {
                    anyhow::ensure!(options.range_cholesky_threshold.is_none(),
                        "Cholesky range-separated gradients are unavailable");
                    // Retain a named recipe's geometry-only corrections.
                    // A published replacement can disable VV10. ω stays fixed.
                    let mut configured = options.clone();
                    // The LibXC identifier alone is shared by wB97X-V,
                    // wB97X-D3BJ and wB97X-D4. Keep the original recipe.
                    if let Some(recipe) = recipe {
                        recipe.configure(&mut configured)?;
                    }
                    configured.nonlocal_correlation = if configured.nonlocal.enabled {
                        functional.vv10_parameters()?
                    } else { None };
                    let name = configured.display_functional_name(functional.name()).to_string();
                    let started = Instant::now();
                    let rks = super::scf::restricted_kohn_sham_range_separated_gga(
                        self, &configured, functional.clone(), &name, kernel,
                    )?;
                    let mut result = restricted_kohn_sham_gga_gradient_from_result(self, rks, &configured, functional)?;
                    result.wall_time_seconds = started.elapsed().as_secs_f64();
                    if configured.verbosity>0 {print_gradient_result(self, &name, &result);}
                    return Ok(result);
                }
                // Preserve the complete-method rejection for any global
                // hybrid carrying a nonlocal term this driver cannot supply.
                let functional = LibxcHybridGga::new(spec)?;
                let exact_exchange_fraction = functional.exact_exchange_fraction();
                let name = options.display_functional_name(functional.name());
                restricted_kohn_sham_hybrid_gga_gradient(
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
                restricted_kohn_sham_mgga_gradient(self, options, functional, name)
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
                    let (rks, prepared) = super::scf::restricted_kohn_sham_mgga_with_exact_exchange(
                        self, &configured, functional.clone(), name, exact_exchange_fraction,
                        Some(kernel),
                    )?;
                    let mut result = restricted_kohn_sham_mgga_gradient_with_provider(
                        self, rks, &configured, functional, GradientSource::Combined(prepared),
                    )?;
                    result.wall_time_seconds = start.elapsed().as_secs_f64();
                    if configured.verbosity > 0 {
                        print_gradient_result(self, name, &result);
                    }
                    return Ok(result);
                }
                anyhow::ensure!(functional.vv10_parameters()?.is_none(),
                    "global hybrid meta-GGA with VV10 is unavailable");
                let name = options.display_functional_name(functional.name());
                restricted_kohn_sham_hybrid_mgga_gradient(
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
    /// (see `Pbeh3cGga`), followed by its analytical nuclear gradient.
    #[cfg(feature = "libxc")]
    pub fn density_functional_closed_shell_pbeh_3c_gradient(
        &mut self,
        options: &RksOptions,
    ) -> Result<RksGradientResult> {
        use super::super::functionals::Pbeh3cGga;
        let functional = Pbeh3cGga::new()?;
        let name = options.display_functional_name("PBEh-3c");
        restricted_kohn_sham_hybrid_gga_gradient(
            self,
            options,
            functional,
            name,
            Pbeh3cGga::EXACT_EXCHANGE_FRACTION,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::functionals::Pbe;
    use super::super::super::GridPruning;
    use super::*;

    #[derive(Clone, Copy)]
    struct TauOnly;

    impl MggaFunctional for TauOnly {
        fn name(&self) -> &'static str {
            "TAU-ONLY-GRADIENT-TEST"
        }

        fn evaluate(
            &self,
            _rho_alpha: f64,
            _rho_beta: f64,
            _sigma_aa: f64,
            _sigma_ab: f64,
            _sigma_bb: f64,
            tau_alpha: f64,
            tau_beta: f64,
        ) -> MggaOutput {
            const FACTOR: f64 = 0.37;
            MggaOutput {
                energy_density: FACTOR * (tau_alpha + tau_beta),
                potential_tau_alpha: FACTOR,
                potential_tau_beta: FACTOR,
                ..MggaOutput::default()
            }
        }
    }

    const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

    fn exact_test_options() -> RksOptions {
        let mut options = RksOptions {
            energy_tolerance: 1.0e-11,
            density_tolerance: 1.0e-9,
            verbosity: 0,
            ..RksOptions::default()
        };
        options.grid.pruning = GridPruning::None;
        options
    }

    #[test]
    fn pbe_gga_gradient_matches_energy_finite_difference() {
        let options = exact_test_options();
        let mut reference = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
        let analytic =
            restricted_kohn_sham_gga_gradient(&mut reference, &options, Pbe, "PBE-GGA").unwrap();

        let step = 1.0e-4;
        let axis = 2;
        let atom = 1;

        let mut plus = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
        plus.atom[atom].coord[axis] += step;
        plus.xyz[atom][axis] += step;
        let plus_energy = restricted_kohn_sham_gga(&mut plus, &options, Pbe, "PBE-GGA")
            .unwrap()
            .total_energy;

        let mut minus = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
        minus.atom[atom].coord[axis] -= step;
        minus.xyz[atom][axis] -= step;
        let minus_energy = restricted_kohn_sham_gga(&mut minus, &options, Pbe, "PBE-GGA")
            .unwrap()
            .total_energy;

        let finite_difference = (plus_energy - minus_energy) / (2.0 * step);
        assert!(
            (analytic.gradient[atom][axis] - finite_difference).abs() < 2.0e-6,
            "analytic={} finite_difference={}",
            analytic.gradient[atom][axis],
            finite_difference
        );
    }

    #[test]
    fn gga_xc_gradient_matches_frozen_density_finite_difference() {
        use super::super::super::gga_xc_integrator::PreparedGgaXcIntegrator;

        let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        let options = exact_test_options();
        let representation = options.basis_representation;

        let rks = restricted_kohn_sham_lda(&mut molecule, &options).unwrap();
        let density = rks.density.clone();

        let grid = MolecularGrid::build(&molecule, &options.grid).unwrap();
        let analytic = build_gga_xc_gradient(
            &molecule,
            representation,
            &grid,
            &Pbe,
            &density,
            molecule.atom.len(),
            None,
        )
        .unwrap();

        let step = 1.0e-4;
        let atom = 1;
        let axis = 2;

        let mut plus = molecule.clone();
        plus.atom[atom].coord[axis] += step;
        plus.xyz[atom][axis] += step;
        let plus_grid = MolecularGrid::build(&plus, &options.grid).unwrap();
        let plus_integrator = PreparedGgaXcIntegrator::new(
            &plus,
            representation,
            plus_grid,
            Pbe,
            options.max_memory_mb,
        )
        .unwrap();
        let plus_xc = plus_integrator.integrate(&density).unwrap().xc_energy;

        let mut minus = molecule.clone();
        minus.atom[atom].coord[axis] -= step;
        minus.xyz[atom][axis] -= step;
        let minus_grid = MolecularGrid::build(&minus, &options.grid).unwrap();
        let minus_integrator = PreparedGgaXcIntegrator::new(
            &minus,
            representation,
            minus_grid,
            Pbe,
            options.max_memory_mb,
        )
        .unwrap();
        let minus_xc = minus_integrator.integrate(&density).unwrap().xc_energy;

        // The finite difference rebuilds the grid at each displaced geometry,
        // so it also contains the Becke partition-weight derivative this
        // implementation deliberately omits (see the module documentation).
        // That term, not an error in the analytic expression, sets the floor on
        // the agreement reachable here.
        let finite_difference = (plus_xc - minus_xc) / (2.0 * step);
        assert!(
            (analytic[atom][axis] - finite_difference).abs() < 1.0e-5,
            "analytic={} finite_difference={}",
            analytic[atom][axis],
            finite_difference
        );
    }

    #[test]
    fn tau_xc_gradient_matches_frozen_density_finite_difference() {
        use super::super::super::mgga_xc_integrator::PreparedMggaXcIntegrator;

        let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        let options = exact_test_options();
        let representation = options.basis_representation;
        let density = restricted_kohn_sham_lda(&mut molecule, &options)
            .unwrap()
            .density;
        let grid = MolecularGrid::build(&molecule, &options.grid).unwrap();
        let analytic = build_mgga_xc_gradient(
            &molecule,
            representation,
            &grid,
            &TauOnly,
            &density,
            molecule.atom.len(),
            None,
        )
        .unwrap();

        let step = 1.0e-4;
        let atom = 1;
        let axis = 2;
        let displaced_energy = |displacement: f64| {
            let mut displaced = molecule.clone();
            displaced.atom[atom].coord[axis] += displacement;
            displaced.xyz[atom][axis] += displacement;
            let grid = MolecularGrid::build(&displaced, &options.grid).unwrap();
            PreparedMggaXcIntegrator::new(
                &displaced,
                representation,
                grid,
                TauOnly,
                options.max_memory_mb,
            )
            .unwrap()
            .integrate(&density)
            .unwrap()
            .xc_energy
        };
        let finite_difference = (displaced_energy(step) - displaced_energy(-step)) / (2.0 * step);
        assert!(
            (analytic[atom][axis] - finite_difference).abs() < 1.0e-5,
            "tau analytic={} finite_difference={}",
            analytic[atom][axis],
            finite_difference
        );
    }

    #[cfg(feature = "libxc")]
    #[test]
    fn rijk_mgga_fused_grid_response_matches_separate_oracle() {
        use super::super::super::functionals::LibxcAssembledMgga;
        let mut molecule = Molecule::new(
            "3
Distorted water
O .12 -.07 .18
H .04 .77 -.43
H -.08 -.68 -.57
"
        ).basis("def2-svp");
        let mut options = exact_test_options();
        options.grid.radial_points = 30;
        options.grid.angular_points = 110;
        options.grid.weight_cutoff = 0.0;
        let density = restricted_kohn_sham_lda(&mut molecule, &options).unwrap().density;
        let functional = LibxcAssembledMgga::parse("mgga_x_r2scan+mgga_c_r2scan").unwrap();
        let grid = MolecularGrid::build(&molecule, &options.grid).unwrap();
        let partition = BeckePartition::new(
            &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
            &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
            options.grid.radius_adjustment,
        ).unwrap();
        let mut oracle = build_mgga_xc_gradient(&molecule, options.basis_representation,
            &grid, &functional, &density, molecule.atom.len(), None).unwrap();
        let spin = &density * 0.5;
        let response = super::super::super::grid_response::mgga(
            &molecule, &options, &grid, &functional, &spin, &spin,
        ).unwrap();
        super::super::super::grid_response::add(&mut oracle, &response);
        for ordered in [false, true] {
            let candidate_grid = if ordered { grid.clone().spatially_ordered(XC_GRADIENT_BATCH_POINTS) }
                                 else { grid.clone() };
            let fused = build_mgga_xc_gradient(&molecule, options.basis_representation,
                &candidate_grid, &functional, &density, molecule.atom.len(), Some(&partition)).unwrap();
            let error = fused.iter().flatten().zip(oracle.iter().flatten())
                .map(|(a,b)| (a-b).abs()).fold(0.0, f64::max);
            eprintln!("fused meta grid response ordered={ordered}: max difference={error:e}");
            assert!(error < 1e-10, "fused meta grid-response error {error:e}");
        }
    }

    #[cfg(feature = "libxc")]
    #[test]
    fn r2scan_gradient_matches_total_energy_finite_difference() {
        use super::super::super::functionals::LibxcAssembledMgga;

        let options = exact_test_options();
        let specification = "mgga_x_r2scan+mgga_c_r2scan";
        let functional = LibxcAssembledMgga::parse(specification).unwrap();
        let mut reference = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
        let analytic = restricted_kohn_sham_mgga_gradient(
            &mut reference,
            &options,
            functional.clone(),
            "r2SCAN",
        )
        .unwrap();

        let step = 1.0e-4;
        let atom = 1;
        let axis = 2;
        let displaced_energy = |displacement: f64| {
            let mut displaced = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
            displaced.atom[atom].coord[axis] += displacement;
            displaced.xyz[atom][axis] += displacement;
            restricted_kohn_sham_mgga(&mut displaced, &options, functional.clone(), "r2SCAN")
                .unwrap()
                .total_energy
        };
        let finite_difference = (displaced_energy(step) - displaced_energy(-step)) / (2.0 * step);
        assert!(
            (analytic.gradient[atom][axis] - finite_difference).abs() < 2.0e-5,
            "r2SCAN analytic={} finite_difference={}",
            analytic.gradient[atom][axis],
            finite_difference
        );
    }

    #[test]
    fn lda_gradient_matches_energy_finite_difference() {
        let options = exact_test_options();
        let mut reference = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        let analytic = restricted_kohn_sham_lda_gradient(&mut reference, &options).unwrap();

        let step = 1.0e-4;
        let axis = 2;
        let atom = 1;

        let mut plus = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        plus.atom[atom].coord[axis] += step;
        plus.xyz[atom][axis] += step;
        let plus_energy = restricted_kohn_sham_lda(&mut plus, &options)
            .unwrap()
            .total_energy;

        let mut minus = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        minus.atom[atom].coord[axis] -= step;
        minus.xyz[atom][axis] -= step;
        let minus_energy = restricted_kohn_sham_lda(&mut minus, &options)
            .unwrap()
            .total_energy;

        // Tolerance is set by the omitted Becke grid-weight derivative, which
        // the finite difference includes and the analytic gradient does not.
        let finite_difference = (plus_energy - minus_energy) / (2.0 * step);
        assert!(
            (analytic.gradient[atom][axis] - finite_difference).abs() < 1.0e-5,
            "analytic={} finite_difference={}",
            analytic.gradient[atom][axis],
            finite_difference
        );
    }

    #[test]
    fn pbe_gga_gradient_matches_energy_finite_difference_through_d_shells() {
        let options = exact_test_options();
        let mut reference = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        let analytic =
            restricted_kohn_sham_gga_gradient(&mut reference, &options, Pbe, "PBE-GGA").unwrap();

        let step = 1.0e-4;
        let axis = 2;
        let atom = 1;

        let mut plus = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        plus.atom[atom].coord[axis] += step;
        plus.xyz[atom][axis] += step;
        let plus_energy = restricted_kohn_sham_gga(&mut plus, &options, Pbe, "PBE-GGA")
            .unwrap()
            .total_energy;

        let mut minus = Molecule::new(WATER).charge(0).multi(1).basis("def2-svp");
        minus.atom[atom].coord[axis] -= step;
        minus.xyz[atom][axis] -= step;
        let minus_energy = restricted_kohn_sham_gga(&mut minus, &options, Pbe, "PBE-GGA")
            .unwrap()
            .total_energy;

        let finite_difference = (plus_energy - minus_energy) / (2.0 * step);
        assert!(
            (analytic.gradient[atom][axis] - finite_difference).abs() < 2.0e-5,
            "analytic={} finite_difference={}",
            analytic.gradient[atom][axis],
            finite_difference
        );
    }

    #[cfg(feature = "libxc")]
    #[test]
    fn libxc_blyp_gradient_matches_energy_finite_difference() {
        let options = exact_test_options();
        let mut reference = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
        let analytic = reference
            .density_functional_closed_shell_libxc_gradient(&options, "gga_x_b88+gga_c_lyp")
            .unwrap();

        let step = 1.0e-4;
        let axis = 2;
        let atom = 1;

        let mut plus = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
        plus.atom[atom].coord[axis] += step;
        plus.xyz[atom][axis] += step;
        let plus_energy = plus
            .density_functional_closed_shell_libxc(&options, "gga_x_b88+gga_c_lyp")
            .unwrap()
            .total_energy;

        let mut minus = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
        minus.atom[atom].coord[axis] -= step;
        minus.xyz[atom][axis] -= step;
        let minus_energy = minus
            .density_functional_closed_shell_libxc(&options, "gga_x_b88+gga_c_lyp")
            .unwrap()
            .total_energy;

        let finite_difference = (plus_energy - minus_energy) / (2.0 * step);
        assert!(
            (analytic.gradient[atom][axis] - finite_difference).abs() < 2.0e-6,
            "analytic={} finite_difference={}",
            analytic.gradient[atom][axis],
            finite_difference
        );
    }

    #[cfg(feature = "libxc")]
    #[test]
    fn libxc_pbe0_gradient_matches_energy_finite_difference() {
        let options = exact_test_options();
        let mut reference = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
        let analytic = reference
            .density_functional_closed_shell_libxc_gradient(&options, "hyb_gga_xc_pbeh")
            .unwrap();

        let step = 1.0e-4;
        let axis = 2;
        let atom = 1;
        let displaced_energy = |displacement: f64| {
            let mut molecule = Molecule::new(WATER).charge(0).multi(1).basis("sto-3g");
            molecule.atom[atom].coord[axis] += displacement;
            molecule.xyz[atom][axis] += displacement;
            molecule
                .density_functional_closed_shell_libxc(&options, "hyb_gga_xc_pbeh")
                .unwrap()
                .total_energy
        };
        let finite_difference = (displaced_energy(step) - displaced_energy(-step)) / (2.0 * step);
        assert!(
            (analytic.gradient[atom][axis] - finite_difference).abs() < 2.0e-6,
            "PBE0 analytic={} finite_difference={}",
            analytic.gradient[atom][axis],
            finite_difference
        );
    }
}
