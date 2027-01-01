//! Restricted Kohn-Sham DFT driven entirely by the NAO backend.
//!
//! Structurally this is [`super::scf::restricted_hartree_fock_nao`] with the
//! exchange term replaced by a functional:
//!
//! ```text
//! F = H_core + J[D] - (a_x/2) K[D] + V_xc[D]
//! E_elec = tr[D H_core] + 1/2 tr[D J] - (a_x/4) tr[D K] + E_xc
//! ```
//!
//! `a_x` is zero for a pure functional, so no exchange matrix is built at all
//! in that case, which is the whole cost argument for semilocal DFT here.
//! Everything else -- the metric, the three-centre tensor, the initial guess,
//! and the SCF loop itself -- is shared with Hartree-Fock rather than copied.

use anyhow::{bail, Context, Result};
use ndarray::Array2;
use std::sync::Arc;

use crate::lowdin_gendiag::lowdin_orthogonalizer;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::solver::restricted_scf::{run_restricted_scf, RestrictedScfBuild};

use super::eval::GridAoCache;

use super::auxiliary_basis::MolecularAuxiliary;
use super::basis::NaoBasis;
use super::grid::molecular_grid::NaoGrid;
use super::one_electron::{one_electron_matrices_cached, one_electron_matrices_cached_parallel};
use super::ri_lvl::{build_local_tensor, build_two_center_metric, LocalRiOptions};
use super::ri_v::metric::CoulombMetric;
use super::ri_v::three_center::ThreeCenterTensor;
use super::scf::{
    initial_density_matrix, nuclear_repulsion_energy, symmetric_to_dense, NaoRhfOptions,
};
use super::two_center_one_electron::{build_two_center_one_electron, TwoCenterOneElectronTables};
use super::xc::NaoXcModel;

#[path = "rks_gradient_reference.rs"]
mod gradient_reference;

#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
#[path = "fft_memory.rs"]
mod fft_memory;

/// Converged restricted Kohn-Sham result.
#[derive(Clone, Debug)]
pub struct NaoRksResult {
    pub total_energy: f64,
    pub electronic_energy: f64,
    pub nuclear_repulsion: f64,
    pub exchange_correlation_energy: f64,
    /// `sum_g W_g rho_g` at convergence.
    ///
    /// Reported rather than merely checked, because a quadrature that loses
    /// electrons is the first thing to inspect when a DFT energy is off and
    /// the Hartree-Fock energy in the same basis was fine.
    pub integrated_electrons: f64,
    pub orbital_energies: Vec<f64>,
    pub molecular_orbitals: Array2<f64>,
    pub density: Array2<f64>,
    pub iterations: usize,
    pub auxiliary_rank: usize,
    pub(crate) experimental_energy_only: bool,
    /// Bind the independently supplied gradient inputs to this SCF solution.
    gradient_reference: Option<gradient_reference::GradientReference>,
    /// Geometry-dependent RI objects retained for analytic gradients.
    pub(crate) metric: Option<CoulombMetric>,
    pub(crate) tensor: Option<ThreeCenterTensor>,
    pub(crate) two_center_one_electron: Option<Arc<TwoCenterOneElectronTables>>,
    pub(crate) occupied_count: usize,
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    pub(crate) fft_gradient: Option<super::hartree::fft_gradient::FftGradientContext>,
    /// Keep the byte reservations if the force uses another Rayon pool.
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    fft_plan: Option<fft_memory::FftMemoryPlan>,
}

/// Explicit Coulomb backend; FFT nuclear-gradient data are opt-in.
#[derive(Clone, Copy, Debug)]
pub enum NaoCoulombMethod {
    GlobalRi,
    /// Global three-center fit with a molecular-grid-independent metric.
    GlobalRiSbtMetric,
    LocalRi,
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    Fft(super::hartree::fft_hartree::FftHartreeOptions),
    /// Opt-in hybrid energy: FFT J plus global RI-V K (not FFT pair exchange).
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    FftWithRiExchange(super::hartree::fft_hartree::FftHartreeOptions),
    /// Same energy/discretization as `Fft`; retain the final adjoint field for
    /// a piecewise analytic single-point nuclear gradient.
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    FftWithGradient(super::hartree::fft_hartree::FftHartreeOptions),
}

/// Runs restricted Kohn-Sham DFT in the NAO basis.
pub fn restricted_kohn_sham_nao(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    grid: &NaoGrid,
    nuclei: &[([f64; 3], f64)],
    electron_count: usize,
    model: &dyn NaoXcModel,
    options: &NaoRhfOptions,
) -> Result<NaoRksResult> {
    restricted_kohn_sham_nao_with_ri(
        basis,
        auxiliary,
        grid,
        nuclei,
        electron_count,
        model,
        options,
        std::env::var_os("BEHEMOTH_NAO_RI_LVL").is_some(),
    )
}

/// Explicit RI selection for callers that must not depend on process-global
/// environment settings. `false` is global RI-V; `true` is local RI-LVL.
#[allow(clippy::too_many_arguments)]
pub fn restricted_kohn_sham_nao_with_ri(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    grid: &NaoGrid,
    nuclei: &[([f64; 3], f64)],
    electron_count: usize,
    model: &dyn NaoXcModel,
    options: &NaoRhfOptions,
    use_local_ri: bool,
) -> Result<NaoRksResult> {
    restricted_kohn_sham_nao_with_coulomb(
        basis,
        auxiliary,
        grid,
        nuclei,
        electron_count,
        model,
        options,
        if use_local_ri {
            NaoCoulombMethod::LocalRi
        } else {
            NaoCoulombMethod::GlobalRi
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn restricted_kohn_sham_nao_with_coulomb(
    basis: &NaoBasis,
    auxiliary: &MolecularAuxiliary,
    grid: &NaoGrid,
    nuclei: &[([f64; 3], f64)],
    electron_count: usize,
    model: &dyn NaoXcModel,
    options: &NaoRhfOptions,
    method: NaoCoulombMethod,
) -> Result<NaoRksResult> {
    let use_local_ri = matches!(method, NaoCoulombMethod::LocalRi);
    let use_sbt_metric = use_local_ri || matches!(method, NaoCoulombMethod::GlobalRiSbtMetric);
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let fft_options = match method {
        NaoCoulombMethod::Fft(o) | NaoCoulombMethod::FftWithGradient(o)
            | NaoCoulombMethod::FftWithRiExchange(o) => Some(o),
        _ => None,
    };
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let retain_fft_gradient = matches!(method, NaoCoulombMethod::FftWithGradient(_));
    #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
    let retain_fft_gradient = false;
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let use_fft = fft_options.is_some();
    #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
    let use_fft = false;
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let use_fft_ri_exchange = matches!(method, NaoCoulombMethod::FftWithRiExchange(_));
    #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
    let use_fft_ri_exchange = false;
    if use_fft && model.exchange_fraction() != 0.0 && !use_fft_ri_exchange {
        bail!("FFT exact exchange requires opt-in FFT-J/RI-K; hybrid gradients are not implemented");
    }
    if use_fft_ri_exchange && !(model.exchange_fraction().is_finite() && model.exchange_fraction() > 0.0) {
        bail!("FFT-J/RI-K requires a nonzero finite exact-exchange fraction");
    }
    if electron_count % 2 != 0 {
        bail!("restricted Kohn-Sham needs an even electron count, got {electron_count}");
    }
    let occupied = electron_count / 2;
    let n = basis.orbital_count();
    if occupied > n {
        bail!("{electron_count} electrons do not fit in {n} orbitals");
    }

    let linalg = LinAlg::new(Backend::Auto)
        .context("initializing linear algebra for NAO restricted Kohn-Sham")?;
    let profile_enabled = std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some();
    let mut stage = std::time::Instant::now();
    let local_ri_options = LocalRiOptions::default();
    // A/B escape hatch: retain local RI while restoring the original grid
    // overlap/kinetic energy and gradient implementation.
    let use_two_center_st = use_local_ri && std::env::var_os("BEHEMOTH_NAO_GRID_ST").is_none();

    // A GGA needs AO values and gradients throughout the SCF. Plan their
    // full pre-packing capacity before evaluating a single orbital batch.
    let cache_order = model
        .required_order()
        .max(super::eval::DerivativeOrder::Gradient);
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let fft_plan = fft_options
        .map(|fft| {
            fft_memory::FftMemoryPlan::for_scf(
                basis,
                auxiliary,
                grid,
                nuclei,
                options,
                fft,
                use_fft_ri_exchange,
                cache_order,
            )
        })
        .transpose()?;
    let build_cache = if use_fft {
        GridAoCache::build_parallel
    } else {
        GridAoCache::build
    };
    let mut orbital_cache = build_cache(basis, grid, options.tolerances.orbital_value, cache_order);
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    if let Some(plan) = &fft_plan {
        plan.verify_cache(&orbital_cache)?;
    }
    if use_fft {
        let before = orbital_cache.stored_values();
        let removed = orbital_cache.remove_exact_zero_rows();
        if profile_enabled {
            eprintln!("NAO FFT cache exact-zero packing: {removed} orbital rows removed; stored doubles {before} -> {}", orbital_cache.stored_values());
        }
    }
    if profile_enabled {
        eprintln!(
            "NAO RKS profile: AO cache {:.3}s",
            stage.elapsed().as_secs_f64()
        );
    }
    if std::env::var_os("BEHEMOTH_NAO_AUDIT_GRID").is_some() {
        let mut empty_batches = 0usize;
        let mut zero_points = 0usize;
        let mut ao_work = 0usize;
        let mut pair_work = 0usize;
        for bi in 0..orbital_cache.batch_count() {
            let values = orbital_cache.batch(bi);
            let active = values.orbital_count();
            empty_batches += usize::from(active == 0);
            ao_work += active * values.point_count;
            pair_work += active * active * values.point_count;
            let mut present = vec![false; values.point_count];
            for a in 0..active {
                for (seen, &value) in present.iter_mut().zip(values.column(a)) {
                    *seen |= value != 0.0;
                }
            }
            zero_points += present.iter().filter(|&&seen| !seen).count();
        }
        eprintln!("NAO grid audit: {} batches, {empty_batches} empty; {zero_points}/{} points have identically zero cached AO values; mean active AOs {:.3}; AO point work {ao_work}; square pair point work {pair_work}; cache bytes {}",
            orbital_cache.batch_count(), grid.len(), ao_work as f64 / grid.len() as f64,
            8 * orbital_cache.stored_values());
    }
    stage = std::time::Instant::now();
    let (grid_overlap_packed, grid_kinetic_packed, nuclear_packed) = if use_fft {
        one_electron_matrices_cached_parallel(
            basis,
            grid,
            nuclei,
            &options.tolerances,
            &orbital_cache,
        )?
    } else {
        one_electron_matrices_cached(
            basis,
            grid,
            nuclei,
            &options.tolerances,
            Some(&orbital_cache),
        )?
    };
    if profile_enabled {
        eprintln!(
            "NAO RKS profile: one-electron accumulation {:.3}s",
            stage.elapsed().as_secs_f64()
        );
    }
    stage = std::time::Instant::now();
    let two_center_one_electron = if use_two_center_st {
        let mut built = build_two_center_one_electron(basis, &local_ri_options)?;
        built.replace_on_site_from_grid(basis, &grid_overlap_packed, &grid_kinetic_packed);
        let tables = Arc::new(built);
        if profile_enabled {
            eprintln!(
                "NAO two-centre/grid check: max |dS| {:.3e}, max |dT| {:.3e}",
                tables.overlap().max_abs_difference(&grid_overlap_packed),
                tables.kinetic().max_abs_difference(&grid_kinetic_packed),
            );
        }
        if profile_enabled {
            eprintln!(
                "NAO RKS profile: retained two-centre S/T {:.3}s",
                stage.elapsed().as_secs_f64()
            );
        }
        Some(tables)
    } else {
        None
    };
    let (overlap_packed, kinetic_packed) = match &two_center_one_electron {
        Some(tables) => (tables.overlap(), tables.kinetic()),
        None => (&grid_overlap_packed, &grid_kinetic_packed),
    };
    stage = std::time::Instant::now();
    let overlap = symmetric_to_dense(overlap_packed, n);
    let kinetic = symmetric_to_dense(kinetic_packed, n);
    let nuclear = symmetric_to_dense(&nuclear_packed, n);
    let core_hamiltonian = &kinetic + &nuclear;

    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.overlap_eigenvalue_floor)
        .context("constructing the NAO Löwdin orthogonalizer")?;
    if profile_enabled {
        eprintln!(
            "NAO RKS profile: orthogonalizer {:.3}s",
            stage.elapsed().as_secs_f64()
        );
    }
    stage = std::time::Instant::now();

    let metric = if use_fft {
        None
    } else if use_sbt_metric {
        Some(build_two_center_metric(
            auxiliary,
            &options.metric,
            &local_ri_options,
        )?)
    } else {
        Some(CoulombMetric::build(auxiliary, grid, &options.metric)?)
    };
    if profile_enabled {
        eprintln!(
            "NAO RKS profile: {} metric {:.3}s",
            if use_sbt_metric { "two-centre" } else { "grid" },
            stage.elapsed().as_secs_f64()
        );
        if let Some(metric) = &metric {
            let minimum = metric
                .eigenvalues()
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let maximum = metric.eigenvalues().iter().copied().fold(0.0_f64, f64::max);
            eprintln!("NAO metric diagnostics: eig min {minimum:.6e}, max {maximum:.6e}, negative norm {:.6e}",
                metric.negative_eigenvalue_norm());
        }
    }
    stage = std::time::Instant::now();
    let tensor = if use_fft {
        None
    } else if use_local_ri {
        Some(build_local_tensor(
            basis,
            auxiliary,
            metric.as_ref().unwrap(),
            &local_ri_options,
        )?)
    } else {
        Some(ThreeCenterTensor::build_cached(
            basis,
            auxiliary,
            grid,
            metric.as_ref().unwrap(),
            &options.tolerances,
            Some(&orbital_cache),
        )?)
    };
    if profile_enabled {
        eprintln!(
            "NAO RKS profile: {} three-centre {:.3}s",
            if use_local_ri { "RI-LVL" } else { "RI-V" },
            stage.elapsed().as_secs_f64()
        );
    }
    stage = std::time::Instant::now();

    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let ri_exchange = fft_plan
        .as_ref()
        .and_then(|plan| plan.exchange)
        .map(|budget| {
            super::hartree::ri_exchange::RiExchange::build(
                basis,
                auxiliary,
                grid,
                &orbital_cache,
                options,
                budget,
            )
        })
        .transpose()?;
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let mut fft = match fft_plan {
        Some(plan) => {
            stage = std::time::Instant::now();
            Some(super::hartree::fft_hartree::FftHartree::new(
                basis,
                grid,
                nuclei,
                options
                    .atomic_occupations
                    .as_ref()
                    .context("FFT Hartree needs native atomic occupations")?,
                plan.fft,
            )?)
        }
        None => None,
    };
    if use_fft && profile_enabled {
        eprintln!(
            "NAO RKS profile: FFT Hartree setup {:.6}s",
            stage.elapsed().as_secs_f64()
        );
    }
    stage = std::time::Instant::now();

    let nuclear_repulsion = nuclear_repulsion_energy(nuclei);
    let exchange_fraction = model.exchange_fraction();

    let initial_density = initial_density_matrix(
        &linalg,
        basis,
        &overlap,
        &core_hamiltonian,
        &orthogonalizer,
        nuclei,
        electron_count,
        options,
    )?;
    if profile_enabled {
        eprintln!(
            "NAO RKS profile: initial density {:.3}s",
            stage.elapsed().as_secs_f64()
        );
    }
    stage = std::time::Instant::now();
    let mut scf_stages = [0.0; 3];
    let mut fock_seconds = 0.0;
    let mut fock_builds = 0usize;
    let mut shared_local_builds = 0usize;

    let scf = run_restricted_scf(
        &linalg,
        &overlap,
        &orthogonalizer,
        occupied,
        initial_density,
        nuclear_repulsion,
        &options.scf,
        |input| {
            let fock_start = profile_enabled.then(std::time::Instant::now);
            let occupied_view = input
                .molecular_orbitals
                .map(|c| c.slice(ndarray::s![.., ..occupied]));
            #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
            let combined = if let Some(hartree) = fft.as_mut() {
                let start = profile_enabled.then(std::time::Instant::now);
                let mut potential_seconds = 0.0;
                let result = model.evaluate_with_local_potential_cached(
                    basis,
                    grid,
                    input.density.view(),
                    occupied_view,
                    &options.tolerances,
                    &orbital_cache,
                    &mut |rho| {
                        let start = profile_enabled.then(std::time::Instant::now);
                        let value = hartree.potential(grid, rho);
                        if let Some(start) = start {
                            potential_seconds += start.elapsed().as_secs_f64();
                        }
                        value
                    },
                )?;
                if result.is_some() {
                    shared_local_builds += 1;
                    if let Some(start) = start {
                        scf_stages[0] += potential_seconds;
                        scf_stages[1] += start.elapsed().as_secs_f64() - potential_seconds;
                    }
                }
                result
            } else {
                None
            };
            #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
            let combined: Option<super::xc::model::LocalPotentialXcContribution> = None;
            let (mut fock, coulomb_energy, xc_energy, integrated_electrons) =
                if let Some(combined) = combined {
                    (
                        &core_hamiltonian + &combined.matrix,
                        combined.local_energy,
                        combined.xc_energy,
                        combined.integrated_electrons,
                    )
                } else {
                    let substage = profile_enabled.then(std::time::Instant::now);
                    let (coulomb, fft_energy) = if let Some(tensor) = &tensor {
                        (tensor.coulomb_matrix(input.density)?, None)
                    } else {
                        #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
                        {
                            let (j, e) = fft.as_mut().expect("missing Coulomb provider").build(
                                basis,
                                grid,
                                &orbital_cache,
                                input.density.view(),
                                input
                                    .molecular_orbitals
                                    .map(|c| c.slice(ndarray::s![.., ..occupied])),
                            )?;
                            (j, Some(e))
                        }
                        #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
                        {
                            unreachable!("RI tensor must exist without the FFT feature")
                        }
                    };
                    if let Some(start) = substage {
                        scf_stages[0] += start.elapsed().as_secs_f64();
                    }
                    let substage = profile_enabled.then(std::time::Instant::now);
                    let contribution = model.evaluate_cached(
                        basis,
                        grid,
                        input.density.view(),
                        input
                            .molecular_orbitals
                            .map(|orbitals| orbitals.slice(ndarray::s![.., ..occupied])),
                        &options.tolerances,
                        Some(&orbital_cache),
                    )?;
                    if let Some(start) = substage {
                        scf_stages[1] += start.elapsed().as_secs_f64();
                    }
                    let coulomb_energy = fft_energy.unwrap_or_else(|| {
                        0.5 * input
                            .density
                            .iter()
                            .zip(coulomb.iter())
                            .map(|(d, j)| d * j)
                            .sum::<f64>()
                    });
                    (
                        &core_hamiltonian + &coulomb + &contribution.matrix,
                        coulomb_energy,
                        contribution.energy,
                        contribution.integrated_electrons,
                    )
                };
            let mut exchange_energy = 0.0;
            let exchange_start = profile_enabled.then(std::time::Instant::now);
            if exchange_fraction != 0.0 {
                #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
                let fft_exchange = ri_exchange.as_ref().map(|k| k.matrix(input.density, occupied_view)).transpose()?;
                #[cfg(not(all(feature = "nao-fftw", target_os = "linux")))]
                let fft_exchange: Option<Array2<f64>> = None;
                let exchange = if let Some(k) = fft_exchange { k } else {
                let tensor = tensor.as_ref().expect("exchange needs an RI tensor");
                match input.molecular_orbitals {
                    Some(orbitals) => {
                        let occupied_block = orbitals.slice(ndarray::s![.., ..occupied]).to_owned();
                        tensor.exchange_matrix(&occupied_block)? * 2.0
                    }
                    None => tensor.exchange_matrix_from_density(input.density)?,
                }
                };
                fock = fock - &(0.5 * exchange_fraction * &exchange);
                exchange_energy = -0.25
                    * exchange_fraction
                    * input
                        .density
                        .iter()
                        .zip(exchange.iter())
                        .map(|(d, k)| d * k)
                        .sum::<f64>();
            }
            if let Some(start) = exchange_start {
                scf_stages[2] += start.elapsed().as_secs_f64();
            }

            let core_energy: f64 = input
                .density
                .iter()
                .zip(core_hamiltonian.iter())
                .map(|(d, h)| d * h)
                .sum();
            let electronic_energy = core_energy + coulomb_energy + exchange_energy + xc_energy;

            if let Some(start) = fock_start {
                fock_seconds += start.elapsed().as_secs_f64();
                fock_builds += 1;
            }

            Ok(RestrictedScfBuild {
                effective_matrix: fock,
                electronic_energy,
                method_data: (xc_energy, integrated_electrons),
            })
        },
        |record, _| {
            if std::env::var_os("BEHEMOTH_SCF_DIIS_TRACE").is_some() {
                eprintln!("NAO SCF trace: iter {} energy {:.12} dE {:.6e} density_rms {:.6e} commutator_rms {:.6e}",
                    record.iteration, record.total_energy, record.energy_change,
                    record.density_rms, record.commutator_rms);
            }
        },
    )?;
    // A non-convergent SCF is now returned rather than raised, so that callers
    // with a fallback can use the orbitals it reached. This one has none.
    if let Some(message) = &scf.failure {
        anyhow::bail!("{message}");
    }
    if profile_enabled {
        let scf_elapsed = stage.elapsed().as_secs_f64();
        if shared_local_builds > 0 {
            eprintln!("NAO RKS profile: {shared_local_builds} shared FFT/GGA builds; J is potential-only, XC includes shared density and matrix");
        }
        eprintln!("NAO RKS profile: SCF loop {:.3}s", scf_elapsed);
        eprintln!("NAO RKS profile: all Fock builds {fock_seconds:.6}s ({fock_builds} builds)");
        eprintln!(
            "NAO RKS SCF stages: J {:.3}s XC {:.3}s K {:.3}s other {:.3}s",
            scf_stages[0],
            scf_stages[1],
            scf_stages[2],
            (scf_elapsed - scf_stages.iter().sum::<f64>()).max(0.0),
        );
    }

    let (exchange_correlation_energy, integrated_electrons) = scf.final_build.method_data;

    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let fft_gradient = if retain_fft_gradient {
        let start = std::time::Instant::now();
        // run_restricted_scf's final build uses exactly scf.density. Its last
        // Poisson solution is therefore already the required adjoint field.
        let mut context = fft
            .take()
            .expect("FFT gradient provider")
            .into_gradient_context(grid)?;
        // The energy AO cache is already paid for. If the force Hessian cache
        // will not fit, move (never clone) these values/gradients into the
        // context for the Hartree force. Otherwise leave the old lifetime,
        // avoiding simultaneous energy and full-Hessian molecular caches.
        if GridAoCache::hessian_cache_bound_bytes(basis.orbital_count(), grid)
            .map_or(true, |bound| bound > context.gradient_cache_budget_bytes)
        {
            context.energy_ao_cache =
                Some((options.tolerances.orbital_value, Arc::new(orbital_cache)));
        }
        if profile_enabled {
            eprintln!(
                "NAO FFT gradient field: {:.6}s",
                start.elapsed().as_secs_f64()
            );
        }
        Some(context)
    } else {
        None
    };

    let auxiliary_rank = metric.as_ref().map_or(0, |m| m.retained_rank());
    #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
    let auxiliary_rank = ri_exchange.as_ref().map_or(auxiliary_rank, |k| k.rank());
    let mut result = NaoRksResult {
        gradient_reference: None,
        experimental_energy_only: (use_fft && !retain_fft_gradient)
            || matches!(method, NaoCoulombMethod::GlobalRiSbtMetric),
        total_energy: scf.total_energy,
        electronic_energy: scf.electronic_energy,
        nuclear_repulsion,
        exchange_correlation_energy,
        integrated_electrons,
        orbital_energies: scf.orbital_energies,
        molecular_orbitals: scf.molecular_orbitals,
        density: scf.density,
        iterations: scf.iterations.len(),
        auxiliary_rank,
        metric,
        tensor,
        two_center_one_electron,
        occupied_count: occupied,
        #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
        fft_gradient,
        #[cfg(all(feature = "nao-fftw", target_os = "linux"))]
        fft_plan,
    };
    if !result.experimental_energy_only {
        result.gradient_reference = Some(gradient_reference::GradientReference::capture(
            basis, auxiliary, grid, nuclei, model, options, &result,
        ));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    #[cfg(feature = "libxc")]
    use crate::correlation::dft::functionals::LibxcMggaPair;
    use crate::correlation::dft::functionals::{Pbe, Svwn5};
    use crate::correlation::dft::{restricted_kohn_sham_gga, MolecularGridOptions, RksOptions};
    use crate::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use crate::integrals::nao_engine::numerical_gaussian::{
        auxiliary_generator_from_molecule, species_bases_from_molecule, AuxiliaryEnrichment,
        TabulationOptions,
    };
    use crate::integrals::nao_engine::xc::{GgaModel, LdaModel, MggaModel};
    use crate::molecule::Molecule;

    /// Builds the numerical-Gaussian mirror of a molecule and runs NAO-RKS.
    fn nao_run(geometry: &str, electrons: usize, model: &dyn NaoXcModel) -> NaoRksResult {
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis("sto-3g");
        let orbital_species =
            species_bases_from_molecule(&mut molecule, &TabulationOptions::default()).unwrap();
        let generators = auxiliary_generator_from_molecule(
            &mut molecule,
            &TabulationOptions::default(),
            &AuxiliaryEnrichment::default(),
        )
        .unwrap();
        let auxiliary_species: Vec<Arc<_>> = generators
            .iter()
            .map(|species| {
                Arc::new(generate_species_auxiliary(species, &AuxiliaryOptions::default()).unwrap())
            })
            .collect();

        let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
        let atomic_numbers: Vec<u32> = molecule
            .atom
            .iter()
            .map(|atom| u32::from(atom.nproton))
            .collect();
        let nuclei: Vec<([f64; 3], f64)> = molecule
            .atom
            .iter()
            .map(|atom| (atom.coord, f64::from(atom.nproton)))
            .collect();

        let basis = NaoBasis::new(&centers, &orbital_species).unwrap();
        let auxiliary = MolecularAuxiliary::new(&centers, &auxiliary_species).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &atomic_numbers,
            &super::super::grid::molecular_grid::NaoGridOptions {
                radial_shells: 110,
                angular_exactness: 35,
                ..Default::default()
            }
            .covering(cutoffs),
        )
        .unwrap();

        restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            electrons,
            model,
            &NaoRhfOptions::default(),
        )
        .unwrap()
    }

    fn gaussian_grid() -> MolecularGridOptions {
        MolecularGridOptions {
            radial_points: 99,
            angular_points: 590,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        }
    }

    #[test]
    fn lda_water_matches_the_gaussian_reference() {
        let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis("sto-3g");
        let gaussian = molecule
            .density_functional_closed_shell(&RksOptions {
                grid: gaussian_grid(),
                verbosity: 0,
                ..RksOptions::default()
            })
            .unwrap();

        let nao = nao_run(geometry, 10, &LdaModel { functional: Svwn5 });
        let difference = (nao.total_energy - gaussian.total_energy).abs();
        assert!(
            difference < 1.0e-4,
            "NAO {} vs Gaussian {} (difference {difference:.3e})",
            nao.total_energy,
            gaussian.total_energy
        );
    }

    #[test]
    fn gga_water_matches_the_gaussian_reference() {
        // A wrong sigma chain rule would not show up as a small quadrature
        // difference: it would misweight the entire gradient correction, which
        // is of order 0.1 Ha here. The tight tolerance is what makes this test
        // a real check of the convention rather than of the grid.
        let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis("sto-3g");
        let gaussian = restricted_kohn_sham_gga(
            &mut molecule,
            &RksOptions {
                grid: gaussian_grid(),
                verbosity: 0,
                ..RksOptions::default()
            },
            Pbe::default(),
            "PBE",
        )
        .unwrap();

        let nao = nao_run(geometry, 10, &GgaModel::pure(Pbe::default()));
        let difference = (nao.total_energy - gaussian.total_energy).abs();
        assert!(
            difference < 1.0e-4,
            "NAO {} vs Gaussian {} (difference {difference:.3e})",
            nao.total_energy,
            gaussian.total_energy
        );
    }

    #[test]
    #[cfg(feature = "libxc")]
    fn mgga_water_matches_the_gaussian_reference() {
        // TPSS: the tau channel is the new descriptor, and getting its factor
        // wrong shifts the energy by far more than a quadrature difference.
        use crate::correlation::dft::restricted_kohn_sham_mgga;
        let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
        let functional = LibxcMggaPair::new("mgga_x_tpss", "mgga_c_tpss").unwrap();
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis("sto-3g");
        let gaussian = restricted_kohn_sham_mgga(
            &mut molecule,
            &RksOptions {
                grid: gaussian_grid(),
                verbosity: 0,
                ..RksOptions::default()
            },
            functional.clone(),
            "TPSS",
        )
        .unwrap();

        let nao = nao_run(geometry, 10, &MggaModel::pure(functional));
        let difference = (nao.total_energy - gaussian.total_energy).abs();
        assert!(
            difference < 2.0e-4,
            "NAO {} vs Gaussian {} (difference {difference:.3e})",
            nao.total_energy,
            gaussian.total_energy
        );
    }

    #[test]
    fn the_quadrature_conserves_the_electron_count() {
        // Grid quality shows up here before it shows up in the energy.
        let geometry = "2
n2
N 0.0 0.0 0.0
N 0.0 0.0 1.0977
";
        let nao = nao_run(geometry, 14, &LdaModel { functional: Svwn5 });
        assert!(
            (nao.integrated_electrons - 14.0).abs() < 1.0e-6,
            "integrated {} electrons",
            nao.integrated_electrons
        );
    }

    #[test]
    fn a_homonuclear_diatomic_keeps_its_degeneracies() {
        // The same symmetry check that caught the core-Hamiltonian guess in
        // Hartree-Fock, applied to the Kohn-Sham path.
        let geometry = "2
n2
N 0.0 0.0 0.0
N 0.0 0.0 1.0977
";
        let nao = nao_run(geometry, 14, &LdaModel { functional: Svwn5 });
        let pi = &nao.orbital_energies[4..6];
        assert!(
            (pi[0] - pi[1]).abs() < 1.0e-6,
            "1 pi_u split: {} vs {}",
            pi[0],
            pi[1]
        );
    }

    #[test]
    fn rejects_an_odd_electron_count() {
        let geometry = "2
h2
H 0.0 0.0 0.0
H 0.0 0.0 0.7414
";
        let mut molecule = Molecule::new(geometry).charge(0).multi(1).basis("sto-3g");
        let orbital_species =
            species_bases_from_molecule(&mut molecule, &TabulationOptions::default()).unwrap();
        let generators = auxiliary_generator_from_molecule(
            &mut molecule,
            &TabulationOptions::default(),
            &AuxiliaryEnrichment::default(),
        )
        .unwrap();
        let auxiliary_species: Vec<Arc<_>> = generators
            .iter()
            .map(|species| {
                Arc::new(generate_species_auxiliary(species, &AuxiliaryOptions::default()).unwrap())
            })
            .collect();
        let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
        let atomic_numbers: Vec<u32> = molecule
            .atom
            .iter()
            .map(|atom| u32::from(atom.nproton))
            .collect();
        let nuclei: Vec<([f64; 3], f64)> = molecule
            .atom
            .iter()
            .map(|atom| (atom.coord, f64::from(atom.nproton)))
            .collect();
        let basis = NaoBasis::new(&centers, &orbital_species).unwrap();
        let auxiliary = MolecularAuxiliary::new(&centers, &auxiliary_species).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &atomic_numbers,
            &super::super::grid::molecular_grid::NaoGridOptions {
                radial_shells: 40,
                angular_exactness: 17,
                ..Default::default()
            }
            .covering(cutoffs),
        )
        .unwrap();

        let error = restricted_kohn_sham_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            3,
            &LdaModel { functional: Svwn5 },
            &NaoRhfOptions::default(),
        )
        .expect_err("an odd electron count must be refused");
        assert!(error.to_string().contains("even electron count"));
    }
}
