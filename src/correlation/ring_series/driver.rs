//! The ring-series analysis of one reference.

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::conformal::mapped_sums;
use super::exchange::{exchange_analysis, exchange_integrals};
use super::frequency_series::{coupling_integrand, energy_of_coupling, series, sweep};
use super::gap_kernel::cycle_sum;
use super::options::RingSeriesOptions;
use super::plasmon::plasmon_energy;
use super::ratio_tests::{moment_bounds, ratio_tests};
use super::result::{DenseChecks, GridCheck, RingSeriesAnalysis, RingSeriesTimings};
use super::ring_ccd::ring_ccd_series;
use super::soft_mode::soft_mode;
use super::static_diagnostic::static_diagnostic;
use crate::correlation::dft::RksResult;
use crate::correlation::gw::{
    kohn_sham_window_for, reference_from_restricted_hartree_fock, reference_from_restricted_kohn_sham,
    window_for, GwOptions, GwReference, ImaginaryAxisScreening, OrbitalWindow,
};
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::numeric::tensor_contractions::row_major_gemm;

/// The transition-space data of a direct-ring problem:
///
/// ```text
/// Q(i w) = s sum_p B_p B_p^T D_p / (D_p^2 + w^2),   V = (s/2) B B^T
/// ```
///
/// `s = 4` for a closed shell in spatial orbitals (two spins, two poles);
/// `s = 2` for explicit spin orbitals, the convention of the paper's model.
pub struct RingSystem {
    /// `B_p^P`, `(transitions, auxiliaries)`.
    pub factors: Array2<f64>,
    /// `D_p > 0`.
    pub gaps: Vec<f64>,
    pub spin_factor: f64,
}

impl RingSystem {
    /// The Coulomb matrix `V = (s/2) B B^T` over transitions.
    pub fn coulomb(&self) -> Array2<f64> {
        let (n, k) = self.factors.dim();
        let factors = self.factors.as_standard_layout();
        let mut v = Array2::<f64>::zeros((n, n));
        row_major_gemm(
            false,
            true,
            n,
            n,
            k,
            0.5 * self.spin_factor,
            factors.as_slice().expect("standard layout"),
            k,
            factors.as_slice().expect("standard layout"),
            k,
            0.0,
            v.as_slice_mut().expect("standard layout"),
            n,
        );
        v
    }
}

/// Every ring-series quantity for one system.
pub fn analyse_ring_series(system: &RingSystem, options: &RingSeriesOptions) -> Result<RingSeriesAnalysis> {
    options.validate()?;
    ensure!(system.gaps.iter().all(|d| *d > 0.0), "the ring series needs positive orbital gaps");
    ensure!(system.factors.nrows() == system.gaps.len(), "factor rows and gaps disagree");
    let total = Instant::now();
    let mut timings = RingSeriesTimings::default();

    let clock = Instant::now();
    let diagnostic = static_diagnostic(system, options.degeneracy_tolerance, options.modes)?;
    timings.static_diagnostic = clock.elapsed().as_secs_f64();
    let rho = diagnostic.rho;
    let radius = 1.0 / rho;

    let clock = Instant::now();
    let grid = sweep(system, options.frequency_points, options.frequency_scale)?;
    let sums = series(&grid, rho, options.max_order);
    timings.frequency_sweep = clock.elapsed().as_secs_f64();

    let clock = Instant::now();
    let (grid_check, changes) = if options.check_grid {
        let fine = sweep(system, 2 * options.frequency_points, options.frequency_scale)?;
        let fine_sums = series(&fine, rho, options.max_order);
        let changes: Vec<f64> = fine_sums.scaled.iter().zip(&sums.scaled).map(|(a, b)| a - b).collect();
        let top = options.max_order;
        (
            Some(GridCheck {
                points: 2 * options.frequency_points,
                change_e_drpa: fine_sums.e_drpa - sums.e_drpa,
                change_u_c: fine_sums.u_c - sums.u_c,
                relative_change_highest_order: fine_sums.scaled[top] / sums.scaled[top] - 1.0,
            }),
            Some(changes),
        )
    } else {
        (None, None)
    };
    timings.grid_check = clock.elapsed().as_secs_f64();

    // The coupling-strength integral of the same eigenvalues, and dE/dl.
    let nodes = crate::integrals::nao_engine::grid::radial_rules::gauss_legendre_unit_interval(24);
    let e_drpa_coupling: f64 = nodes.iter().map(|(t, w)| w * coupling_integrand(&grid, *t)).sum();
    let h = 1.0e-4;
    let u_c_check = sums.u_c - (energy_of_coupling(&grid, 1.0 + h) - energy_of_coupling(&grid, 1.0 - h)) / (2.0 * h);
    let energy_of_coupling_list = [-0.99 * radius, -0.9 * radius, -0.5 * radius, 0.5, 1.0, 1.5]
        .iter()
        .map(|&l| (l, energy_of_coupling(&grid, l)))
        .collect();

    let ratios = ratio_tests(&sums.scaled, &diagnostic);
    let e2 = sums.scaled[2] * rho * rho;
    let e3 = sums.scaled[3] * rho.powi(3);
    let bounds = moment_bounds(e2, e3, rho, sums.e_drpa);

    let clock = Instant::now();
    let conformal = mapped_sums(&sums.scaled, rho, options.map_order, changes.as_deref());
    timings.conformal = clock.elapsed().as_secs_f64();

    // Quadrature-free checks on the dense transition-space matrices.
    let transitions = system.gaps.len();
    let mut dense = DenseChecks::default();
    let mut soft = None;
    if transitions <= options.dense_max {
        let clock = Instant::now();
        let v = system.coulomb();
        dense.e_drpa_plasmon = plasmon_energy(&system.gaps, &v, &v, 0.5)?;
        let mut e2_dense = 0.0;
        for p in 0..transitions {
            for q in 0..transitions {
                e2_dense -= 0.5 * v[(p, q)] * v[(p, q)] / (system.gaps[p] + system.gaps[q]);
            }
        }
        dense.e2_dense = Some(e2_dense);
        timings.dense = clock.elapsed().as_secs_f64();

        let clock = Instant::now();
        soft = Some(soft_mode(&system.gaps, &v, rho)?);
        timings.soft_mode = clock.elapsed().as_secs_f64();

        if transitions <= options.recursion_max {
            let clock = Instant::now();
            dense.recursion = ring_ccd_series(&system.gaps, &v, &v, 0.5, options.recursion_order.min(options.max_order));
            timings.recursion = clock.elapsed().as_secs_f64();
        }

        if options.cycle_order >= 2 {
            let clock = Instant::now();
            dense.cycle_sums = vec![0.0; 2];
            for m in 2..=options.cycle_order.min(options.max_order) {
                dense.cycle_sums.push(cycle_sum(&v, &system.gaps, m));
            }
            timings.cycle_sums = clock.elapsed().as_secs_f64();
        }
    }

    timings.total = total.elapsed().as_secs_f64();
    Ok(RingSeriesAnalysis {
        transitions,
        auxiliaries: system.factors.ncols(),
        smallest_gap: system.gaps.iter().copied().fold(f64::INFINITY, f64::min),
        static_diagnostic: diagnostic,
        scaled: sums.scaled,
        e_drpa: sums.e_drpa,
        e_drpa_coupling,
        u_c: sums.u_c,
        u_c_check,
        energy_of_coupling: energy_of_coupling_list,
        grid_check,
        ratios,
        bounds,
        conformal,
        soft_mode: soft,
        dense,
        exchange: None,
        timings,
    })
}

/// The closed-shell analysis on fitted factors of a restricted reference,
/// with the exchange analysis for a Hartree-Fock one.
fn restricted(
    provider: &InCoreRiJk,
    reference: &GwReference,
    window: &OrbitalWindow,
    options: &RingSeriesOptions,
    with_exchange: bool,
) -> Result<RingSeriesAnalysis> {
    let clock = Instant::now();
    let screening = ImaginaryAxisScreening::new(provider, reference, &[window.clone(), window.clone()])?;
    let system = RingSystem {
        factors: screening.pair_factors(0).clone(),
        gaps: screening.pair_gaps(0).to_vec(),
        spin_factor: 4.0,
    };
    drop(screening);
    let factors = clock.elapsed().as_secs_f64();
    let mut analysis = analyse_ring_series(&system, options)?;
    analysis.timings.factors = factors;
    analysis.timings.total += factors;
    if with_exchange && system.gaps.len() <= options.dense_max {
        let clock = Instant::now();
        let occupied: Vec<usize> = window.active_occupied().collect();
        let virtuals: Vec<usize> = window.active_virtual().collect();
        let memory = crate::numeric::memory::default_max_memory_mb();
        let whitened = |left: &[usize], right: &[usize]| -> Result<Array2<f64>> {
            let raw = crate::correlation::ri_mp2::factors::transform_three_center_block(
                &provider.three_center,
                &reference.coefficients[0],
                left,
                right,
                memory,
            )?;
            provider.metric.whiten_rows(&raw)
        };
        let integrals = exchange_integrals(&system.factors, &whitened(&occupied, &occupied)?, &whitened(&virtuals, &virtuals)?, occupied.len(), virtuals.len());
        let order = (system.gaps.len() <= options.recursion_max).then(|| options.recursion_order.min(options.max_order));
        analysis.exchange = Some(exchange_analysis(&system.gaps, &integrals, analysis.static_diagnostic.rho, order)?);
        analysis.timings.exchange = clock.elapsed().as_secs_f64();
        analysis.timings.total += analysis.timings.exchange;
    }
    Ok(analysis)
}

/// Ring-series analysis of a restricted Hartree-Fock reference.
pub fn restricted_ring_series(
    result: &RhfResult,
    provider: &InCoreRiJk,
    frozen_core: usize,
    options: &RingSeriesOptions,
) -> Result<RingSeriesAnalysis> {
    let reference = reference_from_restricted_hartree_fock(result)?;
    let window = window_for(result, &GwOptions { frozen_core, ..GwOptions::default() })?;
    restricted(provider, &reference, &window, options, true)
}

/// Ring-series analysis of a restricted Kohn-Sham reference.
pub fn restricted_kohn_sham_ring_series(
    result: &RksResult,
    provider: &InCoreRiJk,
    frozen_core: usize,
    options: &RingSeriesOptions,
) -> Result<RingSeriesAnalysis> {
    let reference = reference_from_restricted_kohn_sham(result)?;
    let window = kohn_sham_window_for(result, &GwOptions { frozen_core, ..GwOptions::default() })?;
    restricted(provider, &reference, &window, options, false)
}
