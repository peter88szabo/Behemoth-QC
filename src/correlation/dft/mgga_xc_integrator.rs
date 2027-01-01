//! Restricted kinetic-energy-density meta-GGA grid integration.
//!
//! This module intentionally leaves the established GGA integrator untouched.
//! It reuses the same AO-gradient evaluator, batch screening, deterministic
//! Rayon reduction, and memory-bounded cache policy while adding tau and its
//! separate symmetric derivative-AO potential matrix.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::{array_bytes, MemoryBudget};

use super::ao_grid::{AoValuesAndGradient, PreparedAoBasis};
use super::functionals::{MggaFunctional, MggaOutput};
use super::molecular_grid::MolecularGrid;
use super::xc_integrator::{SpinXcIntegrationResult, XcIntegrationResult, XcIntegrationTimings};

#[path = "mgga_xc_integrator/descriptor_factor.rs"]
mod descriptor_factor;
#[path = "mgga_xc_integrator/kernel.rs"]
mod kernel;
#[path = "mgga_xc_integrator/third_derivative.rs"]
mod third_derivative;

const AO_SCREENING_THRESHOLD: f64 = 1.0e-14;
// Small Cartesian-local leaves reduce the retained AO count in all four
// descriptor products and the three tau-potential products. Quadrature and
// the derivative-aware AO screening threshold are unchanged.
const PREFERRED_BATCH_POINTS: usize = 128;

#[derive(Clone, Debug)]
struct ScreenedAoBatch {
    active: Vec<u32>,
    values: Array2<f64>,
    gradient: [Array2<f64>; 3],
}

impl ScreenedAoBatch {
    fn from_complete(complete: &AoValuesAndGradient, threshold: f64) -> Self {
        let (number_of_aos, point_count) = complete.values.dim();
        let mut active = Vec::new();
        for ao_index in 0..number_of_aos {
            if (0..point_count).any(|point| {
                complete.values[(ao_index, point)].abs() > threshold
                    || complete.gradient[0][(ao_index, point)].abs() > threshold
                    || complete.gradient[1][(ao_index, point)].abs() > threshold
                    || complete.gradient[2][(ao_index, point)].abs() > threshold
            }) {
                active.push(ao_index as u32);
            }
        }
        let retained = active.len();
        let mut values = Array2::zeros((retained, point_count));
        let mut gradient = std::array::from_fn(|_| Array2::zeros((retained, point_count)));
        for (row, &global) in active.iter().enumerate() {
            let global = global as usize;
            for point in 0..point_count {
                values[(row, point)] = complete.values[(global, point)];
                for axis in 0..3 {
                    gradient[axis][(row, point)] = complete.gradient[axis][(global, point)];
                }
            }
        }
        Self {
            active,
            values,
            gradient,
        }
    }

    fn retained_ao_count(&self) -> usize {
        self.active.len()
    }

    fn point_count(&self) -> usize {
        self.values.ncols()
    }
}

struct DensityBatch {
    rho: Vec<f64>,
    gradient: [Vec<f64>; 3],
    sigma: Vec<f64>,
    tau: Vec<f64>,
    integrated_electron_count: f64,
}

struct FunctionalBatch {
    values: Vec<MggaOutput>,
    xc_energy: f64,
}

struct SpinDensityBatch {
    rho_alpha: Vec<f64>,
    rho_beta: Vec<f64>,
    gradient_alpha: [Vec<f64>; 3],
    gradient_beta: [Vec<f64>; 3],
    sigma_aa: Vec<f64>,
    sigma_ab: Vec<f64>,
    sigma_bb: Vec<f64>,
    tau_alpha: Vec<f64>,
    tau_beta: Vec<f64>,
    integrated_alpha_electrons: f64,
    integrated_beta_electrons: f64,
}

struct SpinMatrixPartial {
    alpha: Array2<f64>,
    beta: Array2<f64>,
}

#[derive(Clone, Debug)]
struct CachedAoGradientBatch {
    start: usize,
    end: usize,
    values: ScreenedAoBatch,
}

#[derive(Clone, Debug)]
enum AoStorage {
    Cached(Vec<CachedAoGradientBatch>),
    OnDemand,
}

/// Prepared RKS/UKS integrator for tau-dependent meta-GGA functionals.
#[derive(Clone, Debug)]
pub struct PreparedMggaXcIntegrator<F: MggaFunctional> {
    basis: PreparedAoBasis,
    grid: MolecularGrid,
    pub(super) functional: F,
    batch_size: usize,
    active_workers: usize,
    batches_per_wave: usize,
    ao_storage: AoStorage,
    ao_preparation_seconds: f64,
}

impl<F: MggaFunctional> PreparedMggaXcIntegrator<F> {
    pub fn new(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: MolecularGrid,
        functional: F,
        max_memory_mb: usize,
    ) -> Result<Self> {
        if grid.is_empty() {
            bail!("meta-GGA XC integration requires a nonempty molecular grid");
        }
        let basis = PreparedAoBasis::new(molecule, representation)?;
        let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
        let number_of_aos = basis.number_of_aos();

        let per_ao_terms = number_of_aos
            .checked_mul(8)
            .context("DFT meta-GGA grid-batch size overflow")?;
        let bytes_per_point = array_bytes::<f64>(
            per_ao_terms
                .checked_add(72)
                .context("DFT meta-GGA grid-batch size overflow")?,
        )
        .context("DFT meta-GGA grid-batch byte count overflow")?;
        let matrix_elements = number_of_aos
            .checked_mul(number_of_aos)
            .context("DFT meta-GGA XC matrix size overflow")?;
        let fixed_scratch = array_bytes::<f64>(
            matrix_elements
                .checked_mul(4)
                .context("DFT meta-GGA matrix scratch overflow")?,
        )
        .context("DFT meta-GGA matrix scratch byte count overflow")?;

        let complete_ao_bytes = array_bytes::<f64>(
            number_of_aos
                .checked_mul(4)
                .and_then(|value| value.checked_mul(grid.len()))
                .context("DFT meta-GGA AO cache size overflow")?,
        )
        .context("DFT meta-GGA AO cache byte count overflow")?;
        let cache_allowed = complete_ao_bytes <= budget.max_bytes() / 2;
        let shared_bytes = if cache_allowed { complete_ao_bytes } else { 0 };
        // Match the GGA benchmark override; this changes spatial batching,
        // never the quadrature or screening threshold.
        let preferred_batch_points = std::env::var("BEHEMOTH_EXPERIMENT_GGA_BATCH")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| matches!(value, 64 | 128 | 256))
            .unwrap_or(PREFERRED_BATCH_POINTS);
        let preferred_points = grid.len().min(preferred_batch_points);
        let preferred_worker_scratch = fixed_scratch
            .checked_add(
                bytes_per_point
                    .checked_mul(preferred_points)
                    .context("DFT meta-GGA worker scratch overflow")?,
            )
            .context("DFT meta-GGA worker scratch byte count overflow")?;
        let active_workers = budget.affordable_workers(
            rayon::current_num_threads(),
            shared_bytes,
            preferred_worker_scratch,
        );
        let batch_size = budget.tile_length(
            grid.len(),
            bytes_per_point,
            active_workers,
            shared_bytes,
            fixed_scratch,
            preferred_batch_points,
        );
        if batch_size == 0 {
            bail!("DFT memory budget cannot hold one meta-GGA grid point");
        }
        let batch_count = grid.len().div_ceil(batch_size);
        let scratch_per_batch = bytes_per_point
            .checked_mul(batch_size)
            .and_then(|value| value.checked_add(fixed_scratch))
            .context("DFT meta-GGA per-batch scratch size overflow")?;
        let batches_per_wave = (budget.remaining_after(shared_bytes) / scratch_per_batch.max(1))
            .max(active_workers.max(1))
            .min(batch_count.max(1));

        let ao_start = Instant::now();
        let grid = grid.spatially_ordered(batch_size);
        let ao_storage = if cache_allowed {
            let ranges = (0..grid.len())
                .step_by(batch_size)
                .map(|start| (start, (start + batch_size).min(grid.len())))
                .collect::<Vec<_>>();
            AoStorage::Cached(
                ranges
                    .par_iter()
                    .map(|&(start, end)| CachedAoGradientBatch {
                        start,
                        end,
                        values: ScreenedAoBatch::from_complete(
                            &basis.evaluate_batch_with_gradient(grid.batch(start..end)),
                            AO_SCREENING_THRESHOLD,
                        ),
                    })
                    .collect(),
            )
        } else {
            AoStorage::OnDemand
        };
        let ao_preparation_seconds = ao_start.elapsed().as_secs_f64();

        if std::env::var_os("BEHEMOTH_PROFILE_GGA_XC").is_some() {
            if let AoStorage::Cached(batches) = &ao_storage {
                let ao_points: usize = batches
                    .iter()
                    .map(|batch| batch.values.retained_ao_count() * (batch.end - batch.start))
                    .sum();
                let ao_pair_points: usize = batches
                    .iter()
                    .map(|batch| {
                        batch.values.retained_ao_count().pow(2) * (batch.end - batch.start)
                    })
                    .sum();
                eprintln!("GGA_XC_WORK ao_points {ao_points}");
                eprintln!("GGA_XC_WORK ao_pair_points {ao_pair_points}");
            }
        }

        Ok(Self {
            basis,
            grid,
            functional,
            batch_size,
            active_workers,
            batches_per_wave,
            ao_storage,
            ao_preparation_seconds,
        })
    }

    pub const fn number_of_aos(&self) -> usize {
        self.basis.number_of_aos()
    }

    pub fn grid_point_count(&self) -> usize {
        self.grid.len()
    }

    /// Transfer the energy quadrature to the analytical-gradient driver.
    pub(crate) fn into_grid(self) -> MolecularGrid {
        self.grid
    }

    /// Detach the one-use pilot capture in the fixed-geometry quadrature
    /// test while preserving the original integrator and its AO cache.
    #[cfg(all(test, feature = "libxc"))]
    pub(super) fn pilot_grid_mut(&mut self) -> &mut MolecularGrid {
        &mut self.grid
    }

    pub fn functional_name(&self) -> &'static str {
        self.functional.name()
    }

    pub const fn active_workers(&self) -> usize {
        self.active_workers
    }

    pub const fn ao_preparation_seconds(&self) -> f64 {
        self.ao_preparation_seconds
    }

    pub fn has_cached_ao_values(&self) -> bool {
        matches!(self.ao_storage, AoStorage::Cached(_))
    }

    pub fn integrate(&self, density: &Array2<f64>) -> Result<XcIntegrationResult> {
        self.integrate_internal(density, None)
    }

    pub(crate) fn integrate_with_orbitals(
        &self,
        density: &Array2<f64>,
        molecular_orbitals: &Array2<f64>,
        occupied_orbitals: usize,
    ) -> Result<XcIntegrationResult> {
        if molecular_orbitals.nrows() != self.number_of_aos()
            || occupied_orbitals > molecular_orbitals.ncols()
        {
            bail!("DFT meta-GGA molecular-orbital dimensions do not match the AO basis");
        }
        if molecular_orbitals.iter().any(|value| !value.is_finite()) {
            bail!("DFT meta-GGA molecular orbitals contain a non-finite value");
        }
        self.integrate_internal(density, Some((molecular_orbitals, occupied_orbitals)))
    }

    /// Integrates independent alpha and beta densities for a UKS meta-GGA.
    pub fn integrate_unrestricted(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> Result<SpinXcIntegrationResult> {
        self.integrate_unrestricted_internal(alpha_density, beta_density, None)
    }

    /// Uses occupied alpha and beta orbitals to evaluate tau without the
    /// three additional density-matrix products per spin and grid batch.
    pub(crate) fn integrate_unrestricted_with_orbitals(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_orbitals: &Array2<f64>,
        alpha_occupied: usize,
        beta_orbitals: &Array2<f64>,
        beta_occupied: usize,
    ) -> Result<SpinXcIntegrationResult> {
        for (label, orbitals, occupied) in [
            ("alpha", alpha_orbitals, alpha_occupied),
            ("beta", beta_orbitals, beta_occupied),
        ] {
            if orbitals.nrows() != self.number_of_aos() || occupied > orbitals.ncols() {
                bail!(
                    "DFT meta-GGA {label} molecular-orbital dimensions do not match the AO basis"
                );
            }
            if orbitals.iter().any(|value| !value.is_finite()) {
                bail!("DFT meta-GGA {label} molecular orbitals contain a non-finite value");
            }
        }
        self.integrate_unrestricted_internal(
            alpha_density,
            beta_density,
            Some((alpha_orbitals, alpha_occupied, beta_orbitals, beta_occupied)),
        )
    }

    fn integrate_unrestricted_internal(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize, &Array2<f64>, usize)>,
    ) -> Result<SpinXcIntegrationResult> {
        let total_start = Instant::now();
        let number_of_aos = self.number_of_aos();
        for (label, density) in [("alpha", alpha_density), ("beta", beta_density)] {
            if density.dim() != (number_of_aos, number_of_aos) {
                bail!(
                    "DFT meta-GGA {label} density dimension does not match the prepared AO basis"
                );
            }
            if density.iter().any(|value| !value.is_finite()) {
                bail!("DFT meta-GGA {label} density contains a non-finite value");
            }
        }

        let mut result = SpinXcIntegrationResult {
            xc_energy: 0.0,
            integrated_alpha_electrons: 0.0,
            integrated_beta_electrons: 0.0,
            alpha_xc_matrix: Array2::zeros((number_of_aos, number_of_aos)),
            beta_xc_matrix: Array2::zeros((number_of_aos, number_of_aos)),
            timings: XcIntegrationTimings::default(),
        };
        let _blas_guard = SingleThreadedBlas::acquire();

        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for wave in batches.chunks(self.batches_per_wave.max(1)) {
                    self.integrate_unrestricted_wave(
                        alpha_density,
                        beta_density,
                        orbital_factorization,
                        wave.iter()
                            .map(|batch| ((batch.start, batch.end), &batch.values)),
                        &mut result,
                    )?;
                }
            }
            AoStorage::OnDemand => {
                let ranges = (0..self.grid.len())
                    .step_by(self.batch_size)
                    .map(|start| (start, (start + self.batch_size).min(self.grid.len())))
                    .collect::<Vec<_>>();
                for wave in ranges.chunks(self.batches_per_wave.max(1)) {
                    let ao_start = Instant::now();
                    let ao_blocks = wave
                        .par_iter()
                        .map(|&(start, end)| {
                            ScreenedAoBatch::from_complete(
                                &self
                                    .basis
                                    .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                                AO_SCREENING_THRESHOLD,
                            )
                        })
                        .collect::<Vec<_>>();
                    result.timings.ao_evaluation_seconds += ao_start.elapsed().as_secs_f64();
                    self.integrate_unrestricted_wave(
                        alpha_density,
                        beta_density,
                        orbital_factorization,
                        wave.iter().copied().zip(ao_blocks.iter()),
                        &mut result,
                    )?;
                }
            }
        }

        mirror_lower_triangle(&mut result.alpha_xc_matrix);
        mirror_lower_triangle(&mut result.beta_xc_matrix);
        result.timings.total_seconds = total_start.elapsed().as_secs_f64();
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn integrate_unrestricted_wave<'a, I>(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize, &Array2<f64>, usize)>,
        ranges_and_ao: I,
        result: &mut SpinXcIntegrationResult,
    ) -> Result<()>
    where
        I: Iterator<Item = ((usize, usize), &'a ScreenedAoBatch)> + Clone,
    {
        let ranges = ranges_and_ao
            .clone()
            .map(|(range, _)| range)
            .collect::<Vec<_>>();
        let ao_blocks = ranges_and_ao.map(|(_, ao)| ao).collect::<Vec<_>>();

        let density_start = Instant::now();
        let density_batches = ranges
            .par_iter()
            .zip(ao_blocks.par_iter())
            .map(|(&(start, end), ao)| {
                self.evaluate_spin_density(
                    alpha_density,
                    beta_density,
                    orbital_factorization,
                    start,
                    end,
                    ao,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        for batch in &density_batches {
            result.integrated_alpha_electrons += batch.integrated_alpha_electrons;
            result.integrated_beta_electrons += batch.integrated_beta_electrons;
        }
        result.timings.density_seconds += density_start.elapsed().as_secs_f64();

        let functional_start = Instant::now();
        let functional_batches = ranges
            .par_iter()
            .zip(density_batches.par_iter())
            .map(|(&(start, _), descriptors)| self.evaluate_spin_functional(start, descriptors))
            .collect::<Result<Vec<_>>>()?;
        for batch in &functional_batches {
            result.xc_energy += batch.xc_energy;
        }
        result.timings.functional_seconds += functional_start.elapsed().as_secs_f64();

        let matrix_start = Instant::now();
        let matrix_partials = ranges
            .par_iter()
            .zip(ao_blocks.par_iter())
            .zip(
                density_batches
                    .par_iter()
                    .zip(functional_batches.par_iter()),
            )
            .map(|((&(start, _), ao), (descriptors, functional))| {
                self.evaluate_spin_factorized_matrix(start, ao, descriptors, functional)
            })
            .collect::<Result<Vec<_>>>()?;
        scatter_spin_partials(
            &matrix_partials,
            &ao_blocks,
            &mut result.alpha_xc_matrix,
            &mut result.beta_xc_matrix,
        );
        // The exact descriptor factorization includes both semilocal and tau
        // terms. Account the complete contraction and scatter as XC matrix
        // construction, matching the restricted meta-GGA path.
        result.timings.xc_matrix_seconds += matrix_start.elapsed().as_secs_f64();
        Ok(())
    }

    fn integrate_internal(
        &self,
        density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize)>,
    ) -> Result<XcIntegrationResult> {
        let total_start = Instant::now();
        let number_of_aos = self.number_of_aos();
        if density.dim() != (number_of_aos, number_of_aos) {
            bail!("DFT meta-GGA density dimension does not match the prepared AO basis");
        }
        if density.iter().any(|value| !value.is_finite()) {
            bail!("DFT meta-GGA density contains a non-finite value");
        }

        let mut result = XcIntegrationResult {
            xc_energy: 0.0,
            integrated_electron_count: 0.0,
            xc_matrix: Array2::zeros((number_of_aos, number_of_aos)),
            timings: XcIntegrationTimings::default(),
        };
        let _blas_guard = SingleThreadedBlas::acquire();

        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for wave in batches.chunks(self.batches_per_wave.max(1)) {
                    let ranges_and_ao = wave
                        .iter()
                        .map(|batch| ((batch.start, batch.end), &batch.values));
                    self.integrate_wave_phases(
                        density,
                        orbital_factorization,
                        ranges_and_ao,
                        &mut result,
                    )?;
                }
            }
            AoStorage::OnDemand => {
                let ranges = (0..self.grid.len())
                    .step_by(self.batch_size)
                    .map(|start| (start, (start + self.batch_size).min(self.grid.len())))
                    .collect::<Vec<_>>();
                for wave in ranges.chunks(self.batches_per_wave.max(1)) {
                    let ao_start = Instant::now();
                    let ao_blocks = wave
                        .par_iter()
                        .map(|&(start, end)| {
                            ScreenedAoBatch::from_complete(
                                &self
                                    .basis
                                    .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                                AO_SCREENING_THRESHOLD,
                            )
                        })
                        .collect::<Vec<_>>();
                    result.timings.ao_evaluation_seconds += ao_start.elapsed().as_secs_f64();
                    self.integrate_wave_phases(
                        density,
                        orbital_factorization,
                        wave.iter().copied().zip(ao_blocks.iter()),
                        &mut result,
                    )?;
                }
            }
        }

        mirror_lower_triangle(&mut result.xc_matrix);
        result.timings.total_seconds = total_start.elapsed().as_secs_f64();
        Ok(result)
    }

    fn integrate_wave_phases<'a, I>(
        &self,
        density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize)>,
        ranges_and_ao: I,
        result: &mut XcIntegrationResult,
    ) -> Result<()>
    where
        I: Iterator<Item = ((usize, usize), &'a ScreenedAoBatch)> + Clone,
    {
        let ranges = ranges_and_ao
            .clone()
            .map(|(range, _)| range)
            .collect::<Vec<_>>();
        let ao_blocks = ranges_and_ao.map(|(_, ao)| ao).collect::<Vec<_>>();

        let density_start = Instant::now();
        let density_batches = ranges
            .par_iter()
            .zip(ao_blocks.par_iter())
            .map(|(&(start, end), ao)| {
                self.evaluate_density(density, orbital_factorization, start, end, ao)
            })
            .collect::<Result<Vec<_>>>()?;
        for batch in &density_batches {
            result.integrated_electron_count += batch.integrated_electron_count;
        }
        result.timings.density_seconds += density_start.elapsed().as_secs_f64();

        let functional_start = Instant::now();
        let functional_batches = ranges
            .par_iter()
            .zip(density_batches.par_iter())
            .map(|(&(start, _), descriptors)| self.evaluate_functional(start, descriptors))
            .collect::<Result<Vec<_>>>()?;
        for batch in &functional_batches {
            result.xc_energy += batch.xc_energy;
        }
        result.timings.functional_seconds += functional_start.elapsed().as_secs_f64();

        let matrix_start = Instant::now();
        let semilocal_partials = ranges
            .par_iter()
            .zip(ao_blocks.par_iter())
            .zip(
                density_batches
                    .par_iter()
                    .zip(functional_batches.par_iter()),
            )
            .map(|((&(start, _), ao), (descriptors, functional))| {
                self.evaluate_factorized_matrix(start, ao, descriptors, functional)
            })
            .collect::<Result<Vec<_>>>()?;
        scatter_screened_lower_partials(&semilocal_partials, &ao_blocks, &mut result.xc_matrix);
        // This contraction includes both semilocal and tau terms. Its full
        // elapsed time, including scattering, belongs to XC construction.
        result.timings.xc_matrix_seconds += matrix_start.elapsed().as_secs_f64();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_density(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize, &Array2<f64>, usize)>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<SpinDensityBatch> {
        let (alpha, beta) =
            if let Some((alpha_orbitals, alpha_occupied, beta_orbitals, beta_occupied)) =
                orbital_factorization
            {
                (
                    self.evaluate_one_spin_density_from_orbitals(
                        alpha_orbitals,
                        alpha_occupied,
                        start,
                        end,
                        ao,
                    )?,
                    self.evaluate_one_spin_density_from_orbitals(
                        beta_orbitals,
                        beta_occupied,
                        start,
                        end,
                        ao,
                    )?,
                )
            } else {
                (
                    self.evaluate_density_from_matrix(alpha_density, start, end, ao)?,
                    self.evaluate_density_from_matrix(beta_density, start, end, ao)?,
                )
            };
        let point_count = end - start;
        let mut sigma_ab = vec![0.0; point_count];
        for point in 0..point_count {
            sigma_ab[point] = (0..3)
                .map(|axis| alpha.gradient[axis][point] * beta.gradient[axis][point])
                .sum();
            if !sigma_ab[point].is_finite() {
                bail!(
                    "DFT meta-GGA alpha/beta gradient invariant is non-finite at point {}",
                    start + point
                );
            }
        }
        Ok(SpinDensityBatch {
            rho_alpha: alpha.rho,
            rho_beta: beta.rho,
            gradient_alpha: alpha.gradient,
            gradient_beta: beta.gradient,
            sigma_aa: alpha.sigma,
            sigma_ab,
            sigma_bb: beta.sigma,
            tau_alpha: alpha.tau,
            tau_beta: beta.tau,
            integrated_alpha_electrons: alpha.integrated_electron_count,
            integrated_beta_electrons: beta.integrated_electron_count,
        })
    }

    fn evaluate_one_spin_density_from_orbitals(
        &self,
        coefficients: &Array2<f64>,
        occupied: usize,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<DensityBatch> {
        let point_count = end - start;
        let retained = ao.retained_ao_count();
        if retained == 0 || occupied == 0 {
            return Ok(Self::zero_density_batch(point_count));
        }
        let mut screened_coefficients = Array2::<f64>::zeros((retained, occupied));
        for (row, &global) in ao.active.iter().enumerate() {
            for orbital in 0..occupied {
                screened_coefficients[(row, orbital)] = coefficients[(global as usize, orbital)];
            }
        }
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize unrestricted meta-GGA orbital linear algebra")?;
        let orbital_values = linalg.matmul_views(screened_coefficients.t(), ao.values.view());
        let mut rho = vec![0.0; point_count];
        for orbital in 0..occupied {
            for point in 0..point_count {
                rho[point] += orbital_values[(orbital, point)].powi(2);
            }
        }
        let mut gradient = std::array::from_fn(|_| vec![0.0; point_count]);
        let mut tau = vec![0.0; point_count];
        for (axis, gradient_component) in gradient.iter_mut().enumerate() {
            let orbital_gradient =
                linalg.matmul_views(screened_coefficients.t(), ao.gradient[axis].view());
            for orbital in 0..occupied {
                for point in 0..point_count {
                    let derivative = orbital_gradient[(orbital, point)];
                    gradient_component[point] +=
                        2.0 * orbital_values[(orbital, point)] * derivative;
                    tau[point] += 0.5 * derivative * derivative;
                }
            }
        }
        self.finish_density_batch(start, rho, gradient, tau)
    }

    fn evaluate_spin_functional(
        &self,
        start: usize,
        batch: &SpinDensityBatch,
    ) -> Result<FunctionalBatch> {
        let mut values = vec![MggaOutput::default(); batch.rho_alpha.len()];
        self.functional.evaluate_batch(
            &batch.rho_alpha,
            &batch.rho_beta,
            &batch.sigma_aa,
            &batch.sigma_ab,
            &batch.sigma_bb,
            &batch.tau_alpha,
            &batch.tau_beta,
            &mut values,
        );
        let mut xc_energy = 0.0;
        for (point, value) in values.iter().copied().enumerate() {
            if !value.energy_density.is_finite()
                || !value.potential_alpha.is_finite()
                || !value.potential_beta.is_finite()
                || !value.potential_sigma_aa.is_finite()
                || !value.potential_sigma_ab.is_finite()
                || !value.potential_sigma_bb.is_finite()
                || !value.potential_tau_alpha.is_finite()
                || !value.potential_tau_beta.is_finite()
            {
                bail!(
                    "DFT meta-GGA functional returned a non-finite spin-resolved value at point {}",
                    start + point
                );
            }
            xc_energy += self.grid.weights()[start + point] * value.energy_density;
        }
        Ok(FunctionalBatch { values, xc_energy })
    }

    /// Returns the lower triangles of the complete alpha and beta meta-GGA
    /// potentials. Each spin has the same four-dimensional descriptor form
    /// as the restricted potential; the opposite-spin density gradient enters
    /// only through that spin's sigma-chain-rule vector.
    fn evaluate_spin_factorized_matrix(
        &self,
        start: usize,
        ao: &ScreenedAoBatch,
        density: &SpinDensityBatch,
        functional: &FunctionalBatch,
    ) -> Result<SpinMatrixPartial> {
        let points = ao.point_count();
        let mut alpha_coefficients = Vec::with_capacity(points);
        let mut beta_coefficients = Vec::with_capacity(points);
        for point in 0..points {
            let w = self.grid.weights()[start + point];
            let output = functional.values[point];
            let alpha_gradient: [f64; 3] = std::array::from_fn(|axis| {
                w * (2.0 * output.potential_sigma_aa * density.gradient_alpha[axis][point]
                    + output.potential_sigma_ab * density.gradient_beta[axis][point])
            });
            let beta_gradient: [f64; 3] = std::array::from_fn(|axis| {
                w * (2.0 * output.potential_sigma_bb * density.gradient_beta[axis][point]
                    + output.potential_sigma_ab * density.gradient_alpha[axis][point])
            });
            alpha_coefficients.push([
                w * output.potential_alpha,
                alpha_gradient[0],
                alpha_gradient[1],
                alpha_gradient[2],
                0.5 * w * output.potential_tau_alpha,
            ]);
            beta_coefficients.push([
                w * output.potential_beta,
                beta_gradient[0],
                beta_gradient[1],
                beta_gradient[2],
                0.5 * w * output.potential_tau_beta,
            ]);
        }
        Ok(SpinMatrixPartial {
            alpha: descriptor_factor::contract(&ao.values, &ao.gradient, &alpha_coefficients)?,
            beta: descriptor_factor::contract(&ao.values, &ao.gradient, &beta_coefficients)?,
        })
    }

    #[cfg(test)]
    fn evaluate_spin_semilocal_matrix(
        &self,
        start: usize,
        ao: &ScreenedAoBatch,
        density: &SpinDensityBatch,
        functional: &FunctionalBatch,
    ) -> Result<SpinMatrixPartial> {
        let retained = ao.retained_ao_count();
        let point_count = ao.point_count();
        if retained == 0 {
            return Ok(SpinMatrixPartial {
                alpha: Array2::zeros((0, 0)),
                beta: Array2::zeros((0, 0)),
            });
        }
        let mut alpha_value_weight = vec![0.0; point_count];
        let mut beta_value_weight = vec![0.0; point_count];
        let mut alpha_axis_weight: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        let mut beta_axis_weight: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        for point in 0..point_count {
            let weight = self.grid.weights()[start + point];
            let output = functional.values[point];
            alpha_value_weight[point] = 0.5 * weight * output.potential_alpha;
            beta_value_weight[point] = 0.5 * weight * output.potential_beta;
            for axis in 0..3 {
                alpha_axis_weight[axis][point] = weight
                    * (2.0 * output.potential_sigma_aa * density.gradient_alpha[axis][point]
                        + output.potential_sigma_ab * density.gradient_beta[axis][point]);
                beta_axis_weight[axis][point] = weight
                    * (2.0 * output.potential_sigma_bb * density.gradient_beta[axis][point]
                        + output.potential_sigma_ab * density.gradient_alpha[axis][point]);
            }
        }
        let mut weighted_alpha = Array2::<f64>::zeros((retained, point_count));
        let mut weighted_beta = Array2::<f64>::zeros((retained, point_count));
        for ao_index in 0..retained {
            for point in 0..point_count {
                weighted_alpha[(ao_index, point)] = alpha_value_weight[point]
                    * ao.values[(ao_index, point)]
                    + alpha_axis_weight[0][point] * ao.gradient[0][(ao_index, point)]
                    + alpha_axis_weight[1][point] * ao.gradient[1][(ao_index, point)]
                    + alpha_axis_weight[2][point] * ao.gradient[2][(ao_index, point)];
                weighted_beta[(ao_index, point)] = beta_value_weight[point]
                    * ao.values[(ao_index, point)]
                    + beta_axis_weight[0][point] * ao.gradient[0][(ao_index, point)]
                    + beta_axis_weight[1][point] * ao.gradient[1][(ao_index, point)]
                    + beta_axis_weight[2][point] * ao.gradient[2][(ao_index, point)];
            }
        }
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize unrestricted meta-GGA matrix linear algebra")?;
        Ok(SpinMatrixPartial {
            alpha: linalg.matmul_transpose_right_views(ao.values.view(), weighted_alpha.view()),
            beta: linalg.matmul_transpose_right_views(ao.values.view(), weighted_beta.view()),
        })
    }

    #[cfg(test)]
    fn evaluate_spin_tau_matrix(
        &self,
        start: usize,
        ao: &ScreenedAoBatch,
        functional: &FunctionalBatch,
    ) -> Result<SpinMatrixPartial> {
        let retained = ao.retained_ao_count();
        let point_count = ao.point_count();
        if retained == 0 {
            return Ok(SpinMatrixPartial {
                alpha: Array2::zeros((0, 0)),
                beta: Array2::zeros((0, 0)),
            });
        }
        let mut alpha_weight = vec![0.0; point_count];
        let mut beta_weight = vec![0.0; point_count];
        for point in 0..point_count {
            let weight = 0.5 * self.grid.weights()[start + point];
            alpha_weight[point] = weight * functional.values[point].potential_tau_alpha;
            beta_weight[point] = weight * functional.values[point].potential_tau_beta;
        }
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize unrestricted meta-GGA tau-matrix linear algebra")?;
        let mut alpha = Array2::<f64>::zeros((retained, retained));
        let mut beta = Array2::<f64>::zeros((retained, retained));
        let mut weighted_alpha = Array2::<f64>::zeros((retained, point_count));
        let mut weighted_beta = Array2::<f64>::zeros((retained, point_count));
        for axis in 0..3 {
            for ao_index in 0..retained {
                for point in 0..point_count {
                    let derivative = ao.gradient[axis][(ao_index, point)];
                    weighted_alpha[(ao_index, point)] = alpha_weight[point] * derivative;
                    weighted_beta[(ao_index, point)] = beta_weight[point] * derivative;
                }
            }
            alpha += &linalg
                .matmul_transpose_right_views(ao.gradient[axis].view(), weighted_alpha.view());
            beta += &linalg
                .matmul_transpose_right_views(ao.gradient[axis].view(), weighted_beta.view());
        }
        symmetrize_tau_matrix(&mut alpha);
        symmetrize_tau_matrix(&mut beta);
        Ok(SpinMatrixPartial { alpha, beta })
    }

    fn evaluate_density(
        &self,
        density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize)>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<DensityBatch> {
        if let Some((coefficients, occupied)) = orbital_factorization {
            self.evaluate_density_from_orbitals(coefficients, occupied, start, end, ao)
        } else {
            self.evaluate_density_from_matrix(density, start, end, ao)
        }
    }

    fn zero_density_batch(point_count: usize) -> DensityBatch {
        DensityBatch {
            rho: vec![0.0; point_count],
            gradient: std::array::from_fn(|_| vec![0.0; point_count]),
            sigma: vec![0.0; point_count],
            tau: vec![0.0; point_count],
            integrated_electron_count: 0.0,
        }
    }

    fn evaluate_density_from_matrix(
        &self,
        density: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<DensityBatch> {
        let point_count = end - start;
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(Self::zero_density_batch(point_count));
        }
        let mut screened_density = Array2::<f64>::zeros((retained, retained));
        for (row, &row_ao) in ao.active.iter().enumerate() {
            for (column, &column_ao) in ao.active.iter().enumerate() {
                screened_density[(row, column)] = density[(row_ao as usize, column_ao as usize)];
            }
        }
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize meta-GGA density linear algebra")?;
        let density_times_values = linalg.matmul(&screened_density, &ao.values);
        let mut rho = vec![0.0; point_count];
        let mut gradient = std::array::from_fn(|_| vec![0.0; point_count]);
        let mut tau = vec![0.0; point_count];

        for ao_index in 0..retained {
            for point in 0..point_count {
                let contracted = density_times_values[(ao_index, point)];
                rho[point] += ao.values[(ao_index, point)] * contracted;
                for axis in 0..3 {
                    gradient[axis][point] += ao.gradient[axis][(ao_index, point)] * contracted;
                }
            }
        }
        for axis in 0..3 {
            let density_times_gradient = linalg.matmul(&screened_density, &ao.gradient[axis]);
            for ao_index in 0..retained {
                for point in 0..point_count {
                    tau[point] += 0.5
                        * ao.gradient[axis][(ao_index, point)]
                        * density_times_gradient[(ao_index, point)];
                }
            }
        }
        for component in &mut gradient {
            for value in component {
                *value *= 2.0;
            }
        }
        self.finish_density_batch(start, rho, gradient, tau)
    }

    fn evaluate_density_from_orbitals(
        &self,
        coefficients: &Array2<f64>,
        occupied: usize,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<DensityBatch> {
        let point_count = end - start;
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(Self::zero_density_batch(point_count));
        }
        let mut screened_coefficients = Array2::<f64>::zeros((retained, occupied));
        for (row, &global) in ao.active.iter().enumerate() {
            for orbital in 0..occupied {
                screened_coefficients[(row, orbital)] = coefficients[(global as usize, orbital)];
            }
        }
        // Explicit row-major dispatch avoids ndarray 0.15's rectangular
        // transposed-operand fallback, as in the established GGA integrator.
        let project = |values: &Array2<f64>| {
            let mut output = Array2::zeros((occupied, point_count));
            crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed(
                retained,
                occupied,
                point_count,
                screened_coefficients
                    .as_slice()
                    .expect("screened coefficients are row-major"),
                values
                    .as_slice()
                    .expect("screened AO descriptors are row-major"),
                output
                    .as_slice_mut()
                    .expect("orbital descriptors are row-major"),
            );
            output
        };
        let orbital_values = project(&ao.values);
        let mut rho = vec![0.0; point_count];
        for values in orbital_values.as_slice().unwrap().chunks_exact(point_count) {
            for (rho, &value) in rho.iter_mut().zip(values) {
                *rho += 2.0 * value.powi(2);
            }
        }
        let mut gradient = std::array::from_fn(|_| vec![0.0; point_count]);
        let mut tau = vec![0.0; point_count];
        for (axis, gradient_component) in gradient.iter_mut().enumerate() {
            let orbital_gradient = project(&ao.gradient[axis]);
            for (values, derivatives) in orbital_values
                .as_slice()
                .unwrap()
                .chunks_exact(point_count)
                .zip(
                    orbital_gradient
                        .as_slice()
                        .unwrap()
                        .chunks_exact(point_count),
                )
            {
                for (((gradient, tau), &value), &derivative) in gradient_component
                    .iter_mut()
                    .zip(tau.iter_mut())
                    .zip(values)
                    .zip(derivatives)
                {
                    *gradient += 4.0 * value * derivative;
                    *tau += derivative * derivative;
                }
            }
        }
        self.finish_density_batch(start, rho, gradient, tau)
    }

    fn finish_density_batch(
        &self,
        start: usize,
        mut rho: Vec<f64>,
        gradient: [Vec<f64>; 3],
        mut tau: Vec<f64>,
    ) -> Result<DensityBatch> {
        let point_count = rho.len();
        let mut sigma = vec![0.0; point_count];
        let mut integrated_electron_count = 0.0;
        for point in 0..point_count {
            sigma[point] = gradient[0][point].powi(2)
                + gradient[1][point].powi(2)
                + gradient[2][point].powi(2);
            if rho[point] < -1.0e-10
                || tau[point] < -1.0e-10
                || !rho[point].is_finite()
                || !sigma[point].is_finite()
                || !tau[point].is_finite()
            {
                bail!(
                    "DFT meta-GGA descriptors are invalid at point {}: rho={:.8e}, sigma={:.8e}, tau={:.8e}",
                    start + point,
                    rho[point],
                    sigma[point],
                    tau[point]
                );
            }
            rho[point] = rho[point].max(0.0);
            sigma[point] = sigma[point].max(0.0);
            tau[point] = tau[point].max(0.0);
            integrated_electron_count += self.grid.weights()[start + point] * rho[point];
        }
        Ok(DensityBatch {
            rho,
            gradient,
            sigma,
            tau,
            integrated_electron_count,
        })
    }

    fn evaluate_functional(&self, start: usize, batch: &DensityBatch) -> Result<FunctionalBatch> {
        let mut values = vec![MggaOutput::default(); batch.rho.len()];
        self.functional.evaluate_restricted_batch(
            &batch.rho,
            &batch.sigma,
            &batch.tau,
            &mut values,
        );
        #[cfg(all(test, feature = "libxc"))]
        if let Some(data) = self.grid.pilot_data.as_ref() {
            // Fixed-geometry cubature test only. Capture rho and energy per
            // volume from this exact quadrature pass, with no second AO pass.
            let mut rows = data.lock().expect("XC pilot collection lock");
            for (p, value) in values.iter().enumerate() {
                rows[start + p] = [batch.rho[p], value.energy_density];
            }
        }
        let mut xc_energy = 0.0;
        for (point, value) in values.iter().copied().enumerate() {
            if !value.energy_density.is_finite()
                || !value.restricted_potential().is_finite()
                || !value.restricted_sigma_potential().is_finite()
                || !value.restricted_tau_potential().is_finite()
            {
                bail!(
                    "DFT meta-GGA functional returned a non-finite value at point {}",
                    start + point
                );
            }
            xc_energy += self.grid.weights()[start + point] * value.energy_density;
        }
        Ok(FunctionalBatch { values, xc_energy })
    }

    fn evaluate_factorized_matrix(
        &self,
        start: usize,
        ao: &ScreenedAoBatch,
        density: &DensityBatch,
        functional: &FunctionalBatch,
    ) -> Result<Array2<f64>> {
        let points = ao.point_count();
        let coefficients: Vec<_> = (0..points)
            .map(|point| {
                let w = self.grid.weights()[start + point];
                let output = functional.values[point];
                let b = 2.0 * w * output.restricted_sigma_potential();
                [
                    w * output.restricted_potential(),
                    b * density.gradient[0][point],
                    b * density.gradient[1][point],
                    b * density.gradient[2][point],
                    0.5 * w * output.restricted_tau_potential(),
                ]
            })
            .collect();
        descriptor_factor::contract(&ao.values, &ao.gradient, &coefficients)
    }

    #[cfg(test)]
    fn evaluate_semilocal_matrix(
        &self,
        start: usize,
        ao: &ScreenedAoBatch,
        density: &DensityBatch,
        functional: &FunctionalBatch,
    ) -> Result<Array2<f64>> {
        let retained = ao.retained_ao_count();
        let point_count = ao.point_count();
        if retained == 0 {
            return Ok(Array2::zeros((0, 0)));
        }
        let mut value_weight = vec![0.0; point_count];
        let mut axis_weight: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        for point in 0..point_count {
            let weight = self.grid.weights()[start + point];
            let output = functional.values[point];
            value_weight[point] = 0.5 * weight * output.restricted_potential();
            let gradient_weight = 2.0 * weight * output.restricted_sigma_potential();
            for axis in 0..3 {
                axis_weight[axis][point] = gradient_weight * density.gradient[axis][point];
            }
        }
        let mut weighted = Array2::<f64>::zeros((retained, point_count));
        let values = ao
            .values
            .as_slice()
            .expect("screened AO values are row-major");
        let gradients = ao
            .gradient
            .each_ref()
            .map(|g| g.as_slice().expect("screened AO gradients are row-major"));
        let output = weighted.as_slice_mut().unwrap();
        for ao_index in 0..retained {
            let row = ao_index * point_count..(ao_index + 1) * point_count;
            let values = &values[row.clone()];
            let [dx, dy, dz] = gradients.map(|g| &g[row.clone()]);
            let output = &mut output[row];
            for point in 0..point_count {
                output[point] = value_weight[point] * values[point]
                    + axis_weight[0][point] * dx[point]
                    + axis_weight[1][point] * dy[point]
                    + axis_weight[2][point] * dz[point];
            }
        }
        LinAlg::new(Backend::Auto)
            .context("failed to initialize meta-GGA matrix linear algebra")
            .map(|linalg| linalg.matmul_transpose_right_views(ao.values.view(), weighted.view()))
    }

    #[cfg(test)]
    fn accumulate_tau_matrix(
        &self,
        start: usize,
        ao: &ScreenedAoBatch,
        functional: &FunctionalBatch,
        matrix: &mut Array2<f64>,
    ) -> Result<()> {
        let retained = ao.retained_ao_count();
        let point_count = ao.point_count();
        if retained == 0 {
            return Ok(());
        }
        let mut tau_weight = vec![0.0; point_count];
        for point in 0..point_count {
            tau_weight[point] = 0.5
                * self.grid.weights()[start + point]
                * functional.values[point].restricted_tau_potential();
        }
        accumulate_tau_matrix_lower(&ao.gradient, &tau_weight, matrix)
    }
}

/// Sum_k grad_k(phi) diag(w_tau) grad_k(phi)^T is symmetric. Split weights
/// by sign and stack the three derivative axes to evaluate it as B+ B+^T
/// minus B- B-^T. This computes one triangle with at most two BLAS SYRKs,
/// instead of three full GEMMs and their temporary-matrix additions.
/// Negative weights are retained exactly; no positivity assumption or
/// numerical cutoff is introduced.
#[cfg(test)]
fn contract_tau_matrix(gradient: &[Array2<f64>; 3], weights: &[f64]) -> Result<Array2<f64>> {
    let rows = gradient[0].nrows();
    let mut matrix = Array2::zeros((rows, rows));
    accumulate_tau_matrix_lower(gradient, weights, &mut matrix)?;
    mirror_lower_triangle(&mut matrix);
    Ok(matrix)
}

fn accumulate_tau_matrix_lower(
    gradient: &[Array2<f64>; 3],
    weights: &[f64],
    matrix: &mut Array2<f64>,
) -> Result<()> {
    let (rows, points) = gradient[0].dim();
    if weights.len() != points
        || gradient.iter().any(|g| g.dim() != (rows, points))
        || matrix.dim() != (rows, rows)
    {
        bail!("meta-GGA tau contraction dimension mismatch");
    }
    if weights.iter().any(|w| !w.is_finite()) {
        bail!("meta-GGA tau contraction has a non-finite weight");
    }
    if rows == 0 {
        return Ok(());
    }
    for sign in [1.0, -1.0] {
        let selected: Vec<_> = weights
            .iter()
            .enumerate()
            .filter_map(|(point, &weight)| {
                (sign * weight > 0.0).then(|| (point, weight.abs().sqrt()))
            })
            .collect();
        if selected.is_empty() {
            continue;
        }
        let inner = 3 * selected.len();
        let mut weighted = Array2::<f64>::zeros((rows, inner));
        for (row, values) in weighted
            .as_slice_mut()
            .unwrap()
            .chunks_exact_mut(inner)
            .enumerate()
        {
            for (values, axis_gradient) in values.chunks_exact_mut(selected.len()).zip(gradient) {
                let source = axis_gradient.row(row);
                if let Some(source) = source.as_slice() {
                    for (value, &(point, factor)) in values.iter_mut().zip(&selected) {
                        *value = factor * source[point];
                    }
                } else {
                    for (value, &(point, factor)) in values.iter_mut().zip(&selected) {
                        *value = factor * source[point];
                    }
                }
            }
        }
        crate::numeric::tensor_contractions::symmetric_rank_k_update_lower(
            &weighted, sign, matrix,
        )?;
    }
    Ok(())
}

pub(super) fn mirror_lower_triangle(matrix: &mut Array2<f64>) {
    let n = matrix.nrows();
    let values = matrix
        .as_slice_mut()
        .expect("meta-GGA matrices are row-major");
    for row in 0..n {
        for column in 0..row {
            values[column * n + row] = values[row * n + column];
        }
    }
}

#[cfg(all(test, feature = "libxc"))]
mod locality_tests {
    use super::*;
    use crate::correlation::dft::{functionals::LibxcAssembledMgga, MolecularGridOptions};

    #[test]
    fn rijk_mgga_signed_tau_gram_matches_dense_contraction() {
        for rows in [0, 1, 7, 129] {
            let points = 31;
            let gradient = std::array::from_fn(|axis| {
                Array2::from_shape_fn((rows, points), |(r, p)| {
                    (0.17 * (3 * r + 7 * p + axis + 1) as f64).sin()
                })
            });
            for mode in 0..4 {
                let weights: Vec<_> = (0..points)
                    .map(|p| match mode {
                        0 => 0.03 * (p + 1) as f64,
                        1 => -0.03 * (p + 1) as f64,
                        2 => {
                            if p % 3 == 0 {
                                0.0
                            } else {
                                0.3 * (p as f64).cos()
                            }
                        }
                        _ => 0.0,
                    })
                    .collect();
                let actual = contract_tau_matrix(&gradient, &weights).unwrap();
                let mut accumulated =
                    Array2::from_shape_fn((rows, rows), |(r, c)| 0.1 * (r + 2 * c + 1) as f64);
                let initial = accumulated.clone();
                accumulate_tau_matrix_lower(&gradient, &weights, &mut accumulated).unwrap();
                for r in 0..rows {
                    for c in 0..rows {
                        let mut expected = 0.0;
                        for axis in 0..3 {
                            for p in 0..points {
                                expected +=
                                    gradient[axis][(r, p)] * weights[p] * gradient[axis][(c, p)];
                            }
                        }
                        assert!((actual[(r, c)] - expected).abs() < 2e-12);
                        assert_eq!(actual[(r, c)], actual[(c, r)]);
                        if r >= c {
                            assert!(
                                (accumulated[(r, c)] - initial[(r, c)] - expected).abs() < 2e-12
                            );
                        } else {
                            assert_eq!(accumulated[(r, c)], initial[(r, c)]);
                        }
                    }
                }
            }
        }
        let empty = std::array::from_fn(|_| Array2::zeros((3, 0)));
        assert_eq!(
            contract_tau_matrix(&empty, &[]).unwrap(),
            Array2::<f64>::zeros((3, 3))
        );
        assert!(contract_tau_matrix(&empty, &[1.0]).is_err());
        let gradient = std::array::from_fn(|_| Array2::zeros((3, 1)));
        assert!(contract_tau_matrix(&gradient, &[f64::NAN]).is_err());
    }

    #[test]
    fn rijk_mgga_local_batches_preserve_original_energy_and_potential() {
        let molecule = Molecule::new(
            "2
Separated Cl centers
Cl -2.1 .1 -.2
Cl 2.3 -.3 .4
",
        )
        .basis("def2-tzvp");
        let grid = MolecularGrid::build(
            &molecule,
            &MolecularGridOptions {
                radial_points: 30,
                angular_points: 110,
                weight_cutoff: 0.0,
                ..MolecularGridOptions::default()
            },
        )
        .unwrap();
        let make = |memory| {
            PreparedMggaXcIntegrator::new(
                &molecule,
                RhfBasisRepresentation::Spherical,
                grid.clone(),
                LibxcAssembledMgga::parse("mgga_x_r2scan+mgga_c_r2scan").unwrap(),
                memory,
            )
            .unwrap()
        };
        let cached = make(256);
        assert!(cached.has_cached_ao_values());
        // Recreate the original unsorted 512-point evaluation, independently
        // of the new cache order. No production switch is needed for the oracle.
        let mut oracle = cached.clone();
        oracle.grid = grid.clone();
        oracle.ao_storage = AoStorage::OnDemand;
        oracle.batch_size = 512;
        let n = cached.number_of_aos();
        let coefficients = Array2::from_shape_fn((n, 5), |(ao, orbital)| {
            0.07 * (0.23 * (ao * 3 + orbital + 1) as f64).sin()
        });
        let density = 2.0 * coefficients.dot(&coefficients.t());
        // Independent unrestricted oracle includes real signed r2SCAN weights,
        // unequal spin densities and an empty beta channel. Also exercise the
        // screened lower-triangle scatter against the old full-matrix formula.
        if let AoStorage::Cached(batches) = &cached.ao_storage {
            for beta_scale in [0.0, 0.37] {
                let beta = &density * beta_scale;
                for batch in batches.iter().step_by(7) {
                    let ao = &batch.values;
                    let descriptors = cached.evaluate_spin_density(
                        &density, &beta, None, batch.start, batch.end, ao,
                    ).unwrap();
                    let functional = cached.evaluate_spin_functional(batch.start, &descriptors).unwrap();
                    let mut expected = cached.evaluate_spin_semilocal_matrix(
                        batch.start, ao, &descriptors, &functional,
                    ).unwrap();
                    complete_semilocal_matrix(&mut expected.alpha);
                    complete_semilocal_matrix(&mut expected.beta);
                    let tau = cached.evaluate_spin_tau_matrix(batch.start, ao, &functional).unwrap();
                    expected.alpha += &tau.alpha;
                    expected.beta += &tau.beta;
                    let partial = cached.evaluate_spin_factorized_matrix(
                        batch.start, ao, &descriptors, &functional,
                    ).unwrap();
                    let mut alpha_matrix = Array2::zeros((n, n));
                    let mut beta_matrix = Array2::zeros((n, n));
                    scatter_spin_partials(&[partial], &[ao], &mut alpha_matrix, &mut beta_matrix);
                    mirror_lower_triangle(&mut alpha_matrix);
                    mirror_lower_triangle(&mut beta_matrix);
                    for (i, &mu) in ao.active.iter().enumerate() {
                        for (j, &nu) in ao.active.iter().enumerate() {
                            assert!((alpha_matrix[(mu as usize, nu as usize)] - expected.alpha[(i, j)]).abs() < 3e-12);
                            assert!((beta_matrix[(mu as usize, nu as usize)] - expected.beta[(i, j)]).abs() < 3e-12);
                        }
                    }
                }
            }
        }
        // Independent pre-factorization formula on real signed r2SCAN
        // coefficients, including low-density tails and screened batches.
        if let AoStorage::Cached(batches) = &cached.ao_storage {
            for batch in batches.iter().step_by(7) {
                let ao = &batch.values;
                let descriptors = cached
                    .evaluate_density(&density, None, batch.start, batch.end, ao)
                    .unwrap();
                let functional = cached
                    .evaluate_functional(batch.start, &descriptors)
                    .unwrap();
                let mut expected = cached
                    .evaluate_semilocal_matrix(batch.start, ao, &descriptors, &functional)
                    .unwrap();
                complete_semilocal_matrix(&mut expected);
                cached
                    .accumulate_tau_matrix(batch.start, ao, &functional, &mut expected)
                    .unwrap();
                let actual = cached
                    .evaluate_factorized_matrix(batch.start, ao, &descriptors, &functional)
                    .unwrap();
                for i in 0..actual.nrows() {
                    for j in 0..=i {
                        assert!(
                            (actual[(i, j)] - expected[(i, j)]).abs() < 3e-12,
                            "descriptor-factor r2SCAN matrix mismatch at ({i},{j})"
                        );
                    }
                }
            }
        }
        let expected = oracle.integrate(&density).unwrap();
        let streaming = make(1);
        assert!(!streaming.has_cached_ao_values());
        for integrator in [&cached, &streaming] {
            for factorized in [false, true] {
                let actual = if factorized {
                    integrator
                        .integrate_with_orbitals(&density, &coefficients, 5)
                        .unwrap()
                } else {
                    integrator.integrate(&density).unwrap()
                };
                assert!((actual.xc_energy - expected.xc_energy).abs() < 2e-10);
                assert!(
                    (actual.integrated_electron_count - expected.integrated_electron_count).abs()
                        < 2e-10
                );
                let error = actual
                    .xc_matrix
                    .iter()
                    .zip(&expected.xc_matrix)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                eprintln!("local meta batches cached={} factorized={factorized}: matrix difference={error:e}",
                    integrator.has_cached_ao_values());
                assert!(error < 2e-10, "local meta matrix error {error:e}");
            }
        }
    }
}

fn complete_semilocal_matrix(matrix: &mut Array2<f64>) {
    for row in 0..matrix.nrows() {
        matrix[(row, row)] *= 2.0;
        for column in 0..row {
            let value = matrix[(row, column)] + matrix[(column, row)];
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
}

fn symmetrize_tau_matrix(matrix: &mut Array2<f64>) {
    for row in 0..matrix.nrows() {
        for column in 0..row {
            let value = 0.5 * (matrix[(row, column)] + matrix[(column, row)]);
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
}

fn scatter_spin_partials(
    partials: &[SpinMatrixPartial],
    ao_blocks: &[&ScreenedAoBatch],
    alpha_matrix: &mut Array2<f64>,
    beta_matrix: &mut Array2<f64>,
) {
    let number_of_columns = alpha_matrix.ncols();
    let workers = rayon::current_num_threads().max(1);
    let rows_per_chunk = alpha_matrix.nrows().div_ceil(workers).max(1);
    let alpha = alpha_matrix
        .as_slice_mut()
        .expect("the alpha meta-GGA XC matrix is contiguous");
    let beta = beta_matrix
        .as_slice_mut()
        .expect("the beta meta-GGA XC matrix is contiguous");
    alpha
        .par_chunks_mut(rows_per_chunk * number_of_columns)
        .zip(beta.par_chunks_mut(rows_per_chunk * number_of_columns))
        .enumerate()
        .for_each(|(chunk_index, (alpha_block, beta_block))| {
            let first_row = chunk_index * rows_per_chunk;
            let past_last_row = first_row + alpha_block.len() / number_of_columns;
            for (partial, ao) in partials.iter().zip(ao_blocks.iter()) {
                for (row, &row_ao) in ao.active.iter().enumerate() {
                    let row_ao = row_ao as usize;
                    if row_ao < first_row {
                        continue;
                    }
                    if row_ao >= past_last_row {
                        break;
                    }
                    let base = (row_ao - first_row) * number_of_columns;
                    let alpha_row = partial.alpha.row(row);
                    let beta_row = partial.beta.row(row);
                    // Descriptor contraction produces only the lower triangle.
                    // Active AO indices are sorted, so local/global triangles agree.
                    for ((&a, &b), &column_ao) in alpha_row
                        .iter()
                        .zip(beta_row.iter())
                        .zip(&ao.active)
                        .take(row + 1)
                    {
                        let offset = base + column_ao as usize;
                        alpha_block[offset] += a;
                        beta_block[offset] += b;
                    }
                }
            }
        });
}

fn scatter_screened_lower_partials(
    partials: &[Array2<f64>],
    ao_blocks: &[&ScreenedAoBatch],
    matrix: &mut Array2<f64>,
) {
    let number_of_columns = matrix.ncols();
    let workers = rayon::current_num_threads().max(1);
    let rows_per_chunk = matrix.nrows().div_ceil(workers).max(1);
    matrix
        .as_slice_mut()
        .expect("the meta-GGA XC matrix is contiguous")
        .par_chunks_mut(rows_per_chunk * number_of_columns)
        .enumerate()
        .for_each(|(chunk_index, block)| {
            let first_row = chunk_index * rows_per_chunk;
            let past_last_row = first_row + block.len() / number_of_columns;
            for (partial, ao) in partials.iter().zip(ao_blocks.iter()) {
                for (row, &row_ao) in ao.active.iter().enumerate() {
                    let row_ao = row_ao as usize;
                    if row_ao < first_row {
                        continue;
                    }
                    if row_ao >= past_last_row {
                        break;
                    }
                    let base = (row_ao - first_row) * number_of_columns;
                    let partial_row = partial.row(row);
                    let target = &mut block[base..base + number_of_columns];
                    for (&value, &column_ao) in partial_row.iter().zip(&ao.active).take(row + 1) {
                        target[column_ao as usize] += value;
                    }
                }
            }
        });
}
