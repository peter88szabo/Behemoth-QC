//! Density evaluation and local exchange-correlation matrix integration.
//!
//! Given a spin-summed restricted AO density, this module evaluates rho on a
//! fixed molecular grid, calls an LDA functional, integrates its energy, and
//! forms the symmetric AO exchange-correlation matrix. Grid construction,
//! functional mathematics, and the SCF loop remain independent layers.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use ndarray::{s, Array2};
use rayon::prelude::*;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::{array_bytes, MemoryBudget};
use crate::numeric::tensor_contractions::symmetric_rank_k_update;

use super::ao_grid::PreparedAoBasis;
use super::functionals::{
    LdaFunctional, LdaKernelChannel, LdaKernelFunctional, LdaKernelOutput, LdaOutput,
};
use super::molecular_grid::MolecularGrid;

/// Timing components for one complete XC integration from an AO density.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XcIntegrationTimings {
    /// AO evaluation performed during this integration when caching is disabled.
    pub ao_evaluation_seconds: f64,
    /// Matrix multiplication and pointwise contraction used to form rho.
    pub density_seconds: f64,
    /// Local functional value and first-derivative evaluation.
    pub functional_seconds: f64,
    /// Weighted AO contraction used to form V_xc.
    pub xc_matrix_seconds: f64,
    /// Combined density, functional and matrix wall time for a fused path.
    /// Its work is not also included in the three separate phase timers.
    pub fused_xc_seconds: f64,
    /// Additional derivative-AO contraction used by tau-meta-GGA functionals.
    /// This is zero for LDA and GGA integrations.
    pub tau_matrix_seconds: f64,
    /// Complete integration wall time.
    pub total_seconds: f64,
}

/// Integrated energy, electron diagnostic, and AO XC potential.
#[derive(Clone, Debug)]
pub struct XcIntegrationResult {
    /// Integral of the volumetric exchange-correlation energy density.
    pub xc_energy: f64,
    /// Numerical integral of rho, used to diagnose grid and AO accuracy.
    pub integrated_electron_count: f64,
    /// Symmetric AO matrix of the restricted local XC potential.
    pub xc_matrix: Array2<f64>,
    /// Detailed wall-clock time for this call.
    pub timings: XcIntegrationTimings,
}

/// Spin-resolved XC energy, electron counts, and local potential matrices.
#[derive(Clone, Debug)]
pub struct SpinXcIntegrationResult {
    pub xc_energy: f64,
    pub integrated_alpha_electrons: f64,
    pub integrated_beta_electrons: f64,
    pub alpha_xc_matrix: Array2<f64>,
    pub beta_xc_matrix: Array2<f64>,
    pub timings: XcIntegrationTimings,
}

struct SpinXcBatchPartial {
    xc_energy: f64,
    integrated_alpha_electrons: f64,
    integrated_beta_electrons: f64,
    alpha_xc_matrix: Array2<f64>,
    beta_xc_matrix: Array2<f64>,
}

/// One contiguous cached AO block corresponding to a molecular-grid range.
#[derive(Clone, Debug)]
struct CachedAoBatch {
    start: usize,
    end: usize,
    values: Array2<f64>,
}

/// Density values and electron-count partial for one fixed AO batch.
struct ParallelDensityBatch {
    rho: Vec<f64>,
    integrated_electron_count: f64,
}

/// Functional values and energy partial for one fixed AO batch.
struct ParallelFunctionalBatch {
    values: Vec<LdaOutput>,
    xc_energy: f64,
}

/// Determines whether fixed AO values are retained or recomputed by batch.
#[derive(Clone, Debug)]
enum AoStorage {
    Cached(Vec<CachedAoBatch>),
    OnDemand,
}

/// Reusable molecular-grid integrator for a single basis and LDA functional.
///
/// The object owns the grid because its points and AO cache remain fixed across
/// every SCF iteration. Density-dependent arrays are allocated per integration
/// batch and released before the next batch, keeping peak memory bounded by the
/// user-supplied max_memory_mb value.
#[derive(Clone, Debug)]
pub struct PreparedXcIntegrator<F: LdaFunctional> {
    pub(super) basis: PreparedAoBasis,
    pub(super) grid: MolecularGrid,
    pub(super) functional: F,
    pub(super) batch_size: usize,
    active_workers: usize,
    ao_storage: AoStorage,
    ao_preparation_seconds: f64,
}

impl<F: LdaFunctional> PreparedXcIntegrator<F> {
    /// The cached AO batches as `(start, values)`, or `None` when this
    /// integrator evaluates them on demand.
    ///
    /// Exposed so a sibling module can walk the same batches without being
    /// able to see or rebuild the cache itself.
    pub(super) fn ao_storage_batches(&self) -> Option<Vec<(usize, &Array2<f64>)>> {
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                Some(batches.iter().map(|b| (b.start, &b.values)).collect())
            }
            AoStorage::OnDemand => None,
        }
    }

    /// Prepares AO layout, memory-sized batches, and an optional fixed AO cache.
    ///
    /// Caching is selected only when all AO values fit within one half of the
    /// memory target. The remainder is reserved for density contraction,
    /// weighted AO blocks, XC matrices, and the SCF driver's other arrays.
    pub fn new(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: MolecularGrid,
        functional: F,
        max_memory_mb: usize,
    ) -> Result<Self> {
        if grid.is_empty() {
            bail!("XC integration requires a nonempty molecular grid");
        }
        let basis = PreparedAoBasis::new(molecule, representation)?;
        let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
        let number_of_aos = basis.number_of_aos();
        let fixed_scratch = array_bytes::<f64>(
            number_of_aos
                .checked_mul(number_of_aos)
                .context("DFT XC matrix size overflow")?,
        )
        .context("DFT XC matrix byte count overflow")?;
        let bytes_per_point = array_bytes::<f64>(
            number_of_aos
                .checked_mul(2)
                .and_then(|value| value.checked_add(6))
                .context("DFT grid-batch size overflow")?,
        )
        .context("DFT grid-batch byte count overflow")?;
        let complete_ao_bytes = array_bytes::<f64>(
            number_of_aos
                .checked_mul(grid.len())
                .context("DFT AO cache size overflow")?,
        )
        .context("DFT AO cache byte count overflow")?;
        let cache_allowed = complete_ao_bytes <= budget.max_bytes() / 2;
        let shared_bytes = if cache_allowed { complete_ao_bytes } else { 0 };
        let preferred_points = grid.len().min(4096);
        let preferred_variable_scratch = bytes_per_point
            .checked_mul(preferred_points)
            .context("DFT worker scratch size overflow")?;
        let preferred_worker_scratch = fixed_scratch
            .checked_add(preferred_variable_scratch)
            .context("DFT worker scratch byte count overflow")?;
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
            4096,
        );
        if batch_size == 0 {
            bail!("DFT memory budget cannot hold one XC integration point");
        }
        let ao_start = Instant::now();
        let ao_storage = if cache_allowed {
            let mut batches = Vec::with_capacity(grid.len().div_ceil(batch_size));
            for start in (0..grid.len()).step_by(batch_size) {
                let end = (start + batch_size).min(grid.len());
                batches.push(CachedAoBatch {
                    start,
                    end,
                    values: basis.evaluate_batch(grid.batch(start..end)),
                });
            }
            AoStorage::Cached(batches)
        } else {
            AoStorage::OnDemand
        };
        let ao_preparation_seconds = ao_start.elapsed().as_secs_f64();

        Ok(Self {
            basis,
            grid,
            functional,
            batch_size,
            active_workers,
            ao_storage,
            ao_preparation_seconds,
        })
    }

    /// Number of AOs expected in every input density and output XC matrix.
    pub const fn number_of_aos(&self) -> usize {
        self.basis.number_of_aos()
    }

    /// Number of molecular integration points retained after grid pruning.
    pub fn grid_point_count(&self) -> usize {
        self.grid.len()
    }

    pub(crate) fn into_grid(self) -> MolecularGrid {
        self.grid
    }

    /// Functional label used by this prepared integrator.
    pub fn functional_name(&self) -> &'static str {
        self.functional.name()
    }

    /// Time used once to prepare and optionally cache fixed AO values.
    pub const fn ao_preparation_seconds(&self) -> f64 {
        self.ao_preparation_seconds
    }

    /// True when AO values are retained across SCF iterations.
    pub fn has_cached_ao_values(&self) -> bool {
        matches!(self.ao_storage, AoStorage::Cached(_))
    }

    /// Integrates E_xc and V_xc for a spin-summed restricted AO density.
    pub fn integrate(&self, density: &Array2<f64>) -> Result<XcIntegrationResult> {
        self.integrate_internal(density, None)
    }

    /// Integrates an unrestricted LDA density into separate alpha and beta
    /// potential matrices while evaluating the functional only once per point.
    pub fn integrate_unrestricted(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> Result<SpinXcIntegrationResult> {
        let total_start = Instant::now();
        let number_of_aos = self.number_of_aos();
        for (label, density) in [("alpha", alpha_density), ("beta", beta_density)] {
            if density.dim() != (number_of_aos, number_of_aos) {
                bail!("DFT {label} density dimension does not match the prepared AO basis");
            }
            if density.iter().any(|value| !value.is_finite()) {
                bail!("DFT {label} density contains a non-finite value");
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
                for wave in batches.chunks(self.active_workers.max(1)) {
                    let partials = wave
                        .par_iter()
                        .map(|batch| {
                            self.evaluate_unrestricted_batch(
                                alpha_density,
                                beta_density,
                                batch.start,
                                batch.end,
                                &batch.values,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    merge_spin_xc_partials(&mut result, partials);
                }
            }
            AoStorage::OnDemand => {
                let ranges = (0..self.grid.len())
                    .step_by(self.batch_size)
                    .map(|start| (start, (start + self.batch_size).min(self.grid.len())))
                    .collect::<Vec<_>>();
                for wave in ranges.chunks(self.active_workers.max(1)) {
                    let ao_start = Instant::now();
                    let batches = wave
                        .par_iter()
                        .map(|&(start, end)| CachedAoBatch {
                            start,
                            end,
                            values: self.basis.evaluate_batch(self.grid.batch(start..end)),
                        })
                        .collect::<Vec<_>>();
                    result.timings.ao_evaluation_seconds += ao_start.elapsed().as_secs_f64();
                    let partials = batches
                        .par_iter()
                        .map(|batch| {
                            self.evaluate_unrestricted_batch(
                                alpha_density,
                                beta_density,
                                batch.start,
                                batch.end,
                                &batch.values,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    merge_spin_xc_partials(&mut result, partials);
                }
            }
        }

        symmetrize_xc_matrix(&mut result.alpha_xc_matrix);
        symmetrize_xc_matrix(&mut result.beta_xc_matrix);
        result.timings.total_seconds = total_start.elapsed().as_secs_f64();
        Ok(result)
    }

    fn evaluate_unrestricted_batch(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        start: usize,
        end: usize,
        ao_values: &Array2<f64>,
    ) -> Result<SpinXcBatchPartial> {
        let point_count = end - start;
        let number_of_aos = self.number_of_aos();
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize worker linear algebra for unrestricted XC")?;
        let alpha_contracted = linalg.matmul(alpha_density, ao_values);
        let beta_contracted = linalg.matmul(beta_density, ao_values);
        let mut rho_alpha = vec![0.0; point_count];
        let mut rho_beta = vec![0.0; point_count];
        let mut integrated_alpha_electrons = 0.0;
        let mut integrated_beta_electrons = 0.0;
        for point in 0..point_count {
            rho_alpha[point] = (0..number_of_aos)
                .map(|ao| ao_values[(ao, point)] * alpha_contracted[(ao, point)])
                .sum::<f64>();
            rho_beta[point] = (0..number_of_aos)
                .map(|ao| ao_values[(ao, point)] * beta_contracted[(ao, point)])
                .sum::<f64>();
            for (label, density) in [
                ("alpha", &mut rho_alpha[point]),
                ("beta", &mut rho_beta[point]),
            ] {
                if *density < -1.0e-10 || !density.is_finite() {
                    bail!(
                        "DFT {label} grid density is invalid at point {}: {:.8e}",
                        start + point,
                        *density
                    );
                }
                *density = density.max(0.0);
            }
            let weight = self.grid.weights()[start + point];
            integrated_alpha_electrons += weight * rho_alpha[point];
            integrated_beta_electrons += weight * rho_beta[point];
        }

        let mut values = vec![LdaOutput::default(); point_count];
        self.functional
            .evaluate_batch(&rho_alpha, &rho_beta, &mut values);
        let mut xc_energy = 0.0;
        let mut weighted_alpha = Array2::<f64>::zeros(ao_values.raw_dim());
        let mut weighted_beta = Array2::<f64>::zeros(ao_values.raw_dim());
        for point in 0..point_count {
            let value = values[point];
            if !value.energy_density.is_finite()
                || !value.potential_alpha.is_finite()
                || !value.potential_beta.is_finite()
            {
                bail!(
                    "DFT functional returned a non-finite spin-resolved value at point {}",
                    start + point
                );
            }
            let weight = self.grid.weights()[start + point];
            xc_energy += weight * value.energy_density;
            for ao in 0..number_of_aos {
                weighted_alpha[(ao, point)] =
                    ao_values[(ao, point)] * weight * value.potential_alpha;
                weighted_beta[(ao, point)] = ao_values[(ao, point)] * weight * value.potential_beta;
            }
        }

        Ok(SpinXcBatchPartial {
            xc_energy,
            integrated_alpha_electrons,
            integrated_beta_electrons,
            alpha_xc_matrix: linalg
                .matmul_transpose_right_views(weighted_alpha.view(), ao_values.view()),
            beta_xc_matrix: linalg
                .matmul_transpose_right_views(weighted_beta.view(), ao_values.view()),
        })
    }

    /// Integrates through occupied orbitals when they exactly factor density.
    ///
    /// This path evaluates rho as twice the sum of occupied MO squares. It is
    /// algebraically identical to contracting the full AO density matrix, but
    /// its inner dimension is the occupied count rather than the AO count.
    pub(crate) fn integrate_with_orbitals(
        &self,
        density: &Array2<f64>,
        molecular_orbitals: &Array2<f64>,
        occupied_orbitals: usize,
    ) -> Result<XcIntegrationResult> {
        let number_of_aos = self.number_of_aos();
        if molecular_orbitals.nrows() != number_of_aos
            || occupied_orbitals > molecular_orbitals.ncols()
        {
            bail!("DFT molecular-orbital dimensions do not match the prepared AO basis");
        }
        if molecular_orbitals.iter().any(|value| !value.is_finite()) {
            bail!("DFT molecular orbitals contain a non-finite value");
        }
        self.integrate_internal(density, Some((molecular_orbitals, occupied_orbitals)))
    }

    fn integrate_internal(
        &self,
        density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize)>,
    ) -> Result<XcIntegrationResult> {
        let total_start = Instant::now();
        let number_of_aos = self.number_of_aos();
        if density.dim() != (number_of_aos, number_of_aos) {
            bail!("DFT density dimension does not match the prepared AO basis");
        }
        if density.iter().any(|value| !value.is_finite()) {
            bail!("DFT density contains a non-finite value");
        }

        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for XC integration")?;
        let mut result = XcIntegrationResult {
            xc_energy: 0.0,
            integrated_electron_count: 0.0,
            xc_matrix: Array2::zeros((number_of_aos, number_of_aos)),
            timings: XcIntegrationTimings::default(),
        };

        let use_parallel_batches = self.active_workers > 1;
        match &self.ao_storage {
            AoStorage::Cached(batches) if use_parallel_batches && batches.len() > 1 => {
                self.integrate_parallel_batches(
                    density,
                    orbital_factorization,
                    batches,
                    &mut result,
                )?;
            }
            AoStorage::Cached(batches) => {
                for batch in batches {
                    self.integrate_batch(
                        density,
                        orbital_factorization,
                        batch.start,
                        batch.end,
                        &batch.values,
                        &linalg,
                        &mut result,
                    )?;
                }
            }
            AoStorage::OnDemand if use_parallel_batches => {
                self.integrate_on_demand_parallel(density, orbital_factorization, &mut result)?;
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao_start = Instant::now();
                    let values = self.basis.evaluate_batch(self.grid.batch(start..end));
                    result.timings.ao_evaluation_seconds += ao_start.elapsed().as_secs_f64();
                    self.integrate_batch(
                        density,
                        orbital_factorization,
                        start,
                        end,
                        &values,
                        &linalg,
                        &mut result,
                    )?;
                }
            }
        }

        // Independent batch products are symmetric analytically. Averaging the
        // two triangles removes their last-bit BLAS accumulation differences.
        for row in 0..number_of_aos {
            for column in 0..row {
                let value =
                    0.5 * (result.xc_matrix[(row, column)] + result.xc_matrix[(column, row)]);
                result.xc_matrix[(row, column)] = value;
                result.xc_matrix[(column, row)] = value;
            }
        }
        result.timings.total_seconds = total_start.elapsed().as_secs_f64();
        Ok(result)
    }

    /// Evaluates uncached AO batches in memory-bounded waves.
    ///
    /// Only active_workers AO blocks exist simultaneously. Each wave is then
    /// passed through the same phase-separated density, functional, and matrix
    /// kernels as a retained AO cache, so component timers remain wall times.
    fn integrate_on_demand_parallel(
        &self,
        density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize)>,
        result: &mut XcIntegrationResult,
    ) -> Result<()> {
        let ranges = (0..self.grid.len())
            .step_by(self.batch_size)
            .map(|start| (start, (start + self.batch_size).min(self.grid.len())))
            .collect::<Vec<_>>();
        for wave in ranges.chunks(self.active_workers) {
            let ao_start = Instant::now();
            let batches = wave
                .par_iter()
                .map(|&(start, end)| CachedAoBatch {
                    start,
                    end,
                    values: self.basis.evaluate_batch(self.grid.batch(start..end)),
                })
                .collect::<Vec<_>>();
            result.timings.ao_evaluation_seconds += ao_start.elapsed().as_secs_f64();
            self.integrate_parallel_batches(density, orbital_factorization, &batches, result)?;
        }
        Ok(())
    }

    /// Integrate the restricted LDA density, functional and potential on
    /// disjoint grid batches. Each batch builds its contribution to
    /// V_ij = sum_g w_g v_xc(rho_g) phi_i(g) phi_j(g) in hartree.
    /// Preserve the input grid order when summing density and energy
    /// integrals and the AO matrices, on both cached and on-demand paths.
    fn integrate_parallel_batches(
        &self,
        density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize)>,
        batches: &[CachedAoBatch],
        result: &mut XcIntegrationResult,
    ) -> Result<()> {
        let chunk_size = batches.len().div_ceil(self.active_workers).max(1);
        // The CLI sets the process BLAS team to nproc. The orbital products
        // and rank-k updates here run inside Rayon workers, so each worker
        // only needs one BLAS thread, as in unrestricted LDA and GGA. Leave
        // a single chunk free to use the whole team. Dropping the guard
        // restores the previous setting even on a functional error.
        let _blas_guard = (batches.len() > chunk_size).then(SingleThreadedBlas::acquire);

        let density_start = Instant::now();
        let density_nested = batches
            .par_chunks(chunk_size)
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|batch| {
                        self.evaluate_density_parallel(
                            density,
                            orbital_factorization,
                            batch.start,
                            batch.end,
                            &batch.values,
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let density_batches = density_nested.into_iter().flatten().collect::<Vec<_>>();
        for batch in &density_batches {
            result.integrated_electron_count += batch.integrated_electron_count;
        }
        result.timings.density_seconds += density_start.elapsed().as_secs_f64();

        let functional_start = Instant::now();
        let functional_nested = density_batches
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(chunk_index, chunk)| {
                let first_batch = chunk_index * chunk_size;
                chunk
                    .iter()
                    .enumerate()
                    .map(|(offset, density_batch)| {
                        let batch = &batches[first_batch + offset];
                        self.evaluate_functional_parallel(batch.start, &density_batch.rho)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let functional_batches = functional_nested.into_iter().flatten().collect::<Vec<_>>();
        for batch in &functional_batches {
            result.xc_energy += batch.xc_energy;
        }
        result.timings.functional_seconds += functional_start.elapsed().as_secs_f64();

        let matrix_start = Instant::now();
        let matrix_nested = batches
            .par_chunks(chunk_size)
            .zip(functional_batches.par_chunks(chunk_size))
            .map(|(ao_chunk, functional_chunk)| {
                ao_chunk
                    .iter()
                    .zip(functional_chunk)
                    .map(|(ao_batch, functional_batch)| {
                        self.evaluate_xc_matrix_parallel(
                            ao_batch.start,
                            ao_batch.end,
                            &ao_batch.values,
                            &functional_batch.values,
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        for partial in matrix_nested.into_iter().flatten() {
            result.xc_matrix += &partial;
        }
        result.timings.xc_matrix_seconds += matrix_start.elapsed().as_secs_f64();
        Ok(())
    }

    /// Computes rho and the electron-count partial for one worker-owned batch.
    fn evaluate_density_parallel(
        &self,
        density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize)>,
        start: usize,
        end: usize,
        ao_values: &Array2<f64>,
    ) -> Result<ParallelDensityBatch> {
        let point_count = end - start;
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize worker linear algebra for DFT density")?;
        let mut rho = if let Some((coefficients, occupied)) = orbital_factorization {
            let occupied_coefficients = coefficients.slice(s![.., 0..occupied]);
            let orbital_values = linalg.matmul_views(occupied_coefficients.t(), ao_values.view());
            let mut values = vec![0.0; point_count];
            for point in 0..point_count {
                values[point] = 2.0
                    * (0..occupied)
                        .map(|orbital| orbital_values[(orbital, point)].powi(2))
                        .sum::<f64>();
            }
            values
        } else {
            let density_times_ao = linalg.matmul(density, ao_values);
            let mut values = vec![0.0; point_count];
            for point in 0..point_count {
                values[point] = (0..self.number_of_aos())
                    .map(|ao| ao_values[(ao, point)] * density_times_ao[(ao, point)])
                    .sum::<f64>();
            }
            values
        };

        let mut integrated_electron_count = 0.0;
        for point in 0..point_count {
            let value = rho[point];
            if value < -1.0e-10 || !value.is_finite() {
                bail!(
                    "DFT grid density is invalid at point {}: {value:.8e}",
                    start + point
                );
            }
            rho[point] = value.max(0.0);
            integrated_electron_count += self.grid.weights()[start + point] * rho[point];
        }
        Ok(ParallelDensityBatch {
            rho,
            integrated_electron_count,
        })
    }

    /// Evaluates one worker-owned restricted functional batch.
    fn evaluate_functional_parallel(
        &self,
        start: usize,
        rho: &[f64],
    ) -> Result<ParallelFunctionalBatch> {
        let mut values = vec![LdaOutput::default(); rho.len()];
        self.functional.evaluate_restricted_batch(rho, &mut values);
        let mut xc_energy = 0.0;
        for point in 0..rho.len() {
            let value = values[point];
            if !value.energy_density.is_finite()
                || !value.potential_alpha.is_finite()
                || !value.potential_beta.is_finite()
            {
                bail!(
                    "DFT functional returned a non-finite value at point {}",
                    start + point
                );
            }
            xc_energy += self.grid.weights()[start + point] * value.energy_density;
        }
        Ok(ParallelFunctionalBatch { values, xc_energy })
    }

    /// Forms one worker-private symmetric XC matrix partial.
    fn evaluate_xc_matrix_parallel(
        &self,
        start: usize,
        end: usize,
        ao_values: &Array2<f64>,
        functional_values: &[LdaOutput],
    ) -> Result<Array2<f64>> {
        let point_count = end - start;
        let mut weighted_ao = Array2::zeros(ao_values.raw_dim());
        let mut scales = vec![0.0; point_count];
        let mut all_nonnegative = true;
        let mut all_nonpositive = true;
        for point in 0..point_count {
            let scale = self.grid.weights()[start + point]
                * functional_values[point].restricted_potential();
            scales[point] = scale;
            all_nonnegative &= scale >= 0.0;
            all_nonpositive &= scale <= 0.0;
        }
        let same_sign = all_nonnegative || all_nonpositive;
        if same_sign {
            for scale in &mut scales {
                *scale = scale.abs().sqrt();
            }
        }
        for ao in 0..self.number_of_aos() {
            for point in 0..point_count {
                weighted_ao[(ao, point)] = ao_values[(ao, point)] * scales[point];
            }
        }

        let mut matrix = Array2::zeros((self.number_of_aos(), self.number_of_aos()));
        if same_sign {
            let sign = if all_nonpositive { -1.0 } else { 1.0 };
            symmetric_rank_k_update(&weighted_ao, sign, &mut matrix)?;
        } else {
            let linalg = LinAlg::new(Backend::Auto)
                .context("failed to initialize worker linear algebra for XC matrix")?;
            matrix = linalg.matmul_transpose_right_views(weighted_ao.view(), ao_values.view());
        }
        Ok(matrix)
    }

    /// Integrates one contiguous AO block into caller-owned molecular totals.
    #[allow(clippy::too_many_arguments)]
    fn integrate_batch(
        &self,
        density: &Array2<f64>,
        orbital_factorization: Option<(&Array2<f64>, usize)>,
        start: usize,
        end: usize,
        ao_values: &Array2<f64>,
        linalg: &LinAlg,
        result: &mut XcIntegrationResult,
    ) -> Result<()> {
        let point_count = end - start;
        debug_assert_eq!(ao_values.dim(), (self.number_of_aos(), point_count));

        let density_start = Instant::now();
        let (mut rho, mut weighted_ao) = if let Some((coefficients, occupied)) =
            orbital_factorization
        {
            let occupied_coefficients = coefficients.slice(s![.., 0..occupied]);
            let orbital_values = linalg.matmul_views(occupied_coefficients.t(), ao_values.view());
            let mut rho = vec![0.0; point_count];
            for point in 0..point_count {
                rho[point] = 2.0
                    * (0..occupied)
                        .map(|orbital| orbital_values[(orbital, point)].powi(2))
                        .sum::<f64>();
            }
            (rho, Array2::zeros(ao_values.raw_dim()))
        } else {
            let density_times_ao = linalg.matmul(density, ao_values);
            let mut rho = vec![0.0; point_count];
            for point in 0..point_count {
                rho[point] = (0..self.number_of_aos())
                    .map(|ao| ao_values[(ao, point)] * density_times_ao[(ao, point)])
                    .sum::<f64>();
            }
            (rho, density_times_ao)
        };
        for point in 0..point_count {
            let value = rho[point];
            if value < -1.0e-10 || !value.is_finite() {
                bail!(
                    "DFT grid density is invalid at point {}: {value:.8e}",
                    start + point
                );
            }
            rho[point] = value.max(0.0);
            result.integrated_electron_count += self.grid.weights()[start + point] * rho[point];
        }
        result.timings.density_seconds += density_start.elapsed().as_secs_f64();

        let functional_start = Instant::now();
        let mut functional_values = vec![LdaOutput::default(); point_count];
        self.functional
            .evaluate_restricted_batch(&rho, &mut functional_values);
        for point in 0..point_count {
            let value = functional_values[point];
            if !value.energy_density.is_finite()
                || !value.potential_alpha.is_finite()
                || !value.potential_beta.is_finite()
            {
                bail!(
                    "DFT functional returned a non-finite value at point {}",
                    start + point
                );
            }
            result.xc_energy += self.grid.weights()[start + point] * value.energy_density;
        }
        result.timings.functional_seconds += functional_start.elapsed().as_secs_f64();

        let matrix_start = Instant::now();
        let mut all_nonnegative = true;
        let mut all_nonpositive = true;
        let mut scales = vec![0.0; point_count];
        for point in 0..point_count {
            let scale = self.grid.weights()[start + point]
                * functional_values[point].restricted_potential();
            scales[point] = scale;
            all_nonnegative &= scale >= 0.0;
            all_nonpositive &= scale <= 0.0;
        }

        // A same-sign local potential permits Vxc to be formed as one
        // symmetric rank-k update after absorbing sqrt(abs(weight*potential))
        // into the AO columns. Mixed-sign potentials retain the general GEMM.
        let same_sign = all_nonnegative || all_nonpositive;
        if same_sign {
            for scale in &mut scales {
                *scale = scale.abs().sqrt();
            }
            for ao in 0..self.number_of_aos() {
                for point in 0..point_count {
                    weighted_ao[(ao, point)] = ao_values[(ao, point)] * scales[point];
                }
            }
        } else {
            for ao in 0..self.number_of_aos() {
                for point in 0..point_count {
                    weighted_ao[(ao, point)] = ao_values[(ao, point)] * scales[point];
                }
            }
        }
        if same_sign {
            let sign = if all_nonpositive { -1.0 } else { 1.0 };
            symmetric_rank_k_update(&weighted_ao, sign, &mut result.xc_matrix)?;
        } else {
            let contribution =
                linalg.matmul_transpose_right_views(weighted_ao.view(), ao_values.view());
            result.xc_matrix += &contribution;
        }
        result.timings.xc_matrix_seconds += matrix_start.elapsed().as_secs_f64();
        Ok(())
    }
}

impl<F: LdaKernelFunctional> PreparedXcIntegrator<F> {
    /// Applies the restricted adiabatic LDA kernel to an AO-density direction.
    ///
    /// For ground-state density `P` and direction `delta_P`, this returns the
    /// analytical directional derivative `delta Vxc / delta P`:
    ///
    /// `delta V_mn = integral phi_m phi_n fxc[rho] delta_rho dr`,
    /// `delta_rho = sum_kl delta_P_kl phi_k phi_l`.
    ///
    /// The restricted kernel uses Behemoth's spin-summed density convention,
    /// so `fxc=(f_aa+2 f_ab+f_bb)/4` along `rho_a=rho_b=rho/2`.
    pub fn apply_restricted_kernel(
        &self,
        density: &Array2<f64>,
        density_perturbation: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        let number_of_aos = self.number_of_aos();
        for (label, matrix) in [
            ("ground-state density", density),
            ("density perturbation", density_perturbation),
        ] {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!("DFT {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT {label} contains a non-finite value");
            }
        }

        let _blas_guard = SingleThreadedBlas::acquire();
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for the LDA XC kernel")?;
        let mut response = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    response += &self.apply_restricted_kernel_batch(
                        density,
                        density_perturbation,
                        batch.start,
                        &batch.values,
                        &linalg,
                    )?;
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao_values = self.basis.evaluate_batch(self.grid.batch(start..end));
                    response += &self.apply_restricted_kernel_batch(
                        density,
                        density_perturbation,
                        start,
                        &ao_values,
                        &linalg,
                    )?;
                }
            }
        }
        symmetrize_xc_matrix(&mut response);
        Ok(response)
    }

    /// Applies the polarized adiabatic LDA kernel to independent alpha and
    /// beta AO-density directions.
    ///
    /// This is the matrix-free counterpart of
    /// [`Self::build_unrestricted_ov_kernel_matrix`]. A one-spin TDA trial
    /// uses `0.5*(C_occ X C_vir^T + h.c.)`; this normalization makes the AO
    /// action reproduce one column of the explicit spin-orbital kernel.
    pub fn apply_unrestricted_kernel(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let nao = self.number_of_aos();
        for (label, matrix) in [
            ("alpha ground-state density", alpha_density),
            ("beta ground-state density", beta_density),
            ("alpha density direction", alpha_direction),
            ("beta density direction", beta_direction),
        ] {
            if matrix.dim() != (nao, nao) {
                bail!("DFT LDA {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT LDA {label} contains a non-finite value");
            }
        }
        let _blas_guard = SingleThreadedBlas::acquire();
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for polarized LDA kernel")?;
        let mut alpha_response = Array2::<f64>::zeros((nao, nao));
        let mut beta_response = Array2::<f64>::zeros((nao, nao));
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    let (alpha, beta) = self.apply_unrestricted_kernel_batch_direction(
                        alpha_density,
                        beta_density,
                        alpha_direction,
                        beta_direction,
                        batch.start,
                        &batch.values,
                        &linalg,
                    )?;
                    alpha_response += &alpha;
                    beta_response += &beta;
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao_values = self.basis.evaluate_batch(self.grid.batch(start..end));
                    let (alpha, beta) = self.apply_unrestricted_kernel_batch_direction(
                        alpha_density,
                        beta_density,
                        alpha_direction,
                        beta_direction,
                        start,
                        &ao_values,
                        &linalg,
                    )?;
                    alpha_response += &alpha;
                    beta_response += &beta;
                }
            }
        }
        symmetrize_xc_matrix(&mut alpha_response);
        symmetrize_xc_matrix(&mut beta_response);
        Ok((alpha_response, beta_response))
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_unrestricted_kernel_batch_direction(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
        start: usize,
        ao_values: &Array2<f64>,
        linalg: &LinAlg,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let point_count = ao_values.ncols();
        let alpha_density_ao = linalg.matmul(alpha_density, ao_values);
        let beta_density_ao = linalg.matmul(beta_density, ao_values);
        let alpha_direction_ao = linalg.matmul(alpha_direction, ao_values);
        let beta_direction_ao = linalg.matmul(beta_direction, ao_values);
        let mut rho_alpha = vec![0.0; point_count];
        let mut rho_beta = vec![0.0; point_count];
        let mut delta_alpha = vec![0.0; point_count];
        let mut delta_beta = vec![0.0; point_count];
        for point in 0..point_count {
            for ao in 0..self.number_of_aos() {
                let value = ao_values[(ao, point)];
                rho_alpha[point] += value * alpha_density_ao[(ao, point)];
                rho_beta[point] += value * beta_density_ao[(ao, point)];
                delta_alpha[point] += value * alpha_direction_ao[(ao, point)];
                delta_beta[point] += value * beta_direction_ao[(ao, point)];
            }
            rho_alpha[point] = rho_alpha[point].max(0.0);
            rho_beta[point] = rho_beta[point].max(0.0);
        }
        let mut kernels = vec![LdaKernelOutput::default(); point_count];
        self.functional
            .evaluate_kernel_batch(&rho_alpha, &rho_beta, &mut kernels)?;
        let mut alpha_weighted = ao_values.clone();
        let mut beta_weighted = ao_values.clone();
        for point in 0..point_count {
            let kernel = kernels[point];
            let weight = self.grid.weights()[start + point];
            let alpha_scale = weight
                * (kernel.alpha_alpha * delta_alpha[point] + kernel.alpha_beta * delta_beta[point]);
            let beta_scale = weight
                * (kernel.alpha_beta * delta_alpha[point] + kernel.beta_beta * delta_beta[point]);
            for ao in 0..self.number_of_aos() {
                alpha_weighted[(ao, point)] *= alpha_scale;
                beta_weighted[(ao, point)] *= beta_scale;
            }
        }
        Ok((
            linalg.matmul_transpose_right_views(alpha_weighted.view(), ao_values.view()),
            linalg.matmul_transpose_right_views(beta_weighted.view(), ao_values.view()),
        ))
    }

    /// Builds all four spin blocks of an unrestricted occupied-virtual LDA
    /// kernel in one molecular-grid pass.
    ///
    /// Rows and columns are ordered as every alpha `(i,a)` configuration
    /// followed by every beta `(i,a)` configuration. Unlike the restricted
    /// builder, no spin-adaptation factor is present:
    ///
    /// ```text
    /// K_st(ia,jb) = integral phi_i^s phi_a^s f_st
    ///                        phi_j^t phi_b^t dr.
    /// ```
    ///
    /// Consequently a closed-shell singlet recovers `K_aa + K_ab` only when
    /// the alpha and beta response blocks are combined by the matrix solver.
    #[allow(clippy::too_many_arguments)]
    pub fn build_unrestricted_ov_kernel_matrix(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        alpha_virtual_coefficients: ndarray::ArrayView2<'_, f64>,
        beta_occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        beta_virtual_coefficients: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>> {
        let number_of_aos = self.number_of_aos();
        for (label, matrix) in [
            ("alpha density", alpha_density),
            ("beta density", beta_density),
        ] {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!("DFT {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT {label} contains a non-finite value");
            }
        }
        validate_lda_response_coefficients(
            "alpha occupied",
            alpha_occupied_coefficients,
            number_of_aos,
        )?;
        validate_lda_response_coefficients(
            "alpha virtual",
            alpha_virtual_coefficients,
            number_of_aos,
        )?;
        validate_lda_response_coefficients(
            "beta occupied",
            beta_occupied_coefficients,
            number_of_aos,
        )?;
        validate_lda_response_coefficients(
            "beta virtual",
            beta_virtual_coefficients,
            number_of_aos,
        )?;
        let alpha_dimension = alpha_occupied_coefficients
            .ncols()
            .checked_mul(alpha_virtual_coefficients.ncols())
            .context("alpha LDA occupied-virtual response dimension overflow")?;
        let beta_dimension = beta_occupied_coefficients
            .ncols()
            .checked_mul(beta_virtual_coefficients.ncols())
            .context("beta LDA occupied-virtual response dimension overflow")?;
        let dimension = alpha_dimension
            .checked_add(beta_dimension)
            .context("unrestricted LDA response dimension overflow")?;

        let _blas_guard = SingleThreadedBlas::acquire();
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for unrestricted LDA response")?;
        let mut response = Array2::<f64>::zeros((dimension, dimension));
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    response += &self.build_unrestricted_ov_kernel_batch(
                        alpha_density,
                        beta_density,
                        alpha_occupied_coefficients,
                        alpha_virtual_coefficients,
                        beta_occupied_coefficients,
                        beta_virtual_coefficients,
                        batch.start,
                        &batch.values,
                        &linalg,
                    )?;
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao_values = self.basis.evaluate_batch(self.grid.batch(start..end));
                    response += &self.build_unrestricted_ov_kernel_batch(
                        alpha_density,
                        beta_density,
                        alpha_occupied_coefficients,
                        alpha_virtual_coefficients,
                        beta_occupied_coefficients,
                        beta_virtual_coefficients,
                        start,
                        &ao_values,
                        &linalg,
                    )?;
                }
            }
        }
        symmetrize_xc_matrix(&mut response);
        Ok(response)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_unrestricted_ov_kernel_batch(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        alpha_virtual_coefficients: ndarray::ArrayView2<'_, f64>,
        beta_occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        beta_virtual_coefficients: ndarray::ArrayView2<'_, f64>,
        start: usize,
        ao_values: &Array2<f64>,
        linalg: &LinAlg,
    ) -> Result<Array2<f64>> {
        let point_count = ao_values.ncols();
        let alpha_density_times_ao = linalg.matmul(alpha_density, ao_values);
        let beta_density_times_ao = linalg.matmul(beta_density, ao_values);
        let mut rho_alpha = vec![0.0; point_count];
        let mut rho_beta = vec![0.0; point_count];
        for point in 0..point_count {
            for ao in 0..self.number_of_aos() {
                rho_alpha[point] += ao_values[(ao, point)] * alpha_density_times_ao[(ao, point)];
                rho_beta[point] += ao_values[(ao, point)] * beta_density_times_ao[(ao, point)];
            }
            if rho_alpha[point] < -1.0e-10
                || rho_beta[point] < -1.0e-10
                || !rho_alpha[point].is_finite()
                || !rho_beta[point].is_finite()
            {
                bail!(
                    "DFT unrestricted grid density is invalid at point {}: rho_alpha={:.8e}, rho_beta={:.8e}",
                    start + point,
                    rho_alpha[point],
                    rho_beta[point]
                );
            }
            rho_alpha[point] = rho_alpha[point].max(0.0);
            rho_beta[point] = rho_beta[point].max(0.0);
        }
        let mut kernels = vec![LdaKernelOutput::default(); point_count];
        self.functional
            .evaluate_kernel_batch(&rho_alpha, &rho_beta, &mut kernels)?;

        let alpha_occupied_values =
            linalg.matmul_views(alpha_occupied_coefficients.t(), ao_values.view());
        let alpha_virtual_values =
            linalg.matmul_views(alpha_virtual_coefficients.t(), ao_values.view());
        let beta_occupied_values =
            linalg.matmul_views(beta_occupied_coefficients.t(), ao_values.view());
        let beta_virtual_values =
            linalg.matmul_views(beta_virtual_coefficients.t(), ao_values.view());
        let alpha_dimension =
            alpha_occupied_coefficients.ncols() * alpha_virtual_coefficients.ncols();
        let beta_dimension = beta_occupied_coefficients.ncols() * beta_virtual_coefficients.ncols();
        let dimension = alpha_dimension + beta_dimension;
        let mut alpha_transitions = Array2::<f64>::zeros((alpha_dimension, point_count));
        let mut beta_transitions = Array2::<f64>::zeros((beta_dimension, point_count));
        for i in 0..alpha_occupied_coefficients.ncols() {
            for a in 0..alpha_virtual_coefficients.ncols() {
                let ia = i * alpha_virtual_coefficients.ncols() + a;
                for point in 0..point_count {
                    alpha_transitions[(ia, point)] =
                        alpha_occupied_values[(i, point)] * alpha_virtual_values[(a, point)];
                }
            }
        }
        for i in 0..beta_occupied_coefficients.ncols() {
            for a in 0..beta_virtual_coefficients.ncols() {
                let ia = i * beta_virtual_coefficients.ncols() + a;
                for point in 0..point_count {
                    beta_transitions[(ia, point)] =
                        beta_occupied_values[(i, point)] * beta_virtual_values[(a, point)];
                }
            }
        }

        let weighted = |transitions: &Array2<f64>, component: fn(LdaKernelOutput) -> f64| {
            let mut result = transitions.clone();
            for point in 0..point_count {
                let scale = self.grid.weights()[start + point] * component(kernels[point]);
                for transition in 0..transitions.nrows() {
                    result[(transition, point)] *= scale;
                }
            }
            result
        };
        let weighted_aa = weighted(&alpha_transitions, |kernel| kernel.alpha_alpha);
        let weighted_ab = weighted(&alpha_transitions, |kernel| kernel.alpha_beta);
        let weighted_bb = weighted(&beta_transitions, |kernel| kernel.beta_beta);
        let aa = linalg.matmul_transpose_right_views(weighted_aa.view(), alpha_transitions.view());
        let ab = linalg.matmul_transpose_right_views(weighted_ab.view(), beta_transitions.view());
        let bb = linalg.matmul_transpose_right_views(weighted_bb.view(), beta_transitions.view());
        let mut response = Array2::<f64>::zeros((dimension, dimension));
        for row in 0..alpha_dimension {
            for column in 0..alpha_dimension {
                response[(row, column)] = aa[(row, column)];
            }
            for column in 0..beta_dimension {
                response[(row, alpha_dimension + column)] = ab[(row, column)];
                response[(alpha_dimension + column, row)] = ab[(row, column)];
            }
        }
        for row in 0..beta_dimension {
            for column in 0..beta_dimension {
                response[(alpha_dimension + row, alpha_dimension + column)] = bb[(row, column)];
            }
        }
        Ok(response)
    }

    /// Builds the complete closed-shell occupied-virtual LDA response block.
    ///
    /// The returned row/column ordering is `(i,a)` with occupied `i`
    /// outermost. It contains the spin-adapted XC contribution expected by
    /// the spatial-orbital TDDFT A and B matrices:
    ///
    /// - density/singlet: `2 integral ia f_restricted jb`, equal to
    ///   `integral ia (f_aa+f_ab) jb` at a closed-shell density;
    /// - spin/triplet: `2 integral ia f_spin jb`, equal to
    ///   `integral ia (f_aa-f_ab) jb`.
    ///
    /// Occupied and virtual MO values are formed once per grid batch. Their
    /// products are contracted as a dense weighted Gram matrix, avoiding one
    /// complete grid pass per excitation.
    pub fn build_closed_shell_ov_kernel_matrix(
        &self,
        density: &Array2<f64>,
        occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        virtual_coefficients: ndarray::ArrayView2<'_, f64>,
        channel: LdaKernelChannel,
    ) -> Result<Array2<f64>> {
        let number_of_aos = self.number_of_aos();
        if density.dim() != (number_of_aos, number_of_aos) {
            bail!("DFT ground-state density dimension does not match the prepared AO basis");
        }
        if density.iter().any(|value| !value.is_finite()) {
            bail!("DFT ground-state density contains a non-finite value");
        }
        if occupied_coefficients.nrows() != number_of_aos || occupied_coefficients.ncols() == 0 {
            bail!("DFT occupied MO coefficients do not match the prepared AO basis");
        }
        if virtual_coefficients.nrows() != number_of_aos || virtual_coefficients.ncols() == 0 {
            bail!("DFT virtual MO coefficients do not match the prepared AO basis");
        }
        if occupied_coefficients
            .iter()
            .chain(virtual_coefficients.iter())
            .any(|value| !value.is_finite())
        {
            bail!("DFT occupied-virtual MO coefficients contain a non-finite value");
        }
        let dimension = occupied_coefficients
            .ncols()
            .checked_mul(virtual_coefficients.ncols())
            .context("LDA occupied-virtual response dimension overflow")?;

        // No SingleThreadedBlas guard: sequential grid batches of large GEMMs,
        // where threaded BLAS pays (see the GGA kernel, 2026-10-03).
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for the LDA response kernel")?;
        let mut response = Array2::<f64>::zeros((dimension, dimension));
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    response += &self.build_closed_shell_ov_kernel_batch(
                        density,
                        occupied_coefficients,
                        virtual_coefficients,
                        channel,
                        batch.start,
                        &batch.values,
                        &linalg,
                    )?;
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao_values = self.basis.evaluate_batch(self.grid.batch(start..end));
                    response += &self.build_closed_shell_ov_kernel_batch(
                        density,
                        occupied_coefficients,
                        virtual_coefficients,
                        channel,
                        start,
                        &ao_values,
                        &linalg,
                    )?;
                }
            }
        }
        symmetrize_xc_matrix(&mut response);
        Ok(response)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_closed_shell_ov_kernel_batch(
        &self,
        density: &Array2<f64>,
        occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        virtual_coefficients: ndarray::ArrayView2<'_, f64>,
        channel: LdaKernelChannel,
        start: usize,
        ao_values: &Array2<f64>,
        linalg: &LinAlg,
    ) -> Result<Array2<f64>> {
        let point_count = ao_values.ncols();
        let density_times_ao = linalg.matmul(density, ao_values);
        let mut rho = vec![0.0; point_count];
        for point in 0..point_count {
            rho[point] = (0..self.number_of_aos())
                .map(|ao| ao_values[(ao, point)] * density_times_ao[(ao, point)])
                .sum::<f64>();
            if rho[point] < -1.0e-10 || !rho[point].is_finite() {
                bail!(
                    "DFT ground-state grid density is invalid at point {}: {:.8e}",
                    start + point,
                    rho[point]
                );
            }
            rho[point] = rho[point].max(0.0);
        }
        let mut kernels = vec![0.0; point_count];
        self.functional
            .evaluate_closed_shell_kernel_batch(&rho, channel, &mut kernels)?;

        let occupied_values = linalg.matmul_views(occupied_coefficients.t(), ao_values.view());
        let virtual_values = linalg.matmul_views(virtual_coefficients.t(), ao_values.view());
        let occupied = occupied_coefficients.ncols();
        let virtuals = virtual_coefficients.ncols();
        let dimension = occupied * virtuals;
        let mut transitions = Array2::<f64>::zeros((dimension, point_count));
        for i in 0..occupied {
            for a in 0..virtuals {
                let ia = i * virtuals + a;
                for point in 0..point_count {
                    transitions[(ia, point)] =
                        occupied_values[(i, point)] * virtual_values[(a, point)];
                }
            }
        }
        let mut weighted_transitions = transitions.clone();
        for point in 0..point_count {
            if !kernels[point].is_finite() {
                bail!(
                    "LDA XC response kernel returned a non-finite value at point {}",
                    start + point
                );
            }
            let scale = 2.0 * self.grid.weights()[start + point] * kernels[point];
            for ia in 0..dimension {
                weighted_transitions[(ia, point)] *= scale;
            }
        }
        Ok(linalg.matmul_transpose_right_views(weighted_transitions.view(), transitions.view()))
    }

    fn apply_restricted_kernel_batch(
        &self,
        density: &Array2<f64>,
        density_perturbation: &Array2<f64>,
        start: usize,
        ao_values: &Array2<f64>,
        linalg: &LinAlg,
    ) -> Result<Array2<f64>> {
        let point_count = ao_values.ncols();
        let density_times_ao = linalg.matmul(density, ao_values);
        let perturbation_times_ao = linalg.matmul(density_perturbation, ao_values);
        let mut rho = vec![0.0; point_count];
        let mut delta_rho = vec![0.0; point_count];
        for point in 0..point_count {
            rho[point] = (0..self.number_of_aos())
                .map(|ao| ao_values[(ao, point)] * density_times_ao[(ao, point)])
                .sum::<f64>();
            delta_rho[point] = (0..self.number_of_aos())
                .map(|ao| ao_values[(ao, point)] * perturbation_times_ao[(ao, point)])
                .sum::<f64>();
            if rho[point] < -1.0e-10 || !rho[point].is_finite() {
                bail!(
                    "DFT ground-state grid density is invalid at point {}: {:.8e}",
                    start + point,
                    rho[point]
                );
            }
            if !delta_rho[point].is_finite() {
                bail!(
                    "DFT density response is non-finite at point {}",
                    start + point
                );
            }
            rho[point] = rho[point].max(0.0);
        }

        let mut kernels = vec![0.0; point_count];
        self.functional
            .evaluate_restricted_kernel_batch(&rho, &mut kernels)?;
        let mut weighted_ao = Array2::<f64>::zeros(ao_values.raw_dim());
        for point in 0..point_count {
            if !kernels[point].is_finite() {
                bail!(
                    "LDA XC kernel returned a non-finite value at point {}",
                    start + point
                );
            }
            let scale = self.grid.weights()[start + point] * kernels[point] * delta_rho[point];
            for ao in 0..self.number_of_aos() {
                weighted_ao[(ao, point)] = ao_values[(ao, point)] * scale;
            }
        }
        Ok(linalg.matmul_transpose_right_views(weighted_ao.view(), ao_values.view()))
    }
}

fn validate_lda_response_coefficients(
    label: &str,
    coefficients: ndarray::ArrayView2<'_, f64>,
    number_of_aos: usize,
) -> Result<()> {
    if coefficients.nrows() != number_of_aos || coefficients.ncols() == 0 {
        bail!("DFT {label} coefficients do not match the prepared AO basis");
    }
    if coefficients.iter().any(|value| !value.is_finite()) {
        bail!("DFT {label} coefficients contain a non-finite value");
    }
    Ok(())
}

fn merge_spin_xc_partials(result: &mut SpinXcIntegrationResult, partials: Vec<SpinXcBatchPartial>) {
    for partial in partials {
        result.xc_energy += partial.xc_energy;
        result.integrated_alpha_electrons += partial.integrated_alpha_electrons;
        result.integrated_beta_electrons += partial.integrated_beta_electrons;
        result.alpha_xc_matrix += &partial.alpha_xc_matrix;
        result.beta_xc_matrix += &partial.beta_xc_matrix;
    }
}

pub(super) fn symmetrize_xc_matrix(matrix: &mut Array2<f64>) {
    for row in 0..matrix.nrows() {
        for column in 0..row {
            let value = 0.5 * (matrix[(row, column)] + matrix[(column, row)]);
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
}
