//! Density-gradient evaluation and GGA exchange-correlation matrix integration.
//!
//! This is the generalized-gradient sibling of `xc_integrator`. It shares that
//! module's mathematical conventions and public result types, but every batch
//! also evaluates the AO position derivatives and the density gradient
//! invariant needed by a `GgaFunctional`.
//!
//! Grid batches are independent, so integration runs in memory-bounded waves
//! of concurrent batches. Restricted batches fuse density, functional and
//! matrix evaluation into one task, reusing their AO data immediately. Their
//! combined wall time is reported without inventing separate overlapping
//! phase times. Unrestricted integration uses the same batch-local strategy.
//! Both paths merge partials in ascending grid order, independently of which
//! worker finishes first.
//!
//! A wave holds as many batches as the memory budget allows, which is
//! deliberately far more than the worker count. Batch costs are highly uneven
//! once AO screening is active, so releasing many batches at once lets Rayon
//! balance them by work stealing instead of stalling every worker at a barrier
//! behind the single most expensive batch in a wave.

use std::time::Instant;


mod contractions;
use contractions::GridWork;

use anyhow::{bail, Context, Result};
use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use rayon::prelude::*;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::numeric::blas_threads::SingleThreadedBlas;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::{array_bytes, MemoryBudget};

use super::ao_grid::{AoValuesAndGradient, PreparedAoBasis};
use super::functionals::{
    GgaFunctional, GgaKernelFunctional, GgaOutput, RestrictedGgaKernelOutput, SpinGgaKernelOutput,
};
use super::molecular_grid::MolecularGrid;
use super::xc_integrator::{SpinXcIntegrationResult, XcIntegrationResult, XcIntegrationTimings};

/// AO magnitude below which a basis function is treated as absent from a
/// grid batch.
///
/// A grid batch is a contiguous run of points and the molecular grid is
/// atom-centred, so a batch is spatially localized: most basis functions of a
/// molecule of any size are numerically zero across all of its points. Both
/// dominant costs in this module are matrix products whose cost grows with the
/// square of the AO count, so discarding those functions per batch is the
/// single largest available saving, and it applies to serial and parallel runs
/// alike.
///
/// The threshold is deliberately far below the accuracy of any quantity this
/// integrator reports. It is compared against AO values *and* AO gradient
/// components, never the value alone: a p-type function vanishes exactly at
/// its own nucleus while its derivative there is maximal, so screening on
/// magnitude alone would discard functions that dominate the density gradient.
pub(super) const AO_SCREENING_THRESHOLD: f64 = 1.0e-14;

/// Experiment hook: `BEHEMOTH_EXPERIMENT_AO_SCREENING=<f64>` overrides the
/// batch AO screening threshold for this process. Not a production setting.
fn ao_screening_threshold() -> f64 {
    static VALUE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("BEHEMOTH_EXPERIMENT_AO_SCREENING")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(AO_SCREENING_THRESHOLD)
    })
}

#[cfg(test)]
#[path = "gga_spin_optimization_tests.rs"]
mod spin_optimization_tests;

// Spatial ordering and integration must use the same tuning choice. The
// large-basis eight-core default is validated by the PBE/def2-TZVP benchmark;
// smaller cases retain their previous 256-point setting. The development
// override allows recovery binaries and controlled batch tests to be compared.
pub(crate) fn preferred_gga_batch_points(number_of_aos: usize) -> usize {
    match std::env::var("BEHEMOTH_EXPERIMENT_GGA_BATCH").as_deref() {
        Ok("64") => 64,
        Ok("128") => 128,
        Ok("256") => 256,
        Ok(other) => other.parse().ok().filter(|v| *v > 0).unwrap_or(256),
        _ if number_of_aos >= 512 && rayon::current_num_threads() >= 8 => 128,
        _ => 256,
    }
}

/// One grid batch's AO values and gradients, restricted to the basis
/// functions that are numerically present somewhere in that batch.
///
/// `active` holds the retained functions' original AO indices in ascending
/// order, so a screened quantity can be scattered back into the full AO
/// dimension. Retaining ascending order also keeps the scatter deterministic.
#[derive(Clone, Debug)]
pub(super) struct ScreenedAoBatch {
    pub(super) active: Vec<u32>,
    pub(super) values: Array2<f64>,
    pub(super) gradient: [Array2<f64>; 3],
}

impl ScreenedAoBatch {
    /// Build the same AO-by-point matrices as the full evaluator followed
    /// by screening. The first map skips shells below a conservative
    /// value-and-derivative bound. The second keeps the user threshold
    /// and maps each surviving row back into the original AO basis.
    pub(super) fn evaluate(
        basis: &PreparedAoBasis,
        batch: super::molecular_grid::MolecularGridBatch<'_>,
        threshold: f64,
    ) -> Self {
        let (rows, candidates) = basis.xc_gradient_candidates(batch, threshold);
        let mut result = Self::from_complete(&candidates, threshold);
        for i in &mut result.active {
            *i = rows[*i as usize] as u32;
        }
        result
    }

    /// Discards basis functions that are negligible across a whole batch.
    pub(super) fn from_complete(complete: &AoValuesAndGradient, threshold: f64) -> Self {
        let (number_of_aos, point_count) = complete.values.dim();
        let mut active = Vec::new();
        for ao_index in 0..number_of_aos {
            let is_present = (0..point_count).any(|point| {
                complete.values[(ao_index, point)].abs() > threshold
                    || complete.gradient[0][(ao_index, point)].abs() > threshold
                    || complete.gradient[1][(ao_index, point)].abs() > threshold
                    || complete.gradient[2][(ao_index, point)].abs() > threshold
            });
            if is_present {
                active.push(ao_index as u32);
            }
        }

        // The AO rows are contiguous in the point direction. Copy each
        // live row once rather than interleaving four indexed gathers.
        let gather = |source: &Array2<f64>| {
            let mut rows = Vec::with_capacity(active.len() * point_count);
            for &i in &active {
                rows.extend_from_slice(source.row(i as usize).as_slice().unwrap());
            }
            Array2::from_shape_vec((active.len(), point_count), rows).unwrap()
        };
        Self {
            values: gather(&complete.values),
            gradient: complete.gradient.each_ref().map(gather),
            active,
        }
    }

    /// Number of basis functions retained for this batch.
    pub(super) fn retained_ao_count(&self) -> usize {
        self.active.len()
    }

    /// Number of grid points in this batch.
    pub(super) fn point_count(&self) -> usize {
        self.values.ncols()
    }
}

/// Density, gradient, and electron-count partial for one grid batch.
pub(super) struct DensityBatch {
    pub(super) rho: Vec<f64>,
    pub(super) gradient: [Vec<f64>; 3],
    pub(super) sigma: Vec<f64>,
    pub(super) integrated_electron_count: f64,
}

/// Linear density and gradient response to an AO-density direction.
pub(super) struct DensityDirectionBatch {
    pub(super) rho: Vec<f64>,
    pub(super) gradient: [Vec<f64>; 3],
}

/// Functional values and energy partial for one grid batch.
struct FunctionalBatch {
    values: Vec<GgaOutput>,
    xc_energy: f64,
}

pub(super) struct SpinDensityBatch {
    pub(super) rho_alpha: Vec<f64>,
    pub(super) rho_beta: Vec<f64>,
    pub(super) gradient_alpha: [Vec<f64>; 3],
    pub(super) gradient_beta: [Vec<f64>; 3],
    pub(super) sigma_aa: Vec<f64>,
    pub(super) sigma_ab: Vec<f64>,
    pub(super) sigma_bb: Vec<f64>,
    integrated_alpha_electrons: f64,
    integrated_beta_electrons: f64,
}

struct SpinMatrixPartial {
    alpha: Array2<f64>,
    beta: Array2<f64>,
}

/// One retained AO-plus-gradient block corresponding to a fixed grid range.
///
/// The block is stored already screened. Which basis functions survive
/// screening depends only on the grid points and the basis, never on the
/// density, so the mask is computed once here and reused unchanged by every
/// SCF iteration -- and the cache itself is correspondingly smaller than the
/// unscreened AO data would be.
#[derive(Clone, Debug)]
pub(super) struct CachedAoGradientBatch {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) values: ScreenedAoBatch,
}

/// Determines whether fixed AO and gradient values are retained or
/// recomputed by batch, mirroring `xc_integrator::AoStorage`.
#[derive(Clone, Debug)]
pub(super) enum AoStorage {
    Cached(Vec<CachedAoGradientBatch>),
    OnDemand,
}

/// Reusable molecular-grid integrator for a single basis and GGA functional.
///
/// The object owns the grid for the same reason `PreparedXcIntegrator` does:
/// its points remain fixed across every SCF iteration, while every
/// density-dependent array is batch-local and released before the next batch.
/// AO values and their three gradient components are retained across SCF
/// iterations whenever the memory budget allows it, exactly as the local
/// -density integrator already retains its (smaller, gradient-free) AO cache.
#[derive(Clone, Debug)]
pub struct PreparedGgaXcIntegrator<F: GgaFunctional> {
    pub(super) basis: PreparedAoBasis,
    pub(super) grid: MolecularGrid,
    pub(super) functional: F,
    pub(super) batch_size: usize,
    active_workers: usize,
    batches_per_wave: usize,
    pub(super) ao_storage: AoStorage,
    ao_preparation_seconds: f64,
}

struct RestrictedResponseGroundBatch {
    start: usize,
    end: usize,
    ground: DensityBatch,
    values: Vec<GgaOutput>,
    kernels: Vec<RestrictedGgaKernelOutput>,
}

struct UnrestrictedResponseGroundBatch {
    start: usize,
    end: usize,
    ground: SpinDensityBatch,
    values: Vec<GgaOutput>,
    kernels: Vec<SpinGgaKernelOutput>,
}

/// Density-dependent part of a **polarized** GGA kernel, prepared once for many
/// Davidson sigma vectors.
///
/// The open-shell counterpart of [`PreparedRestrictedGgaKernelAction`], and it
/// exists for the same reason: without it every operator application in a
/// Casida solve or a Z-vector equation re-evaluates the alpha and beta
/// densities, the functional and its second derivatives on every grid batch,
/// and walks those batches serially. On an open-shell excited-state gradient
/// that is the dominant cost of the whole calculation.
pub struct PreparedUnrestrictedGgaKernelAction<'a, F: GgaKernelFunctional> {
    integrator: &'a PreparedGgaXcIntegrator<F>,
    batches: Vec<UnrestrictedResponseGroundBatch>,
}

/// Density-dependent part of a restricted GGA kernel prepared once for many
/// Davidson sigma vectors.
///
/// AO values remain owned by the parent integrator. This object caches only
/// the fixed ground-state density/gradient, GGA first derivatives, and LibXC
/// second derivatives. Trial-density contractions remain matrix-free.
pub struct PreparedRestrictedGgaKernelAction<'a, F: GgaKernelFunctional> {
    integrator: &'a PreparedGgaXcIntegrator<F>,
    batches: Vec<RestrictedResponseGroundBatch>,
}

impl<F: GgaFunctional> PreparedGgaXcIntegrator<F> {
    /// Prepares AO layout, a memory-bounded batch size, and a worker count.
    pub fn new(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: MolecularGrid,
        functional: F,
        max_memory_mb: usize,
    ) -> Result<Self> {
        Self::new_with_spin_tuning(
            molecule,
            representation,
            grid,
            functional,
            max_memory_mb,
            false,
        )
    }

    /// Rebuild the spatial grouping used for restricted SCF when the
    /// response driver owns a fresh atom-centred grid. No point, weight
    /// or derivative is removed. Local batches reduce the number of AO
    /// products on every subsequent Davidson application. Leave `new`
    /// unchanged for callers that supply a prescribed point order.
    pub(crate) fn new_for_response(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: MolecularGrid,
        functional: F,
        max_memory_mb: usize,
        nao: usize,
    ) -> Result<Self> {
        let grid = grid.spatially_ordered(preferred_gga_batch_points(nao));
        Self::new(molecule, representation, grid, functional, max_memory_mb)
    }

    /// UKS spatially groups complete quadrature tuples at its memory-bounded
    /// batch size. The public RKS constructor and its caller's grid ordering
    /// remain unchanged; this does not prune points or relax AO screening.
    pub(crate) fn new_unrestricted(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: MolecularGrid,
        functional: F,
        max_memory_mb: usize,
    ) -> Result<Self> {
        Self::new_with_spin_tuning(
            molecule,
            representation,
            grid,
            functional,
            max_memory_mb,
            true,
        )
    }

    fn new_with_spin_tuning(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        grid: MolecularGrid,
        functional: F,
        max_memory_mb: usize,
        unrestricted: bool,
    ) -> Result<Self> {
        if grid.is_empty() {
            bail!("GGA XC integration requires a nonempty molecular grid");
        }
        let basis = PreparedAoBasis::new(molecule, representation)?;
        let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
        let number_of_aos = basis.number_of_aos();

        // Per point and per worker: one value row and three gradient rows for
        // every AO, spin-density contractions and weighted AO blocks, plus
        // both spin descriptors and functional outputs. The bound covers the
        // unrestricted path too, including its on-demand AO cache fallback.
        let per_ao_terms = number_of_aos
            .checked_mul(8)
            .context("DFT GGA grid-batch size overflow")?;
        let bytes_per_point = array_bytes::<f64>(
            per_ao_terms
                .checked_add(32)
                .context("DFT GGA grid-batch size overflow")?,
        )
        .context("DFT GGA grid-batch byte count overflow")?;
        // Both spin packed accumulators plus current-batch density/product
        // scratch. The restricted path conservatively uses the same bound.
        let fixed_scratch = array_bytes::<f64>(
            number_of_aos
                .checked_mul(number_of_aos)
                .and_then(|value| value.checked_mul(4))
                .context("DFT GGA XC matrix size overflow")?,
        )
        .context("DFT GGA XC matrix byte count overflow")?;

        // A retained AO-plus-gradient cache needs 4 * number_of_aos values per
        // point (one value row and three gradient rows), exactly four times
        // the local-density integrator's cache size. The same "at most half
        // the budget" rule is used so the remaining half stays available for
        // density, functional, and matrix scratch, and for the packed ERI and
        // Coulomb-build storage the RKS driver also holds concurrently.
        let complete_ao_bytes = array_bytes::<f64>(
            number_of_aos
                .checked_mul(4)
                .and_then(|value| value.checked_mul(grid.len()))
                .context("DFT GGA AO cache size overflow")?,
        )
        .context("DFT GGA AO cache byte count overflow")?;
        let cache_allowed = complete_ao_bytes <= budget.max_bytes() / 2;
        let shared_bytes = if cache_allowed { complete_ao_bytes } else { 0 };

        // A grid batch's AO-plus-gradient block is read twice per SCF
        // iteration (once to form the density, once to form the XC matrix),
        // and every basis function in it is touched at every one of its
        // points both times. A large batch -- 4096 points, matching the
        // local-density integrator's choice -- makes that block many
        // megabytes, comfortably larger than one core's L2 and competing with
        // other cores for L3, so the second read on this hardware may not hit
        // any cache at all. A smaller batch measurably improves the picture:
        // on the toluene/def2-SVP benchmark this integrator is validated
        // against, the ~340,000-point grid ran the same eight-core SCF 22%
        // faster at 512 points per batch than at 4096 (4.88 s vs 6.31 s),
        // while 1-core and 4-core totals were unaffected within measurement
        // noise. This is a cache-residency tuning constant, not a correctness
        // one -- retuning it if the dominant hardware this runs on changes
        // materially (much larger per-core caches, or a very different AO
        // count per grid point) is expected and safe.
        // On eight cores the 240-AO UKS/def2-TZVP benchmark favors 128
        // points over 64/256. Extend the existing large-basis heuristic to
        // medium UKS bases; this changes neither quadrature nor screening.
        let preferred_batch_points =
            if unrestricted && number_of_aos >= 192 && rayon::current_num_threads() >= 8 {
                match std::env::var("BEHEMOTH_EXPERIMENT_GGA_BATCH").as_deref() {
                    Ok("64") => 64,
                    Ok("256") => 256,
                    _ => 128,
                }
            } else {
                preferred_gga_batch_points(number_of_aos)
            };
        let preferred_points = grid.len().min(preferred_batch_points);
        let preferred_worker_scratch = fixed_scratch
            .checked_add(
                bytes_per_point
                    .checked_mul(preferred_points)
                    .context("DFT GGA worker scratch size overflow")?,
            )
            .context("DFT GGA worker scratch byte count overflow")?;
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
            bail!("DFT memory budget cannot hold one GGA XC integration point");
        }

        let batch_count = (grid.len() + batch_size - 1) / batch_size;
        let scratch_per_batch = bytes_per_point
            .checked_mul(batch_size)
            .and_then(|value| value.checked_add(fixed_scratch))
            .context("DFT GGA per-batch scratch size overflow")?;
        let ao_start = Instant::now();
        // Radial-shell order gives diffuse batches unnecessarily broad AO
        // masks. Group nearby points before preparing the reusable cache,
        // with leaves aligned to the actual memory-bounded SCF batches.
        // Move owners and base weights together with the points so the
        // gradient receives exactly the SCF grid and its full response data.
        // Charge this one-time permutation to AO-grid preparation, including
        // the on-demand path, rather than omitting it from stage timings.
        let grid = if unrestricted {
            grid.spatially_ordered(batch_size)
        } else {
            grid
        };
        // A dense estimate can forbid caching even when most shells are
        // spatially absent. Recheck the ordered batches with the same
        // conservative support bound as the evaluator. Preserve the half-
        // budget cap and room for every active worker, without a trial
        // allocation or changing how points are grouped.
        let cache_bytes = if cache_allowed {
            Some(shared_bytes)
        } else {
            let allowance = (budget.max_bytes() / 2)
                .min(budget.remaining_after(scratch_per_batch.saturating_mul(active_workers)));
            basis.xc_cache_bytes(&grid, batch_size, ao_screening_threshold(), allowance)
        };
        let shared_bytes = cache_bytes.unwrap_or(0);
        // How many batches may be in flight at once.
        //
        // Sizing this to the worker count alone would be a mistake once AO
        // screening is active: a batch's cost grows with the square of the
        // basis functions it retains, and that count varies enormously across
        // the grid -- batches deep in the diffuse outer region retain almost
        // nothing, while batches near the nuclei retain most of the basis.
        // Handing workers exactly one batch each and then waiting for all of
        // them forces every wave to run at the speed of its most expensive
        // batch. Releasing many more batches than workers instead lets Rayon
        // steal work across the whole spread, so a worker that draws a cheap
        // batch immediately picks up another rather than idling at a barrier.
        // The count is still bounded by the memory budget, which is what the
        // waves were there to enforce in the first place.
        let batches_per_wave = (budget.remaining_after(shared_bytes) / scratch_per_batch.max(1))
            .max(active_workers.max(1))
            .min(batch_count.max(1));

        let ao_storage = if cache_bytes.is_some() {
            let ranges = (0..grid.len())
                .step_by(batch_size)
                .map(|start| (start, (start + batch_size).min(grid.len())))
                .collect::<Vec<_>>();
            // Building the cache is itself embarrassingly parallel across
            // batches; unlike `xc_integrator`, which builds its (four times
            // smaller) cache serially, the larger GGA cache is worth
            // parallelizing here since it is paid for once and then reused
            // by every SCF iteration.
            let batches = ranges
                .par_iter()
                .map(|&(start, end)| CachedAoGradientBatch {
                    start,
                    end,
                    values: ScreenedAoBatch::evaluate(
                        &basis,
                        grid.batch(start..end),
                        ao_screening_threshold(),
                    ),
                })
                .collect::<Vec<_>>();
            AoStorage::Cached(batches)
        } else {
            AoStorage::OnDemand
        };
        let ao_preparation_seconds = ao_start.elapsed().as_secs_f64();

        if std::env::var_os("BEHEMOTH_PROFILE_GGA_XC").is_some() {
            if let AoStorage::Cached(batches) = &ao_storage {
                let ao_points: usize = batches
                    .iter()
                    .map(|b| b.values.retained_ao_count() * b.values.point_count())
                    .sum();
                let ao_pair_points: usize = batches
                    .iter()
                    .map(|b| b.values.retained_ao_count().pow(2) * b.values.point_count())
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

    /// Number of AOs expected in every input density and output XC matrix.
    pub const fn number_of_aos(&self) -> usize {
        self.basis.number_of_aos()
    }

    /// Number of molecular integration points retained after grid pruning.
    pub fn grid_point_count(&self) -> usize {
        self.grid.len()
    }

    /// Transfer the unchanged quadrature to the post-SCF gradient, releasing
    /// the much larger AO cache without rebuilding the molecular grid.
    pub(crate) fn into_grid(self) -> MolecularGrid {
        self.grid
    }

    /// Functional label used by this prepared integrator.
    pub fn functional_name(&self) -> &'static str {
        self.functional.name()
    }

    /// Number of concurrent grid batches permitted by the memory budget.
    pub const fn active_workers(&self) -> usize {
        self.active_workers
    }

    /// Time used once to prepare and optionally cache fixed AO and gradient
    /// values.
    pub const fn ao_preparation_seconds(&self) -> f64 {
        self.ao_preparation_seconds
    }

    /// True when AO and gradient values are retained across SCF iterations.
    pub fn has_cached_ao_values(&self) -> bool {
        matches!(self.ao_storage, AoStorage::Cached(_))
    }

    /// Integrates E_xc and V_xc for a spin-summed restricted AO density.
    pub fn integrate(&self, density: &Array2<f64>) -> Result<XcIntegrationResult> {
        self.integrate_internal(density, None)
    }

    /// Uses P = 2 C_occ C_occ^T only when the SCF driver supplies orbitals
    /// that exactly factor this density. Mixed/initial densities use integrate.
    pub(crate) fn integrate_with_orbitals(
        &self,
        density: &Array2<f64>,
        molecular_orbitals: &Array2<f64>,
        occupied: usize,
    ) -> Result<XcIntegrationResult> {
        if molecular_orbitals.nrows() != self.number_of_aos()
            || occupied > molecular_orbitals.ncols()
        {
            bail!("GGA molecular-orbital dimensions do not match the prepared AO basis");
        }
        if molecular_orbitals.iter().any(|value| !value.is_finite()) {
            bail!("GGA molecular orbitals contain a non-finite value");
        }
        self.integrate_internal(density, Some((molecular_orbitals, occupied)))
    }

    fn integrate_internal(
        &self,
        density: &Array2<f64>,
        orbitals: Option<(&Array2<f64>, usize)>,
    ) -> Result<XcIntegrationResult> {
        let total_start = Instant::now();
        let number_of_aos = self.number_of_aos();
        if density.dim() != (number_of_aos, number_of_aos) {
            bail!("DFT GGA density dimension does not match the prepared AO basis");
        }
        if density.iter().any(|value| !value.is_finite()) {
            bail!("DFT GGA density contains a non-finite value");
        }

        let mut result = XcIntegrationResult {
            xc_energy: 0.0,
            integrated_electron_count: 0.0,
            xc_matrix: Array2::zeros((number_of_aos, number_of_aos)),
            timings: XcIntegrationTimings::default(),
        };

        // Every phase below distributes grid batches across Rayon workers and
        // calls BLAS inside each one. Letting BLAS spawn its own threads there
        // multiplies the two layers of parallelism together and oversubscribes
        // the machine; pinning it to one thread for the duration of the region
        // leaves all concurrency to Rayon, which is the layer already bounded
        // by the memory budget.
        let _blas_guard = SingleThreadedBlas::acquire();

        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                // The cache already paid the AO-evaluation cost once in
                // `new`; every SCF iteration reuses it, so waves here only
                // need to size the density/functional/matrix phases.
                for wave in batches.chunks(self.batches_per_wave.max(1)) {
                    self.integrate_wave_cached(density, orbitals, wave, &mut result)?;
                }
            }
            AoStorage::OnDemand => {
                let ranges = (0..self.grid.len())
                    .step_by(self.batch_size)
                    .map(|start| (start, (start + self.batch_size).min(self.grid.len())))
                    .collect::<Vec<_>>();
                // The same budget-derived wave size applies here. It matters
                // more on this path, where a wave also holds one freshly
                // evaluated AO block per batch rather than reusing a cache.
                for wave in ranges.chunks(self.batches_per_wave.max(1)) {
                    self.integrate_wave_on_demand(density, orbitals, wave, &mut result)?;
                }
            }
        }

        // Waves have already combined both off-diagonal orientations into
        // the upper triangle; the lower triangle is still zero. Complete the
        // symmetric matrix here. Diagonals retain the original half-weight
        // convention and therefore still need their factor of two.
        for row in 0..number_of_aos {
            result.xc_matrix[(row, row)] *= 2.0;
            for column in 0..row {
                let value = result.xc_matrix[(row, column)] + result.xc_matrix[(column, row)];
                result.xc_matrix[(row, column)] = value;
                result.xc_matrix[(column, row)] = value;
            }
        }
        result.timings.total_seconds = total_start.elapsed().as_secs_f64();
        Ok(result)
    }

    /// Integrates a spin-polarized GGA density and returns independent alpha
    /// and beta XC potential matrices.
    pub fn integrate_unrestricted(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> Result<SpinXcIntegrationResult> {
        self.integrate_unrestricted_internal(alpha_density, beta_density, None)
    }

    /// The SCF driver supplies these factors only for unmixed unit-occupation
    /// projectors. Initial and mixed densities retain the dense contraction.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn integrate_unrestricted_with_orbitals(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_orbitals: &Array2<f64>,
        alpha_occupied: usize,
        beta_orbitals: &Array2<f64>,
        beta_occupied: usize,
    ) -> Result<SpinXcIntegrationResult> {
        let orbitals = [
            (alpha_orbitals, alpha_occupied),
            (beta_orbitals, beta_occupied),
        ];
        for (coefficients, occupied) in orbitals {
            if coefficients.nrows() != self.number_of_aos()
                || occupied > coefficients.ncols()
                || coefficients.iter().any(|v| !v.is_finite())
            {
                bail!("UKS GGA occupied coefficients do not match the prepared AO basis");
            }
        }
        self.integrate_unrestricted_internal(alpha_density, beta_density, Some(orbitals))
    }

    fn integrate_unrestricted_internal(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        orbitals: Option<[(&Array2<f64>, usize); 2]>,
    ) -> Result<SpinXcIntegrationResult> {
        let total_start = Instant::now();
        let number_of_aos = self.number_of_aos();
        for (label, density) in [("alpha", alpha_density), ("beta", beta_density)] {
            if density.dim() != (number_of_aos, number_of_aos) {
                bail!("DFT GGA {label} density dimension does not match the prepared AO basis");
            }
            if density.iter().any(|value| !value.is_finite()) {
                bail!("DFT GGA {label} density contains a non-finite value");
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
                        orbitals,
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
                            ScreenedAoBatch::evaluate(
                                &self.basis,
                                self.grid.batch(start..end),
                                AO_SCREENING_THRESHOLD,
                            )
                        })
                        .collect::<Vec<_>>();
                    result.timings.ao_evaluation_seconds += ao_start.elapsed().as_secs_f64();
                    self.integrate_unrestricted_wave(
                        alpha_density,
                        beta_density,
                        orbitals,
                        wave.iter().copied().zip(ao_blocks.iter()),
                        &mut result,
                    )?;
                }
            }
        }
        complete_gga_xc_matrix(&mut result.alpha_xc_matrix);
        complete_gga_xc_matrix(&mut result.beta_xc_matrix);
        result.timings.total_seconds = total_start.elapsed().as_secs_f64();
        Ok(result)
    }

    /// Consume density, functional values and matrix scratch on the same
    /// worker. Fixed contiguous groups and an ordered packed-triangle merge
    /// avoid a large cross-core matrix-partial array without atomics.
    fn integrate_unrestricted_wave<'a, I>(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        orbitals: Option<[(&Array2<f64>, usize); 2]>,
        ranges_and_ao: I,
        result: &mut SpinXcIntegrationResult,
    ) -> Result<()>
    where
        I: Iterator<Item = ((usize, usize), &'a ScreenedAoBatch)> + Clone,
    {
        let start = Instant::now();
        let profile = std::env::var_os("BEHEMOTH_PROFILE_GGA_XC").is_some();
        let batches = ranges_and_ao.collect::<Vec<_>>();
        let nao = self.number_of_aos();
        let costs = batches
            .iter()
            .map(|((start, end), ao)| {
                let n = ao.retained_ao_count() as u64;
                (end - start) as u64 * (n * n + 1)
            })
            .collect::<Vec<_>>();
        let groups = crate::numeric::parallel::contiguous_cost_balanced_ranges(
            &costs,
            batches.len().div_ceil((2048 / self.batch_size).max(1)),
        );
        let partials = groups
            .par_iter()
            .map(|group| -> Result<_> {
                let packed_len = nao * (nao + 1) / 2;
                let mut matrices = [vec![0.0; packed_len], vec![0.0; packed_len]];
                let mut diagnostics = Vec::with_capacity(group.len());
                let mut times = [0.0; 4];
                for &((first, end), ao) in &batches[group.clone()] {
                    let clock = profile.then(Instant::now);
                    let density = self.evaluate_spin_density_with_orbitals(
                        alpha_density,
                        beta_density,
                        first,
                        end,
                        ao,
                        orbitals,
                    )?;
                    if let Some(t) = clock {
                        times[0] += t.elapsed().as_secs_f64();
                    }
                    let clock = profile.then(Instant::now);
                    let functional = self.evaluate_spin_functional(first, &density)?;
                    if let Some(t) = clock {
                        times[1] += t.elapsed().as_secs_f64();
                    }
                    let clock = profile.then(Instant::now);
                    let weighted = self.weighted_spin_ao(first, ao, &density, &functional)?;
                    if let Some(t) = clock {
                        times[2] += t.elapsed().as_secs_f64();
                    }
                    let clock = profile.then(Instant::now);
                    for (packed, weighted) in
                        matrices.iter_mut().zip([&weighted.alpha, &weighted.beta])
                    {
                        crate::numeric::tensor_contractions::accumulate_screened_symmetric_product(
                            nao,
                            &ao.active,
                            ao.point_count(),
                            ao.values.as_slice().unwrap(),
                            weighted.as_slice().unwrap(),
                            packed,
                        );
                    }
                    diagnostics.push((
                        density.integrated_alpha_electrons,
                        density.integrated_beta_electrons,
                        functional.xc_energy,
                    ));
                    if let Some(t) = clock {
                        times[3] += t.elapsed().as_secs_f64();
                    }
                }
                Ok((matrices, diagnostics, times))
            })
            .collect::<Result<Vec<_>>>()?;
        let reduction_start = profile.then(Instant::now);
        for (_, diagnostics, _) in &partials {
            for &(alpha, beta, energy) in diagnostics {
                result.integrated_alpha_electrons += alpha;
                result.integrated_beta_electrons += beta;
                result.xc_energy += energy;
            }
        }
        for (spin, matrix) in [&mut result.alpha_xc_matrix, &mut result.beta_xc_matrix]
            .into_iter()
            .enumerate()
        {
            matrix
                .as_slice_mut()
                .unwrap()
                .par_chunks_mut(nao)
                .enumerate()
                .for_each(|(row, out)| {
                    let offset = row * (2 * nao + 1 - row) / 2;
                    for (matrices, _, _) in &partials {
                        for (out, value) in out[row..]
                            .iter_mut()
                            .zip(&matrices[spin][offset..offset + nao - row])
                        {
                            *out += value;
                        }
                    }
                });
        }
        if profile {
            for (i, label) in [
                "density",
                "functional",
                "matrix_weights",
                "matrix_product_scatter",
            ]
            .iter()
            .enumerate()
            {
                let seconds: f64 = partials.iter().map(|(_, _, t)| t[i]).sum();
                eprintln!("GGA_XC_WORKER {label} {seconds:.9}");
            }
            eprintln!(
                "GGA_XC_WALL reduction {:.9}",
                reduction_start.unwrap().elapsed().as_secs_f64()
            );
        }
        result.timings.fused_xc_seconds += start.elapsed().as_secs_f64();
        Ok(())
    }

    #[cfg(test)]
    fn integrate_unrestricted_wave_oracle<'a, I>(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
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
                self.evaluate_spin_density(alpha_density, beta_density, start, end, ao)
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
            .map(|(&(start, _), density)| self.evaluate_spin_functional(start, density))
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
            .map(|((&(start, _), ao), (density, functional))| {
                self.evaluate_spin_matrix(start, ao, density, functional)
            })
            .collect::<Result<Vec<_>>>()?;
        // Scatter over disjoint full-matrix row blocks. Each output element is
        // owned by exactly one worker, while that worker still visits batch
        // partials in ascending grid order. This retains deterministic sums
        // without atomics and avoids leaving the unrestricted merge serial.
        let number_of_columns = result.alpha_xc_matrix.ncols();
        let workers = rayon::current_num_threads().max(1);
        let rows_per_chunk = self.number_of_aos().div_ceil(workers).max(1);
        let alpha_matrix = result
            .alpha_xc_matrix
            .as_slice_mut()
            .expect("the alpha XC matrix is contiguous");
        let beta_matrix = result
            .beta_xc_matrix
            .as_slice_mut()
            .expect("the beta XC matrix is contiguous");
        alpha_matrix
            .par_chunks_mut(rows_per_chunk * number_of_columns)
            .zip(beta_matrix.par_chunks_mut(rows_per_chunk * number_of_columns))
            .enumerate()
            .for_each(|(chunk_index, (alpha_block, beta_block))| {
                let first_row = chunk_index * rows_per_chunk;
                let past_last_row = first_row + alpha_block.len() / number_of_columns;
                for (partial, ao) in matrix_partials.iter().zip(ao_blocks.iter()) {
                    for (row, &row_ao) in ao.active.iter().enumerate() {
                        let row_ao = row_ao as usize;
                        if row_ao < first_row {
                            continue;
                        }
                        if row_ao >= past_last_row {
                            break;
                        }
                        let base = (row_ao - first_row) * number_of_columns;
                        for (column, &column_ao) in ao.active.iter().enumerate() {
                            let offset = base + column_ao as usize;
                            alpha_block[offset] += partial.alpha[(row, column)];
                            beta_block[offset] += partial.beta[(row, column)];
                        }
                    }
                }
            });
        result.timings.xc_matrix_seconds += matrix_start.elapsed().as_secs_f64();
        Ok(())
    }

    /// Runs the four grid phases over one wave of concurrent batches whose
    /// AO and gradient values must still be evaluated, and merges their
    /// partials in ascending grid order.
    fn integrate_wave_on_demand(
        &self,
        density: &Array2<f64>,
        orbitals: Option<(&Array2<f64>, usize)>,
        wave: &[(usize, usize)],
        result: &mut XcIntegrationResult,
    ) -> Result<()> {
        let ao_start = Instant::now();
        // Screened identically to the cached path, so the two paths remain
        // interchangeable rather than differing in which basis functions they
        // retain.
        let ao_blocks = wave
            .par_iter()
            .map(|&(start, end)| {
                ScreenedAoBatch::evaluate(
                    &self.basis,
                    self.grid.batch(start..end),
                    AO_SCREENING_THRESHOLD,
                )
            })
            .collect::<Vec<_>>();
        result.timings.ao_evaluation_seconds += ao_start.elapsed().as_secs_f64();

        let ranges_and_ao = wave.iter().copied().zip(ao_blocks.iter());
        self.integrate_wave_fused(density, orbitals, ranges_and_ao, result)
    }

    /// Runs fused density, functional, and matrix evaluation over one wave of
    /// already-cached AO and gradient batches, and merges their partials in
    /// ascending grid order. The AO-evaluation phase is skipped entirely,
    /// which is the entire point of retaining the cache.
    fn integrate_wave_cached(
        &self,
        density: &Array2<f64>,
        orbitals: Option<(&Array2<f64>, usize)>,
        wave: &[CachedAoGradientBatch],
        result: &mut XcIntegrationResult,
    ) -> Result<()> {
        let ranges_and_ao = wave
            .iter()
            .map(|batch| ((batch.start, batch.end), &batch.values));
        self.integrate_wave_fused(density, orbitals, ranges_and_ao, result)
    }

    /// Fused density, functional, and matrix evaluation for one wave, given an
    /// iterator that already pairs each batch's grid range with its AO and
    /// gradient values (freshly computed or retained from the cache).
    fn integrate_wave_fused<'a, I>(
        &self,
        density: &Array2<f64>,
        orbitals: Option<(&Array2<f64>, usize)>,
        ranges_and_ao: I,
        result: &mut XcIntegrationResult,
    ) -> Result<()>
    where
        I: Iterator<Item = ((usize, usize), &'a ScreenedAoBatch)> + Clone,
    {
        let fused_start = Instant::now();
        let profile_enabled = std::env::var_os("BEHEMOTH_PROFILE_GGA_XC").is_some();
        let ranges = ranges_and_ao
            .clone()
            .map(|(range, _)| range)
            .collect::<Vec<_>>();
        let ao_blocks = ranges_and_ao.map(|(_, ao)| ao).collect::<Vec<_>>();

        // Accumulate contiguous groups with balanced estimated matrix work. Each small
        // screened matrix is consumed on the worker that produced it instead
        // of being retained for a cross-core sparse scatter. Fixed groups and
        // an ordered merge keep the result independent of Rayon scheduling.
        let batches_per_partial = (2048 / self.batch_size).max(1);
        let number_of_aos = self.number_of_aos();
        let costs: Vec<_> = ao_blocks
            .iter()
            .map(|ao| {
                let n = ao.retained_ao_count() as u64;
                let density_rank = orbitals.map_or(n, |(_, occupied)| {
                    if occupied > 0 && occupied <= n as usize / 3 {
                        2 * occupied as u64
                    } else {
                        n
                    }
                });
                ao.point_count() as u64 * (n * n + n * density_rank + 1)
            })
            .collect();
        let groups = crate::numeric::parallel::contiguous_cost_balanced_ranges(
            &costs,
            ranges.len().div_ceil(batches_per_partial),
        );
        let partials = groups
            .par_iter()
            .map(|group| -> Result<_> {
                let ranges = &ranges[group.clone()];
                let aos = &ao_blocks[group.clone()];
                // Store one triangle of each symmetric batch contribution.
                // This halves the grouped accumulators and their merge traffic.
                let mut matrix = vec![0.0; number_of_aos * (number_of_aos + 1) / 2];
                let mut diagnostics = Vec::with_capacity(ranges.len());
                let mut worker_seconds = [0.0; 8];
                let (coarse_seconds, detailed_seconds) = worker_seconds.split_at_mut(4);
                let mut profile_clock = profile_enabled.then(Instant::now);
                let mut record_stage = |stage: usize| {
                    if let Some(clock) = profile_clock.as_mut() {
                        let now = Instant::now();
                        coarse_seconds[stage] += now.duration_since(*clock).as_secs_f64();
                        *clock = now;
                    }
                };
                let mut work = GridWork::default();
                for (&(start, end), ao) in ranges.iter().zip(aos) {
                    let rho = self.evaluate_density_with_orbitals(
                        density,
                        start,
                        end,
                        ao,
                        orbitals,
                        &mut work,
                        profile_enabled.then_some(&mut detailed_seconds[..2]),
                    )?;
                    record_stage(0);
                    let functional = self.evaluate_functional(start, &rho)?;
                    record_stage(1);
                    self.evaluate_matrix(
                        start,
                        ao,
                        &rho,
                        &functional,
                        &mut matrix,
                        &mut work,
                        profile_enabled.then_some(&mut detailed_seconds[2..]),
                    )?;
                    record_stage(2);
                    diagnostics.push((rho.integrated_electron_count, functional.xc_energy));
                    record_stage(3);
                }
                Ok((diagnostics, matrix, worker_seconds))
            })
            .collect::<Result<Vec<_>>>()?;
        let reduction_start = profile_enabled.then(Instant::now);
        if profile_enabled {
            for (stage, label) in [
                "density",
                "functional",
                "matrix",
                "scatter",
                "density_contract",
                "density_reduce",
                "matrix_weights",
                "matrix_product_scatter",
            ]
            .iter()
            .enumerate()
            {
                let seconds: f64 = partials.iter().map(|(_, _, times)| times[stage]).sum();
                eprintln!("GGA_XC_WORKER {label} {seconds:.9}");
            }
        }
        for (diagnostics, _, _) in &partials {
            for (electrons, energy) in diagnostics {
                result.integrated_electron_count += electrons;
                result.xc_energy += energy;
            }
        }
        // Only contiguous packed-row additions cross workers, in ascending
        // group order. Output rows are disjoint and need no atomic additions.
        let flat_matrix = result
            .xc_matrix
            .as_slice_mut()
            .expect("the XC matrix is contiguous");
        flat_matrix
            .par_chunks_mut(number_of_aos)
            .enumerate()
            .for_each(|(row, block)| {
                let offset = row * (2 * number_of_aos + 1 - row) / 2;
                let end = offset + number_of_aos - row;
                for (_, partial, _) in &partials {
                    for (out, &value) in block[row..].iter_mut().zip(&partial[offset..end]) {
                        *out += value;
                    }
                }
            });
        drop(partials);
        if let Some(start) = reduction_start {
            eprintln!("GGA_XC_WALL reduction {:.9}", start.elapsed().as_secs_f64());
        }
        result.timings.fused_xc_seconds += fused_start.elapsed().as_secs_f64();
        Ok(())
    }

    pub(super) fn evaluate_spin_density(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<SpinDensityBatch> {
        self.evaluate_spin_density_with_orbitals(alpha_density, beta_density, start, end, ao, None)
    }

    fn evaluate_spin_density_with_orbitals(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
        orbitals: Option<[(&Array2<f64>, usize); 2]>,
    ) -> Result<SpinDensityBatch> {
        let point_count = end - start;
        if ao.retained_ao_count() == 0 {
            return Ok(SpinDensityBatch {
                rho_alpha: vec![0.0; point_count],
                rho_beta: vec![0.0; point_count],
                gradient_alpha: std::array::from_fn(|_| vec![0.0; point_count]),
                gradient_beta: std::array::from_fn(|_| vec![0.0; point_count]),
                sigma_aa: vec![0.0; point_count],
                sigma_ab: vec![0.0; point_count],
                sigma_bb: vec![0.0; point_count],
                integrated_alpha_electrons: 0.0,
                integrated_beta_electrons: 0.0,
            });
        }
        let (mut rho_alpha, mut gradient_alpha) =
            contract_screened_spin_density(alpha_density, ao, orbitals.map(|o| o[0]))?;
        let (mut rho_beta, mut gradient_beta) =
            contract_screened_spin_density(beta_density, ao, orbitals.map(|o| o[1]))?;
        let mut sigma_aa = vec![0.0; point_count];
        let mut sigma_ab = vec![0.0; point_count];
        let mut sigma_bb = vec![0.0; point_count];
        let mut integrated_alpha_electrons = 0.0;
        let mut integrated_beta_electrons = 0.0;
        for point in 0..point_count {
            for (label, density) in [
                ("alpha", &mut rho_alpha[point]),
                ("beta", &mut rho_beta[point]),
            ] {
                if *density < -1.0e-10 || !density.is_finite() {
                    bail!(
                        "DFT GGA {label} density is invalid at point {}: {:.8e}",
                        start + point,
                        *density
                    );
                }
                *density = density.max(0.0);
            }
            for axis in 0..3 {
                gradient_alpha[axis][point] *= 2.0;
                gradient_beta[axis][point] *= 2.0;
            }
            sigma_aa[point] = (0..3)
                .map(|axis| gradient_alpha[axis][point].powi(2))
                .sum::<f64>();
            sigma_ab[point] = (0..3)
                .map(|axis| gradient_alpha[axis][point] * gradient_beta[axis][point])
                .sum::<f64>();
            sigma_bb[point] = (0..3)
                .map(|axis| gradient_beta[axis][point].powi(2))
                .sum::<f64>();
            if !sigma_aa[point].is_finite()
                || !sigma_ab[point].is_finite()
                || !sigma_bb[point].is_finite()
            {
                bail!(
                    "DFT GGA spin-density gradient is non-finite at point {}",
                    start + point
                );
            }
            let weight = self.grid.weights()[start + point];
            integrated_alpha_electrons += weight * rho_alpha[point];
            integrated_beta_electrons += weight * rho_beta[point];
        }
        Ok(SpinDensityBatch {
            rho_alpha,
            rho_beta,
            gradient_alpha,
            gradient_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            integrated_alpha_electrons,
            integrated_beta_electrons,
        })
    }

    fn evaluate_spin_functional(
        &self,
        start: usize,
        batch: &SpinDensityBatch,
    ) -> Result<FunctionalBatch> {
        let mut values = vec![GgaOutput::default(); batch.rho_alpha.len()];
        self.functional.evaluate_batch(
            &batch.rho_alpha,
            &batch.rho_beta,
            &batch.sigma_aa,
            &batch.sigma_ab,
            &batch.sigma_bb,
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
            {
                bail!(
                    "DFT GGA functional returned a non-finite spin-resolved value at point {}",
                    start + point
                );
            }
            xc_energy += self.grid.weights()[start + point] * value.energy_density;
        }
        Ok(FunctionalBatch { values, xc_energy })
    }

    #[cfg(test)]
    fn evaluate_spin_matrix(
        &self,
        start: usize,
        ao: &ScreenedAoBatch,
        density: &SpinDensityBatch,
        functional: &FunctionalBatch,
    ) -> Result<SpinMatrixPartial> {
        let weighted = self.weighted_spin_ao(start, ao, density, functional)?;
        let linalg = LinAlg::new(Backend::Auto)?;
        Ok(SpinMatrixPartial {
            alpha: linalg.matmul_transpose_right_views(ao.values.view(), weighted.alpha.view()),
            beta: linalg.matmul_transpose_right_views(ao.values.view(), weighted.beta.view()),
        })
    }

    fn weighted_spin_ao(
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
                alpha: Array2::zeros((0, point_count)),
                beta: Array2::zeros((0, point_count)),
            });
        }
        let mut alpha_value_weight = vec![0.0; point_count];
        let mut beta_value_weight = vec![0.0; point_count];
        let mut alpha_axis_weight: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        let mut beta_axis_weight: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; point_count]);
        for point in 0..point_count {
            let weight = self.grid.weights()[start + point];
            let value = functional.values[point];
            alpha_value_weight[point] = 0.5 * weight * value.potential_alpha;
            beta_value_weight[point] = 0.5 * weight * value.potential_beta;
            for axis in 0..3 {
                alpha_axis_weight[axis][point] = weight
                    * (2.0 * value.potential_sigma_aa * density.gradient_alpha[axis][point]
                        + value.potential_sigma_ab * density.gradient_beta[axis][point]);
                beta_axis_weight[axis][point] = weight
                    * (2.0 * value.potential_sigma_bb * density.gradient_beta[axis][point]
                        + value.potential_sigma_ab * density.gradient_alpha[axis][point]);
            }
        }

        // AO blocks are row-major `(active AO, point)`. Keep `point` as the
        // inner loop so all AO inputs and weighted outputs are contiguous
        // scans. The previous point-outer ordering advanced by one 512-point
        // row -- exactly 4096 bytes for the preferred batch size -- on every
        // AO iteration, causing excessive cache/TLB traffic.
        let mut weighted_alpha = Array2::<f64>::zeros((retained, point_count));
        let mut weighted_beta = Array2::<f64>::zeros((retained, point_count));
        {
            let ao_values = ao
                .values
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
            let weighted_alpha_flat = weighted_alpha
                .as_slice_mut()
                .expect("the weighted alpha AO block is contiguous");
            let weighted_beta_flat = weighted_beta
                .as_slice_mut()
                .expect("the weighted beta AO block is contiguous");
            for ao_index in 0..retained {
                let row = ao_index * point_count;
                let values_row = &ao_values[row..row + point_count];
                let gradient_x_row = &gradient_x[row..row + point_count];
                let gradient_y_row = &gradient_y[row..row + point_count];
                let gradient_z_row = &gradient_z[row..row + point_count];
                let alpha_row = &mut weighted_alpha_flat[row..row + point_count];
                let beta_row = &mut weighted_beta_flat[row..row + point_count];
                for point in 0..point_count {
                    alpha_row[point] = alpha_value_weight[point] * values_row[point]
                        + alpha_axis_weight[0][point] * gradient_x_row[point]
                        + alpha_axis_weight[1][point] * gradient_y_row[point]
                        + alpha_axis_weight[2][point] * gradient_z_row[point];
                    beta_row[point] = beta_value_weight[point] * values_row[point]
                        + beta_axis_weight[0][point] * gradient_x_row[point]
                        + beta_axis_weight[1][point] * gradient_y_row[point]
                        + beta_axis_weight[2][point] * gradient_z_row[point];
                }
            }
        }
        Ok(SpinMatrixPartial {
            alpha: weighted_alpha,
            beta: weighted_beta,
        })
    }

    /// Forms rho, its gradient, and sigma for one batch.
    pub(super) fn evaluate_density(
        &self,
        density: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<DensityBatch> {
        self.evaluate_density_with_orbitals(
            density,
            start,
            end,
            ao,
            None,
            &mut GridWork::default(),
            None,
        )
    }

    /// Evaluate rho, grad rho and sigma from the same contraction. The
    /// optional occupied coefficients must generate the supplied density.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_density_with_orbitals(
        &self,
        density: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
        orbitals: Option<(&Array2<f64>, usize)>,
        work: &mut GridWork,
        mut profile_seconds: Option<&mut [f64]>,
    ) -> Result<DensityBatch> {
        let profile_start = profile_seconds.as_ref().map(|_| Instant::now());
        let point_count = end - start;
        let retained = ao.retained_ao_count();

        // A batch far from every nucleus retains no basis function at all, so
        // its density and gradient are identically zero and no product is
        // needed. Returning early is what makes screening pay off most in the
        // diffuse outer regions of the grid, which hold a large share of the
        // points.
        if retained == 0 {
            return Ok(DensityBatch {
                rho: vec![0.0; point_count],
                gradient: [
                    vec![0.0; point_count],
                    vec![0.0; point_count],
                    vec![0.0; point_count],
                ],
                sigma: vec![0.0; point_count],
                integrated_electron_count: 0.0,
            });
        }

        let contracted = work.project(density, ao, orbitals, 2.);
        let contraction_seconds = profile_start.map_or(0.0, |start| start.elapsed().as_secs_f64());
        if let Some(seconds) = profile_seconds.as_deref_mut() {
            seconds[0] += contraction_seconds;
        }

        let (mut rho, mut gradient) = density_reduction(ao, contracted);
        let mut sigma = vec![0.0; point_count];
        let mut integrated_electron_count = 0.0;
        for point in 0..point_count {
            let mut point_gradient = [0.0; 3];
            // The factor of two accounts for both symmetric contractions
            // 'nabla phi_m . P . phi_n' and 'phi_m . P . nabla phi_n', which
            // are equal because the density matrix is symmetric.
            for axis in 0..3 {
                point_gradient[axis] = 2.0 * gradient[axis][point];
                gradient[axis][point] = point_gradient[axis];
            }
            let density_value = rho[point];
            let sigma_value = point_gradient[0] * point_gradient[0]
                + point_gradient[1] * point_gradient[1]
                + point_gradient[2] * point_gradient[2];

            if density_value < -1.0e-10 || !density_value.is_finite() || !sigma_value.is_finite() {
                bail!(
                    "DFT GGA grid density or gradient is invalid at point {}: rho={density_value:.8e}",
                    start + point
                );
            }
            rho[point] = density_value.max(0.0);
            sigma[point] = sigma_value.max(0.0);
            integrated_electron_count += self.grid.weights()[start + point] * rho[point];
        }

        if let (Some(start), Some(seconds)) = (profile_start, profile_seconds) {
            seconds[1] += start.elapsed().as_secs_f64() - contraction_seconds;
        }
        Ok(DensityBatch {
            rho,
            gradient,
            sigma,
            integrated_electron_count,
        })
    }

    /// Evaluates the functional and its energy partial for one batch.
    fn evaluate_functional(&self, start: usize, batch: &DensityBatch) -> Result<FunctionalBatch> {
        let point_count = batch.rho.len();
        let mut values = vec![GgaOutput::default(); point_count];
        self.functional
            .evaluate_restricted_batch(&batch.rho, &batch.sigma, &mut values);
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
        for point in 0..point_count {
            let value = values[point];
            if !value.energy_density.is_finite()
                || !value.potential_alpha.is_finite()
                || !value.potential_sigma_aa.is_finite()
            {
                bail!(
                    "DFT GGA functional returned a non-finite value at point {}",
                    start + point
                );
            }
            xc_energy += self.grid.weights()[start + point] * value.energy_density;
        }
        Ok(FunctionalBatch { values, xc_energy })
    }

    /// Accumulates this batch directly into the packed symmetric XC matrix.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_matrix(
        &self,
        start: usize,
        ao: &ScreenedAoBatch,
        density_batch: &DensityBatch,
        functional_batch: &FunctionalBatch,
        matrix: &mut [f64],
        work: &mut GridWork,
        mut profile_seconds: Option<&mut [f64]>,
    ) -> Result<()> {
        let profile_start = profile_seconds.as_ref().map(|_| Instant::now());
        let point_count = density_batch.rho.len();
        let retained = ao.retained_ao_count();
        // No retained function means no contribution to V_xc from this batch.
        if retained == 0 {
            return Ok(());
        }

        // wv_value = (1/2) w vrho, following the same convention as the LDA
        // integrator: 'mat + mat^T' restores the missing factor of two, and
        // wv_gradient = 2 w vsigma weights the density-gradient contraction,
        // matching the restricted GGA identity dE_xc = w vrho drho
        // + 2 w vsigma (grad rho . grad drho) established in `GgaOutput`.
        // The per-point weights depend only on `point`, so they are computed
        // once here rather than being recomputed on every one of the
        // `number_of_aos` inner-loop iterations below.
        // The gradient weight always appears multiplied by a component of the
        // density gradient, and neither factor depends on the basis function,
        // so the product is formed once per point here instead of once per
        // basis function and point in the loop below.
        let mut value_weight = vec![0.0; point_count];
        let mut axis_weight_x = vec![0.0; point_count];
        let mut axis_weight_y = vec![0.0; point_count];
        let mut axis_weight_z = vec![0.0; point_count];
        for point in 0..point_count {
            let weight = self.grid.weights()[start + point];
            let value = functional_batch.values[point];
            value_weight[point] = 0.5 * weight * value.restricted_potential();
            let gradient_weight = 2.0 * weight * value.restricted_sigma_potential();
            axis_weight_x[point] = gradient_weight * density_batch.gradient[0][point];
            axis_weight_y[point] = gradient_weight * density_batch.gradient[1][point];
            axis_weight_z[point] = gradient_weight * density_batch.gradient[2][point];
        }

        work.weight(
            ao,
            &value_weight,
            [&axis_weight_x, &axis_weight_y, &axis_weight_z],
        );
        let weight_seconds = profile_start.map_or(0.0, |start| start.elapsed().as_secs_f64());
        if let Some(seconds) = profile_seconds.as_deref_mut() {
            seconds[0] += weight_seconds;
        }
        work.scatter(ao, self.number_of_aos(), matrix);
        if let (Some(start), Some(seconds)) = (profile_start, profile_seconds) {
            seconds[1] += start.elapsed().as_secs_f64() - weight_seconds;
        }
        Ok(())
    }
}

impl<F: GgaKernelFunctional> PreparedGgaXcIntegrator<F> {
    /// Precomputes every ground-state quantity that is invariant across a
    /// matrix-free restricted TDDFT/TDA Davidson solve.
    pub fn prepare_restricted_kernel_action(
        &self,
        density: &Array2<f64>,
    ) -> Result<PreparedRestrictedGgaKernelAction<'_, F>> {
        let nao = self.number_of_aos();
        if density.dim() != (nao, nao) || density.iter().any(|value| !value.is_finite()) {
            bail!("DFT GGA response density does not match the prepared AO basis");
        }
        let prepare_batch = |start: usize, end: usize, ao: &ScreenedAoBatch| {
            let ground = self.evaluate_density(density, start, end, ao)?;
            let mut values = vec![GgaOutput::default(); ground.rho.len()];
            self.functional
                .evaluate_restricted_batch(&ground.rho, &ground.sigma, &mut values);
            let mut kernels = vec![RestrictedGgaKernelOutput::default(); ground.rho.len()];
            self.functional.evaluate_restricted_kernel_batch(
                &ground.rho,
                &ground.sigma,
                &mut kernels,
            )?;
            Ok::<_, anyhow::Error>(RestrictedResponseGroundBatch {
                start,
                end,
                ground,
                values,
                kernels,
            })
        };
        // Preparing the fixed density and f_xc is independent across
        // batches. Retain the memory limit and indexed collection order.
        let _guard = SingleThreadedBlas::acquire();
        let mut batches = Vec::new();
        let count = self.grid.len().div_ceil(self.batch_size);
        for first in (0..count).step_by(self.batches_per_wave) {
            let last = (first + self.batches_per_wave).min(count);
            let wave = (first..last)
                .into_par_iter()
                .map(|i| match &self.ao_storage {
                    AoStorage::Cached(cached) => {
                        let b = &cached[i];
                        prepare_batch(b.start, b.end, &b.values)
                    }
                    AoStorage::OnDemand => {
                        let start = i * self.batch_size;
                        let end = (start + self.batch_size).min(self.grid.len());
                        let ao = ScreenedAoBatch::from_complete(
                            &self
                                .basis
                                .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                            AO_SCREENING_THRESHOLD,
                        );
                        prepare_batch(start, end, &ao)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            batches.extend(wave);
        }
        Ok(PreparedRestrictedGgaKernelAction {
            integrator: self,
            batches,
        })
    }

    /// Precomputes every ground-state quantity that is invariant across a
    /// polarized matrix-free response solve.
    pub fn prepare_unrestricted_kernel_action(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
    ) -> Result<PreparedUnrestrictedGgaKernelAction<'_, F>> {
        let nao = self.number_of_aos();
        for matrix in [alpha_density, beta_density] {
            if matrix.dim() != (nao, nao) || matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT GGA response density does not match the prepared AO basis");
            }
        }
        let prepare_batch = |start: usize, end: usize, ao: &ScreenedAoBatch| {
            let ground =
                self.evaluate_spin_density(alpha_density, beta_density, start, end, ao)?;
            let point_count = ground.rho_alpha.len();
            let mut values = vec![GgaOutput::default(); point_count];
            self.functional.evaluate_batch(
                &ground.rho_alpha,
                &ground.rho_beta,
                &ground.sigma_aa,
                &ground.sigma_ab,
                &ground.sigma_bb,
                &mut values,
            );
            let mut kernels = vec![SpinGgaKernelOutput::default(); point_count];
            self.functional.evaluate_spin_kernel_batch(
                &ground.rho_alpha,
                &ground.rho_beta,
                &ground.sigma_aa,
                &ground.sigma_ab,
                &ground.sigma_bb,
                &mut kernels,
            )?;
            Ok::<_, anyhow::Error>(UnrestrictedResponseGroundBatch {
                start,
                end,
                ground,
                values,
                kernels,
            })
        };
        let mut batches = Vec::new();
        match &self.ao_storage {
            AoStorage::Cached(cached) => {
                batches.reserve(cached.len());
                for batch in cached {
                    batches.push(prepare_batch(batch.start, batch.end, &batch.values)?);
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao = ScreenedAoBatch::from_complete(
                        &self
                            .basis
                            .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                        AO_SCREENING_THRESHOLD,
                    );
                    batches.push(prepare_batch(start, end, &ao)?);
                }
            }
        }
        Ok(PreparedUnrestrictedGgaKernelAction {
            integrator: self,
            batches,
        })
    }

    /// Applies the complete polarized GGA kernel to independent alpha and beta
    /// AO-density directions.
    ///
    /// This transparent AO path is retained as a correctness oracle for the
    /// faster occupied-virtual contraction and as a direct check against
    /// central differences of [`Self::integrate_unrestricted`].
    pub fn apply_unrestricted_kernel(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let number_of_aos = self.number_of_aos();
        for (label, matrix) in [
            ("alpha ground-state density", alpha_density),
            ("beta ground-state density", beta_density),
            ("alpha density direction", alpha_direction),
            ("beta density direction", beta_direction),
        ] {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!("DFT GGA {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT GGA {label} contains a non-finite value");
            }
            for row in 0..number_of_aos {
                for column in 0..row {
                    if (matrix[(row, column)] - matrix[(column, row)]).abs() > 1.0e-10 {
                        bail!("DFT GGA {label} must be symmetric");
                    }
                }
            }
        }

        let _blas_guard = SingleThreadedBlas::acquire();
        let mut alpha_response = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        let mut beta_response = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    let partial = self.apply_unrestricted_kernel_batch(
                        alpha_density,
                        beta_density,
                        alpha_direction,
                        beta_direction,
                        batch.start,
                        batch.end,
                        &batch.values,
                    )?;
                    scatter_screened_matrix(
                        &mut alpha_response,
                        &partial.alpha,
                        &batch.values.active,
                    );
                    scatter_screened_matrix(
                        &mut beta_response,
                        &partial.beta,
                        &batch.values.active,
                    );
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao = ScreenedAoBatch::from_complete(
                        &self
                            .basis
                            .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                        AO_SCREENING_THRESHOLD,
                    );
                    let partial = self.apply_unrestricted_kernel_batch(
                        alpha_density,
                        beta_density,
                        alpha_direction,
                        beta_direction,
                        start,
                        end,
                        &ao,
                    )?;
                    scatter_screened_matrix(&mut alpha_response, &partial.alpha, &ao.active);
                    scatter_screened_matrix(&mut beta_response, &partial.beta, &ao.active);
                }
            }
        }
        complete_gga_xc_matrix(&mut alpha_response);
        complete_gga_xc_matrix(&mut beta_response);
        Ok((alpha_response, beta_response))
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_unrestricted_kernel_batch(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<SpinMatrixPartial> {
        if ao.retained_ao_count() == 0 {
            return Ok(SpinMatrixPartial {
                alpha: Array2::zeros((0, 0)),
                beta: Array2::zeros((0, 0)),
            });
        }
        let ground = self.evaluate_spin_density(alpha_density, beta_density, start, end, ao)?;
        let point_count = ground.rho_alpha.len();
        let mut values = vec![GgaOutput::default(); point_count];
        self.functional.evaluate_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &mut values,
        );
        let mut kernels = vec![SpinGgaKernelOutput::default(); point_count];
        self.functional.evaluate_spin_kernel_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &mut kernels,
        )?;
        self.unrestricted_kernel_contraction(
            &ground,
            &values,
            &kernels,
            alpha_direction,
            beta_direction,
            start,
            ao,
        )
    }

    /// The direction-dependent half of the polarized kernel.
    ///
    /// Split out so the prepared action can reuse it: everything above --
    /// the spin density, the functional and its second derivatives -- is fixed
    /// by the ground state and needs evaluating once per solve, not once per
    /// trial vector.
    fn unrestricted_kernel_contraction(
        &self,
        ground: &SpinDensityBatch,
        values: &[GgaOutput],
        kernels: &[SpinGgaKernelOutput],
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
        start: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<SpinMatrixPartial> {
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(SpinMatrixPartial {
                alpha: Array2::zeros((0, 0)),
                beta: Array2::zeros((0, 0)),
            });
        }
        let alpha_delta = contract_screened_density_direction(alpha_direction, ao)?;
        let beta_delta = contract_screened_density_direction(beta_direction, ao)?;
        let point_count = ground.rho_alpha.len();
        let mut alpha_value_weight = vec![0.0; point_count];
        let mut beta_value_weight = vec![0.0; point_count];
        let mut alpha_axis_weight = std::array::from_fn::<_, 3, _>(|_| vec![0.0; point_count]);
        let mut beta_axis_weight = std::array::from_fn::<_, 3, _>(|_| vec![0.0; point_count]);
        for point in 0..point_count {
            let mut delta_sigma = [0.0; 3];
            for axis in 0..3 {
                delta_sigma[0] +=
                    2.0 * ground.gradient_alpha[axis][point] * alpha_delta.gradient[axis][point];
                delta_sigma[1] += alpha_delta.gradient[axis][point]
                    * ground.gradient_beta[axis][point]
                    + ground.gradient_alpha[axis][point] * beta_delta.gradient[axis][point];
                delta_sigma[2] +=
                    2.0 * ground.gradient_beta[axis][point] * beta_delta.gradient[axis][point];
            }
            let delta_rho = [alpha_delta.rho[point], beta_delta.rho[point]];
            let kernel = kernels[point];
            let delta_vrho = std::array::from_fn::<_, 2, _>(|spin| {
                (0..2)
                    .map(|other| kernel.density_density[spin][other] * delta_rho[other])
                    .sum::<f64>()
                    + (0..3)
                        .map(|sigma| kernel.density_sigma[spin][sigma] * delta_sigma[sigma])
                        .sum::<f64>()
            });
            let delta_vsigma = std::array::from_fn::<_, 3, _>(|sigma| {
                (0..2)
                    .map(|spin| kernel.density_sigma[spin][sigma] * delta_rho[spin])
                    .sum::<f64>()
                    + (0..3)
                        .map(|other| kernel.sigma_sigma[sigma][other] * delta_sigma[other])
                        .sum::<f64>()
            });
            let value = values[point];
            let weight = self.grid.weights()[start + point];
            alpha_value_weight[point] = 0.5 * weight * delta_vrho[0];
            beta_value_weight[point] = 0.5 * weight * delta_vrho[1];
            for axis in 0..3 {
                alpha_axis_weight[axis][point] = weight
                    * (2.0 * delta_vsigma[0] * ground.gradient_alpha[axis][point]
                        + 2.0 * value.potential_sigma_aa * alpha_delta.gradient[axis][point]
                        + delta_vsigma[1] * ground.gradient_beta[axis][point]
                        + value.potential_sigma_ab * beta_delta.gradient[axis][point]);
                beta_axis_weight[axis][point] = weight
                    * (2.0 * delta_vsigma[2] * ground.gradient_beta[axis][point]
                        + 2.0 * value.potential_sigma_bb * beta_delta.gradient[axis][point]
                        + delta_vsigma[1] * ground.gradient_alpha[axis][point]
                        + value.potential_sigma_ab * alpha_delta.gradient[axis][point]);
            }
        }
        let weighted_matrix = |value_weight: &[f64], axis_weight: &[Vec<f64>; 3]| {
            let mut weighted = Array2::<f64>::zeros((retained, point_count));
            for ao_index in 0..retained {
                for point in 0..point_count {
                    weighted[(ao_index, point)] = value_weight[point]
                        * ao.values[(ao_index, point)]
                        + (0..3)
                            .map(|axis| {
                                axis_weight[axis][point] * ao.gradient[axis][(ao_index, point)]
                            })
                            .sum::<f64>();
                }
            }
            weighted
        };
        let alpha_weighted = weighted_matrix(&alpha_value_weight, &alpha_axis_weight);
        let beta_weighted = weighted_matrix(&beta_value_weight, &beta_axis_weight);
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for unrestricted GGA kernel")?;
        Ok(SpinMatrixPartial {
            alpha: linalg.matmul_transpose_right_views(ao.values.view(), alpha_weighted.view()),
            beta: linalg.matmul_transpose_right_views(ao.values.view(), beta_weighted.view()),
        })
        }


    /// Applies the complete restricted GGA kernel to an AO-density direction.
    ///
    /// For `sigma=grad(rho).grad(rho)`, the variation includes all three
    /// second derivatives `f_rhorho`, `f_rhosigma`, and `f_sigmasigma`, plus
    /// the first-derivative term `v_sigma grad(delta_rho)`. The returned AO
    /// matrix is therefore the analytical directional derivative of the
    /// ground-state GGA potential matrix, suitable for direct comparison with
    /// `[Vxc(P+h dP)-Vxc(P-h dP)]/(2h)`.
    pub fn apply_restricted_kernel(
        &self,
        density: &Array2<f64>,
        density_direction: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        let number_of_aos = self.number_of_aos();
        for (label, matrix) in [
            ("ground-state density", density),
            ("density direction", density_direction),
        ] {
            if matrix.dim() != (number_of_aos, number_of_aos) {
                bail!("DFT GGA {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT GGA {label} contains a non-finite value");
            }
            for row in 0..number_of_aos {
                for column in 0..row {
                    if (matrix[(row, column)] - matrix[(column, row)]).abs() > 1.0e-10 {
                        bail!("DFT GGA {label} must be symmetric");
                    }
                }
            }
        }

        let _blas_guard = SingleThreadedBlas::acquire();
        let mut response = Array2::<f64>::zeros((number_of_aos, number_of_aos));
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    let partial = self.apply_restricted_kernel_batch(
                        density,
                        density_direction,
                        batch.start,
                        batch.end,
                        &batch.values,
                    )?;
                    scatter_screened_matrix(&mut response, &partial, &batch.values.active);
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao = ScreenedAoBatch::from_complete(
                        &self
                            .basis
                            .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                        AO_SCREENING_THRESHOLD,
                    );
                    let partial = self.apply_restricted_kernel_batch(
                        density,
                        density_direction,
                        start,
                        end,
                        &ao,
                    )?;
                    scatter_screened_matrix(&mut response, &partial, &ao.active);
                }
            }
        }
        complete_gga_xc_matrix(&mut response);
        Ok(response)
    }

    /// Builds the closed-shell occupied-virtual GGA kernel in one grid pass.
    ///
    /// Let `q_ia = phi_i phi_a`, `h_ia = grad(q_ia)`, and
    /// `g = grad(rho)`. For a restricted symmetric transition-density
    /// direction, the exact semilocal singlet kernel is
    ///
    /// ```text
    /// K_IJ = integral w [
    ///   2 f_rr q_I q_J
    /// + 4 f_rs {q_I (g.h_J) + (g.h_I) q_J}
    /// + 8 f_ss (g.h_I) (g.h_J)
    /// + 4 v_s h_I.h_J ].
    /// ```
    ///
    /// The four terms are accumulated with BLAS matrix products. This is the
    /// production path; [`Self::build_closed_shell_ov_kernel_matrix_oracle`]
    /// deliberately retains the much slower AO-direction construction for
    /// independent regression tests of this contraction.
    pub fn build_closed_shell_ov_kernel_matrix(
        &self,
        density: &Array2<f64>,
        occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        virtual_coefficients: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>> {
        let number_of_aos = self.number_of_aos();
        if density.dim() != (number_of_aos, number_of_aos) {
            bail!("DFT GGA density dimension does not match the prepared AO basis");
        }
        if occupied_coefficients.nrows() != number_of_aos
            || virtual_coefficients.nrows() != number_of_aos
            || occupied_coefficients.ncols() == 0
            || virtual_coefficients.ncols() == 0
        {
            bail!("DFT GGA occupied-virtual coefficients do not match the prepared AO basis");
        }
        if density
            .iter()
            .chain(occupied_coefficients.iter())
            .chain(virtual_coefficients.iter())
            .any(|value| !value.is_finite())
        {
            bail!("DFT GGA response inputs contain a non-finite value");
        }
        for row in 0..number_of_aos {
            for column in 0..row {
                if (density[(row, column)] - density[(column, row)]).abs() > 1.0e-10 {
                    bail!("DFT GGA density must be symmetric");
                }
            }
        }

        let occupied = occupied_coefficients.ncols();
        let virtuals = virtual_coefficients.ncols();
        let dimension = occupied
            .checked_mul(virtuals)
            .context("GGA occupied-virtual response dimension overflow")?;
        // No SingleThreadedBlas guard: the grid batches run sequentially and
        // each one is a handful of (nS x points)(points x nS) GEMMs, which is
        // where threaded BLAS pays. The guard (meant for Rayon regions) made
        // the dense full-TDDFT kernel single-threaded: dHPALD/cc-pVDZ, 3751
        // configurations, 1111 s at ~100% CPU (2026-10-03).
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for the GGA response kernel")?;
        let mut response = Array2::<f64>::zeros((dimension, dimension));
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    self.accumulate_closed_shell_ov_kernel_batch(
                        &mut response,
                        density,
                        occupied_coefficients,
                        virtual_coefficients,
                        batch.start,
                        batch.end,
                        &batch.values,
                        &linalg,
                    )?;
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao = ScreenedAoBatch::from_complete(
                        &self
                            .basis
                            .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                        AO_SCREENING_THRESHOLD,
                    );
                    self.accumulate_closed_shell_ov_kernel_batch(
                        &mut response,
                        density,
                        occupied_coefficients,
                        virtual_coefficients,
                        start,
                        end,
                        &ao,
                        &linalg,
                    )?;
                }
            }
        }
        // Every batch filled the lower triangle only.
        for row in 0..dimension {
            for column in 0..row {
                response[(column, row)] = response[(row, column)];
            }
        }
        Ok(response)
    }

    /// Adds one grid batch's kernel to the lower triangle of `response`, as
    /// two signed symmetric rank-k updates ([`super::gga_ov_kernel_factor`]).
    #[allow(clippy::too_many_arguments)]
    fn accumulate_closed_shell_ov_kernel_batch(
        &self,
        response: &mut Array2<f64>,
        density: &Array2<f64>,
        occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        virtual_coefficients: ndarray::ArrayView2<'_, f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
        linalg: &LinAlg,
    ) -> Result<()> {
        let occupied = occupied_coefficients.ncols();
        let virtuals = virtual_coefficients.ncols();
        let dimension = occupied * virtuals;
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(());
        }

        let ground = self.evaluate_density(density, start, end, ao)?;
        let point_count = ground.rho.len();
        let mut values = vec![GgaOutput::default(); point_count];
        self.functional
            .evaluate_restricted_batch(&ground.rho, &ground.sigma, &mut values);
        let mut kernels = vec![RestrictedGgaKernelOutput::default(); point_count];
        self.functional.evaluate_restricted_kernel_batch(
            &ground.rho,
            &ground.sigma,
            &mut kernels,
        )?;
        let mut point_kernels = Vec::with_capacity(point_count);
        for point in 0..point_count {
            let kernel = kernels[point];
            let v_sigma = values[point].restricted_sigma_potential();
            if !kernel.density_density.is_finite()
                || !kernel.density_sigma.is_finite()
                || !kernel.sigma_sigma.is_finite()
                || !v_sigma.is_finite()
            {
                bail!(
                    "restricted GGA occupied-virtual kernel is non-finite at grid point {}",
                    start + point
                );
            }
            point_kernels.push(super::gga_ov_kernel_factor::PointKernel::new(
                self.grid.weights()[start + point],
                kernel.density_density,
                kernel.density_sigma,
                kernel.sigma_sigma,
                v_sigma,
                std::array::from_fn(|axis| ground.gradient[axis][point]),
            ));
        }

        let mut screened_occupied = Array2::<f64>::zeros((retained, occupied));
        let mut screened_virtual = Array2::<f64>::zeros((retained, virtuals));
        for (row, &ao_index) in ao.active.iter().enumerate() {
            let ao_index = ao_index as usize;
            for i in 0..occupied {
                screened_occupied[(row, i)] = occupied_coefficients[(ao_index, i)];
            }
            for a in 0..virtuals {
                screened_virtual[(row, a)] = virtual_coefficients[(ao_index, a)];
            }
        }
        let occupied_values = linalg.matmul_views(screened_occupied.t(), ao.values.view());
        let virtual_values = linalg.matmul_views(screened_virtual.t(), ao.values.view());
        let occupied_gradient = std::array::from_fn::<_, 3, _>(|axis| {
            linalg.matmul_views(screened_occupied.t(), ao.gradient[axis].view())
        });
        let virtual_gradient = std::array::from_fn::<_, 3, _>(|axis| {
            linalg.matmul_views(screened_virtual.t(), ao.gradient[axis].view())
        });

        // q_ia = phi_i phi_a and h_ia = grad q_ia, one occupied orbital's
        // block of rows per task.
        let mut transitions = Array2::<f64>::zeros((dimension, point_count));
        let mut transition_gradient =
            std::array::from_fn::<_, 3, _>(|_| Array2::<f64>::zeros((dimension, point_count)));
        {
            let block = virtuals * point_count;
            let [gradient_x, gradient_y, gradient_z] = &mut transition_gradient;
            transitions
                .as_slice_mut()
                .expect("a new matrix is contiguous")
                .par_chunks_mut(block)
                .zip(gradient_x.as_slice_mut().expect("contiguous").par_chunks_mut(block))
                .zip(gradient_y.as_slice_mut().expect("contiguous").par_chunks_mut(block))
                .zip(gradient_z.as_slice_mut().expect("contiguous").par_chunks_mut(block))
                .enumerate()
                .for_each(|(i, (((q, hx), hy), hz))| {
                    let mut targets = [hx, hy, hz];
                    for a in 0..virtuals {
                        for point in 0..point_count {
                            let index = a * point_count + point;
                            let occupied_value = occupied_values[(i, point)];
                            let virtual_value = virtual_values[(a, point)];
                            q[index] = occupied_value * virtual_value;
                            for axis in 0..3 {
                                targets[axis][index] = occupied_gradient[axis][(i, point)] * virtual_value
                                    + occupied_value * virtual_gradient[axis][(a, point)];
                            }
                        }
                    }
                });
        }

        super::gga_ov_kernel_factor::accumulate_lower(
            response,
            &transitions,
            &transition_gradient,
            &point_kernels,
        )
    }

    /// Builds all four spin blocks of the unrestricted occupied-virtual GGA
    /// kernel in one molecular-grid pass.
    ///
    /// Rows and columns contain every alpha `(i,a)` configuration followed by
    /// every beta `(i,a)` configuration. The contraction differentiates both
    /// the GGA first-derivative gradient potential and the complete polarized
    /// Hessian with respect to `(rho_a,rho_b,sigma_aa,sigma_ab,sigma_bb)`.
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
                bail!("DFT GGA {label} dimension does not match the prepared AO basis");
            }
            if matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT GGA {label} contains a non-finite value");
            }
        }
        validate_gga_response_coefficients(
            "alpha occupied",
            alpha_occupied_coefficients,
            number_of_aos,
        )?;
        validate_gga_response_coefficients(
            "alpha virtual",
            alpha_virtual_coefficients,
            number_of_aos,
        )?;
        validate_gga_response_coefficients(
            "beta occupied",
            beta_occupied_coefficients,
            number_of_aos,
        )?;
        validate_gga_response_coefficients(
            "beta virtual",
            beta_virtual_coefficients,
            number_of_aos,
        )?;
        let alpha_dimension = alpha_occupied_coefficients
            .ncols()
            .checked_mul(alpha_virtual_coefficients.ncols())
            .context("alpha GGA occupied-virtual response dimension overflow")?;
        let beta_dimension = beta_occupied_coefficients
            .ncols()
            .checked_mul(beta_virtual_coefficients.ncols())
            .context("beta GGA occupied-virtual response dimension overflow")?;
        let dimension = alpha_dimension
            .checked_add(beta_dimension)
            .context("unrestricted GGA response dimension overflow")?;

        // No SingleThreadedBlas guard: the grid batches run sequentially and
        // each one is a handful of (nS x points)(points x nS) GEMMs, which is
        // where threaded BLAS pays. The guard (meant for Rayon regions) made
        // the dense full-TDDFT kernel single-threaded: dHPALD/cc-pVDZ, 3751
        // configurations, 1111 s at ~100% CPU (2026-10-03).
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for unrestricted GGA response")?;
        let mut response = Array2::<f64>::zeros((dimension, dimension));
        match &self.ao_storage {
            AoStorage::Cached(batches) => {
                for batch in batches {
                    self.accumulate_unrestricted_ov_kernel_batch(
                        &mut response,
                        alpha_density,
                        beta_density,
                        alpha_occupied_coefficients,
                        alpha_virtual_coefficients,
                        beta_occupied_coefficients,
                        beta_virtual_coefficients,
                        batch.start,
                        batch.end,
                        &batch.values,
                        &linalg,
                    )?;
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao = ScreenedAoBatch::from_complete(
                        &self
                            .basis
                            .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                        AO_SCREENING_THRESHOLD,
                    );
                    self.accumulate_unrestricted_ov_kernel_batch(
                        &mut response,
                        alpha_density,
                        beta_density,
                        alpha_occupied_coefficients,
                        alpha_virtual_coefficients,
                        beta_occupied_coefficients,
                        beta_virtual_coefficients,
                        start,
                        end,
                        &ao,
                        &linalg,
                    )?;
                }
            }
        }
        // Every batch filled the lower triangle only.
        for row in 0..dimension {
            for column in 0..row {
                response[(column, row)] = response[(row, column)];
            }
        }
        Ok(response)
    }

    /// The four-GEMM-blocks construction of
    /// [`Self::build_unrestricted_ov_kernel_matrix`], kept as an independent
    /// regression oracle for the factorized production path.
    #[allow(clippy::too_many_arguments)]
    pub fn build_unrestricted_ov_kernel_matrix_oracle(
        &self,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        alpha_virtual_coefficients: ndarray::ArrayView2<'_, f64>,
        beta_occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        beta_virtual_coefficients: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>> {
        let dimension = alpha_occupied_coefficients.ncols() * alpha_virtual_coefficients.ncols()
            + beta_occupied_coefficients.ncols() * beta_virtual_coefficients.ncols();
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for unrestricted GGA response")?;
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
                        batch.end,
                        &batch.values,
                        &linalg,
                    )?;
                }
            }
            AoStorage::OnDemand => {
                for start in (0..self.grid.len()).step_by(self.batch_size) {
                    let end = (start + self.batch_size).min(self.grid.len());
                    let ao = ScreenedAoBatch::from_complete(
                        &self
                            .basis
                            .evaluate_batch_with_gradient(self.grid.batch(start..end)),
                        AO_SCREENING_THRESHOLD,
                    );
                    response += &self.build_unrestricted_ov_kernel_batch(
                        alpha_density,
                        beta_density,
                        alpha_occupied_coefficients,
                        alpha_virtual_coefficients,
                        beta_occupied_coefficients,
                        beta_virtual_coefficients,
                        start,
                        end,
                        &ao,
                        &linalg,
                    )?;
                }
            }
        }
        symmetrize_response_matrix(&mut response);
        Ok(response)
    }

    /// Adds one grid batch's unrestricted kernel to the lower triangle of
    /// `response` ([`super::gga_ov_kernel_factor_unrestricted`]).
    #[allow(clippy::too_many_arguments)]
    fn accumulate_unrestricted_ov_kernel_batch(
        &self,
        response: &mut Array2<f64>,
        alpha_density: &Array2<f64>,
        beta_density: &Array2<f64>,
        alpha_occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        alpha_virtual_coefficients: ndarray::ArrayView2<'_, f64>,
        beta_occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        beta_virtual_coefficients: ndarray::ArrayView2<'_, f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
        linalg: &LinAlg,
    ) -> Result<()> {
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(());
        }
        let ground = self.evaluate_spin_density(alpha_density, beta_density, start, end, ao)?;
        let point_count = ground.rho_alpha.len();
        let mut values = vec![GgaOutput::default(); point_count];
        self.functional.evaluate_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &mut values,
        );
        let mut kernels = vec![SpinGgaKernelOutput::default(); point_count];
        self.functional.evaluate_spin_kernel_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &mut kernels,
        )?;
        let mut matrices = Vec::with_capacity(point_count);
        for point in 0..point_count {
            let (kernel, value) = (kernels[point], values[point]);
            if !kernel.is_finite()
                || !value.potential_sigma_aa.is_finite()
                || !value.potential_sigma_ab.is_finite()
                || !value.potential_sigma_bb.is_finite()
            {
                bail!("unrestricted GGA response is non-finite at grid point {}", start + point);
            }
            matrices.push(super::gga_ov_kernel_factor_unrestricted::point_matrix(
                self.grid.weights()[start + point],
                &kernel,
                &value,
                std::array::from_fn(|axis| ground.gradient_alpha[axis][point]),
                std::array::from_fn(|axis| ground.gradient_beta[axis][point]),
            ));
        }

        let screen = |matrix: ndarray::ArrayView2<'_, f64>| {
            let mut screened = Array2::<f64>::zeros((retained, matrix.ncols()));
            for (row, &ao_index) in ao.active.iter().enumerate() {
                for column in 0..matrix.ncols() {
                    screened[(row, column)] = matrix[(ao_index as usize, column)];
                }
            }
            screened
        };
        // [q, hx, hy, hz] per spin, one occupied orbital's rows per task.
        let descriptors = |occupied: &Array2<f64>, virtual_: &Array2<f64>| -> [Array2<f64>; 4] {
            let occupied_values = linalg.matmul_views(occupied.t(), ao.values.view());
            let virtual_values = linalg.matmul_views(virtual_.t(), ao.values.view());
            let occupied_gradient = std::array::from_fn::<_, 3, _>(|axis| {
                linalg.matmul_views(occupied.t(), ao.gradient[axis].view())
            });
            let virtual_gradient = std::array::from_fn::<_, 3, _>(|axis| {
                linalg.matmul_views(virtual_.t(), ao.gradient[axis].view())
            });
            let (nocc, nvirt) = (occupied.ncols(), virtual_.ncols());
            let mut fields = std::array::from_fn::<_, 4, _>(|_| Array2::<f64>::zeros((nocc * nvirt, point_count)));
            let block = nvirt * point_count;
            if block > 0 {
                let [q, hx, hy, hz] = &mut fields;
                q.as_slice_mut()
                    .expect("contiguous")
                    .par_chunks_mut(block)
                    .zip(hx.as_slice_mut().expect("contiguous").par_chunks_mut(block))
                    .zip(hy.as_slice_mut().expect("contiguous").par_chunks_mut(block))
                    .zip(hz.as_slice_mut().expect("contiguous").par_chunks_mut(block))
                    .enumerate()
                    .for_each(|(i, (((q, hx), hy), hz))| {
                        let mut targets = [hx, hy, hz];
                        for a in 0..nvirt {
                            for point in 0..point_count {
                                let index = a * point_count + point;
                                let occupied_value = occupied_values[(i, point)];
                                let virtual_value = virtual_values[(a, point)];
                                q[index] = occupied_value * virtual_value;
                                for axis in 0..3 {
                                    targets[axis][index] = occupied_gradient[axis][(i, point)] * virtual_value
                                        + occupied_value * virtual_gradient[axis][(a, point)];
                                }
                            }
                        }
                    });
            }
            fields
        };
        let alpha = descriptors(&screen(alpha_occupied_coefficients), &screen(alpha_virtual_coefficients));
        let beta = descriptors(&screen(beta_occupied_coefficients), &screen(beta_virtual_coefficients));
        super::gga_ov_kernel_factor_unrestricted::accumulate_lower(response, [&alpha, &beta], &matrices)
    }

    /// Projects the complete polarized closed-shell GGA response into its
    /// density/singlet and spin/triplet channels.
    ///
    /// At `P_alpha=P_beta=P/2` and with identical spatial orbitals in both
    /// spin channels, the spin-adapted kernels are exactly
    /// `K_singlet=K_aa+K_ab` and `K_triplet=K_aa-K_ab`. Keeping this projection
    /// on top of the unrestricted implementation avoids a second set of GGA
    /// spin-response formulas.
    pub fn build_closed_shell_spin_ov_kernel_matrices(
        &self,
        density: &Array2<f64>,
        occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        virtual_coefficients: ndarray::ArrayView2<'_, f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let one_spin_density = density.mapv(|value| 0.5 * value);
        let unrestricted = self.build_unrestricted_ov_kernel_matrix(
            &one_spin_density,
            &one_spin_density,
            occupied_coefficients,
            virtual_coefficients,
            occupied_coefficients,
            virtual_coefficients,
        )?;
        let dimension = occupied_coefficients
            .ncols()
            .checked_mul(virtual_coefficients.ncols())
            .context("closed-shell GGA spin-response dimension overflow")?;
        let mut singlet = Array2::<f64>::zeros((dimension, dimension));
        let mut triplet = Array2::<f64>::zeros((dimension, dimension));
        for row in 0..dimension {
            for column in 0..dimension {
                let same_spin = unrestricted[(row, column)];
                let opposite_spin = unrestricted[(row, dimension + column)];
                singlet[(row, column)] = same_spin + opposite_spin;
                triplet[(row, column)] = same_spin - opposite_spin;
            }
        }
        symmetrize_response_matrix(&mut singlet);
        symmetrize_response_matrix(&mut triplet);
        Ok((singlet, triplet))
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
        end: usize,
        ao: &ScreenedAoBatch,
        linalg: &LinAlg,
    ) -> Result<Array2<f64>> {
        let alpha_dimension =
            alpha_occupied_coefficients.ncols() * alpha_virtual_coefficients.ncols();
        let beta_dimension = beta_occupied_coefficients.ncols() * beta_virtual_coefficients.ncols();
        let dimension = alpha_dimension + beta_dimension;
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(Array2::zeros((dimension, dimension)));
        }

        let ground = self.evaluate_spin_density(alpha_density, beta_density, start, end, ao)?;
        let point_count = ground.rho_alpha.len();
        let mut values = vec![GgaOutput::default(); point_count];
        self.functional.evaluate_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &mut values,
        );
        let mut kernels = vec![SpinGgaKernelOutput::default(); point_count];
        self.functional.evaluate_spin_kernel_batch(
            &ground.rho_alpha,
            &ground.rho_beta,
            &ground.sigma_aa,
            &ground.sigma_ab,
            &ground.sigma_bb,
            &mut kernels,
        )?;

        let screen_coefficients = |coefficients: ndarray::ArrayView2<'_, f64>| {
            let mut screened = Array2::<f64>::zeros((retained, coefficients.ncols()));
            for (row, &ao_index) in ao.active.iter().enumerate() {
                for column in 0..coefficients.ncols() {
                    screened[(row, column)] = coefficients[(ao_index as usize, column)];
                }
            }
            screened
        };
        let alpha_occupied = screen_coefficients(alpha_occupied_coefficients);
        let alpha_virtual = screen_coefficients(alpha_virtual_coefficients);
        let beta_occupied = screen_coefficients(beta_occupied_coefficients);
        let beta_virtual = screen_coefficients(beta_virtual_coefficients);

        let transition_fields = |occupied_coefficients: &Array2<f64>,
                                 virtual_coefficients: &Array2<f64>|
         -> (Array2<f64>, [Array2<f64>; 3]) {
            let occupied_values = linalg.matmul_views(occupied_coefficients.t(), ao.values.view());
            let virtual_values = linalg.matmul_views(virtual_coefficients.t(), ao.values.view());
            let occupied_gradient = std::array::from_fn::<_, 3, _>(|axis| {
                linalg.matmul_views(occupied_coefficients.t(), ao.gradient[axis].view())
            });
            let virtual_gradient = std::array::from_fn::<_, 3, _>(|axis| {
                linalg.matmul_views(virtual_coefficients.t(), ao.gradient[axis].view())
            });
            let occupied = occupied_coefficients.ncols();
            let virtuals = virtual_coefficients.ncols();
            let mut transition = Array2::<f64>::zeros((occupied * virtuals, point_count));
            let mut gradient = std::array::from_fn::<_, 3, _>(|_| {
                Array2::zeros((occupied * virtuals, point_count))
            });
            for i in 0..occupied {
                for a in 0..virtuals {
                    let ia = i * virtuals + a;
                    for point in 0..point_count {
                        transition[(ia, point)] =
                            occupied_values[(i, point)] * virtual_values[(a, point)];
                        for axis in 0..3 {
                            gradient[axis][(ia, point)] = occupied_gradient[axis][(i, point)]
                                * virtual_values[(a, point)]
                                + occupied_values[(i, point)] * virtual_gradient[axis][(a, point)];
                        }
                    }
                }
            }
            (transition, gradient)
        };
        let (alpha_transition, alpha_transition_gradient) =
            transition_fields(&alpha_occupied, &alpha_virtual);
        let (beta_transition, beta_transition_gradient) =
            transition_fields(&beta_occupied, &beta_virtual);

        let build_block = |target_spin: usize,
                           source_spin: usize,
                           target_transition: &Array2<f64>,
                           target_gradient: &[Array2<f64>; 3],
                           source_transition: &Array2<f64>,
                           source_gradient: &[Array2<f64>; 3]|
         -> Result<Array2<f64>> {
            let source_dimension = source_transition.nrows();
            let mut weighted_density = Array2::<f64>::zeros((source_dimension, point_count));
            let mut weighted_gradient = std::array::from_fn::<_, 3, _>(|_| {
                Array2::<f64>::zeros((source_dimension, point_count))
            });
            for source in 0..source_dimension {
                for point in 0..point_count {
                    let kernel = kernels[point];
                    let value = values[point];
                    if !kernel.is_finite()
                        || !value.potential_sigma_aa.is_finite()
                        || !value.potential_sigma_ab.is_finite()
                        || !value.potential_sigma_bb.is_finite()
                    {
                        bail!(
                            "unrestricted GGA response is non-finite at grid point {}",
                            start + point
                        );
                    }
                    let delta_rho = source_transition[(source, point)];
                    let mut delta_sigma = [0.0; 3];
                    for axis in 0..3 {
                        let delta_gradient = source_gradient[axis][(source, point)];
                        if source_spin == 0 {
                            delta_sigma[0] +=
                                2.0 * ground.gradient_alpha[axis][point] * delta_gradient;
                            delta_sigma[1] += ground.gradient_beta[axis][point] * delta_gradient;
                        } else {
                            delta_sigma[1] += ground.gradient_alpha[axis][point] * delta_gradient;
                            delta_sigma[2] +=
                                2.0 * ground.gradient_beta[axis][point] * delta_gradient;
                        }
                    }
                    let delta_vrho = kernel.density_density[target_spin][source_spin] * delta_rho
                        + (0..3)
                            .map(|sigma| {
                                kernel.density_sigma[target_spin][sigma] * delta_sigma[sigma]
                            })
                            .sum::<f64>();
                    let delta_vsigma = std::array::from_fn::<_, 3, _>(|sigma| {
                        kernel.density_sigma[source_spin][sigma] * delta_rho
                            + (0..3)
                                .map(|other| kernel.sigma_sigma[sigma][other] * delta_sigma[other])
                                .sum::<f64>()
                    });
                    let weight = self.grid.weights()[start + point];
                    weighted_density[(source, point)] = weight * delta_vrho;
                    for axis in 0..3 {
                        let delta_gradient = source_gradient[axis][(source, point)];
                        let delta_w = if target_spin == 0 {
                            2.0 * delta_vsigma[0] * ground.gradient_alpha[axis][point]
                                + delta_vsigma[1] * ground.gradient_beta[axis][point]
                                + if source_spin == 0 {
                                    2.0 * value.potential_sigma_aa * delta_gradient
                                } else {
                                    value.potential_sigma_ab * delta_gradient
                                }
                        } else {
                            2.0 * delta_vsigma[2] * ground.gradient_beta[axis][point]
                                + delta_vsigma[1] * ground.gradient_alpha[axis][point]
                                + if source_spin == 1 {
                                    2.0 * value.potential_sigma_bb * delta_gradient
                                } else {
                                    value.potential_sigma_ab * delta_gradient
                                }
                        };
                        weighted_gradient[axis][(source, point)] = weight * delta_w;
                    }
                }
            }
            let mut block = linalg
                .matmul_transpose_right_views(target_transition.view(), weighted_density.view());
            for axis in 0..3 {
                block += &linalg.matmul_transpose_right_views(
                    target_gradient[axis].view(),
                    weighted_gradient[axis].view(),
                );
            }
            Ok(block)
        };

        let aa = build_block(
            0,
            0,
            &alpha_transition,
            &alpha_transition_gradient,
            &alpha_transition,
            &alpha_transition_gradient,
        )?;
        let ab = build_block(
            0,
            1,
            &alpha_transition,
            &alpha_transition_gradient,
            &beta_transition,
            &beta_transition_gradient,
        )?;
        let ba = build_block(
            1,
            0,
            &beta_transition,
            &beta_transition_gradient,
            &alpha_transition,
            &alpha_transition_gradient,
        )?;
        let bb = build_block(
            1,
            1,
            &beta_transition,
            &beta_transition_gradient,
            &beta_transition,
            &beta_transition_gradient,
        )?;
        let mut response = Array2::<f64>::zeros((dimension, dimension));
        for row in 0..alpha_dimension {
            for column in 0..alpha_dimension {
                response[(row, column)] = aa[(row, column)];
            }
            for column in 0..beta_dimension {
                response[(row, alpha_dimension + column)] = ab[(row, column)];
            }
        }
        for row in 0..beta_dimension {
            for column in 0..alpha_dimension {
                response[(alpha_dimension + row, column)] = ba[(row, column)];
            }
            for column in 0..beta_dimension {
                response[(alpha_dimension + row, alpha_dimension + column)] = bb[(row, column)];
            }
        }
        Ok(response)
    }

    /// Slow transparent occupied-virtual GGA kernel used as a correctness oracle.
    ///
    /// Each column constructs the symmetric transition-density direction
    /// `C_j C_b^T + C_b C_j^T`, applies [`Self::apply_restricted_kernel`],
    /// and projects the response back to every `(i,a)` pair. A later optimized
    /// batched contraction must reproduce this matrix before replacing it in
    /// production response calculations.
    pub fn build_closed_shell_ov_kernel_matrix_oracle(
        &self,
        density: &Array2<f64>,
        occupied_coefficients: ndarray::ArrayView2<'_, f64>,
        virtual_coefficients: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>> {
        let number_of_aos = self.number_of_aos();
        if occupied_coefficients.nrows() != number_of_aos
            || virtual_coefficients.nrows() != number_of_aos
            || occupied_coefficients.ncols() == 0
            || virtual_coefficients.ncols() == 0
        {
            bail!("DFT GGA occupied-virtual coefficients do not match the prepared AO basis");
        }
        if occupied_coefficients
            .iter()
            .chain(virtual_coefficients.iter())
            .any(|value| !value.is_finite())
        {
            bail!("DFT GGA occupied-virtual coefficients contain a non-finite value");
        }
        let occupied = occupied_coefficients.ncols();
        let virtuals = virtual_coefficients.ncols();
        let dimension = occupied
            .checked_mul(virtuals)
            .context("GGA occupied-virtual response dimension overflow")?;
        let mut response = Array2::<f64>::zeros((dimension, dimension));
        for j in 0..occupied {
            for b in 0..virtuals {
                let jb = j * virtuals + b;
                let mut direction = Array2::<f64>::zeros((number_of_aos, number_of_aos));
                for mu in 0..number_of_aos {
                    for nu in 0..number_of_aos {
                        direction[(mu, nu)] = occupied_coefficients[(mu, j)]
                            * virtual_coefficients[(nu, b)]
                            + virtual_coefficients[(mu, b)] * occupied_coefficients[(nu, j)];
                    }
                }
                let ao_response = self.apply_restricted_kernel(density, &direction)?;
                let projected = occupied_coefficients
                    .t()
                    .dot(&ao_response.dot(&virtual_coefficients));
                for i in 0..occupied {
                    for a in 0..virtuals {
                        response[(i * virtuals + a, jb)] = projected[(i, a)];
                    }
                }
            }
        }
        symmetrize_response_matrix(&mut response);
        Ok(response)
    }

    fn apply_restricted_kernel_batch(
        &self,
        density: &Array2<f64>,
        density_direction: &Array2<f64>,
        start: usize,
        end: usize,
        ao: &ScreenedAoBatch,
    ) -> Result<Array2<f64>> {
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(Array2::zeros((0, 0)));
        }
        let ground = self.evaluate_density(density, start, end, ao)?;
        let direction = contract_screened_density_direction(density_direction, ao)?;
        let point_count = ground.rho.len();
        let mut values = vec![GgaOutput::default(); point_count];
        self.functional
            .evaluate_restricted_batch(&ground.rho, &ground.sigma, &mut values);
        let mut kernels = vec![RestrictedGgaKernelOutput::default(); point_count];
        self.functional.evaluate_restricted_kernel_batch(
            &ground.rho,
            &ground.sigma,
            &mut kernels,
        )?;

        let mut value_weight = vec![0.0; point_count];
        let mut axis_weight = std::array::from_fn::<_, 3, _>(|_| vec![0.0; point_count]);
        for point in 0..point_count {
            let delta_sigma = 2.0
                * (0..3)
                    .map(|axis| ground.gradient[axis][point] * direction.gradient[axis][point])
                    .sum::<f64>();
            let kernel = kernels[point];
            let delta_vrho =
                kernel.density_density * direction.rho[point] + kernel.density_sigma * delta_sigma;
            let delta_vsigma =
                kernel.density_sigma * direction.rho[point] + kernel.sigma_sigma * delta_sigma;
            let v_sigma = values[point].restricted_sigma_potential();
            if !delta_vrho.is_finite() || !delta_vsigma.is_finite() || !v_sigma.is_finite() {
                bail!(
                    "restricted GGA response is non-finite at grid point {}",
                    start + point
                );
            }
            let weight = self.grid.weights()[start + point];
            value_weight[point] = 0.5 * weight * delta_vrho;
            for axis in 0..3 {
                axis_weight[axis][point] = 2.0
                    * weight
                    * (delta_vsigma * ground.gradient[axis][point]
                        + v_sigma * direction.gradient[axis][point]);
            }
        }

        let mut weighted_ao = Array2::<f64>::zeros((retained, point_count));
        for ao_index in 0..retained {
            for point in 0..point_count {
                weighted_ao[(ao_index, point)] = value_weight[point] * ao.values[(ao_index, point)]
                    + (0..3)
                        .map(|axis| axis_weight[axis][point] * ao.gradient[axis][(ao_index, point)])
                        .sum::<f64>();
            }
        }
        let linalg = LinAlg::new(Backend::Auto)
            .context("failed to initialize linear algebra for restricted GGA response")?;
        Ok(linalg.matmul_transpose_right_views(ao.values.view(), weighted_ao.view()))
    }
}

/// Opt-in phase profile of the prepared response kernel.
///
/// Nanoseconds accumulated across every worker and every application, so the
/// report is worker-summed CPU time per phase, not wall time. Enabled only by
/// `BEHEMOTH_PROFILE_RESPONSE`; otherwise no clock is read.
mod response_kernel_profile {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    pub const PHASES: [&str; 7] = [
        "direction gather",
        "direction product",
        "density loop",
        "kernel loop",
        "weighted AO loop",
        "matrix product",
        "batches",
    ];
    pub static NANOS: [AtomicU64; 7] = [
        AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
        AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    ];
    static ENABLED: OnceLock<bool> = OnceLock::new();

    pub fn enabled() -> bool {
        *ENABLED.get_or_init(|| std::env::var_os("BEHEMOTH_PROFILE_RESPONSE").is_some())
    }

    pub fn add(phase: usize, nanos: u128) {
        NANOS[phase].fetch_add(nanos as u64, Ordering::Relaxed);
    }
}

/// Worker-summed seconds per phase of the prepared GGA response kernel, or
/// `None` when profiling was not enabled.
pub fn response_kernel_profile() -> Option<Vec<(&'static str, f64)>> {
    use std::sync::atomic::Ordering;
    if !response_kernel_profile::enabled() {
        return None;
    }
    Some(
        response_kernel_profile::PHASES
            .iter()
            .zip(response_kernel_profile::NANOS.iter())
            .map(|(name, nanos)| (*name, nanos.load(Ordering::Relaxed) as f64 * 1e-9))
            .collect(),
    )
}

impl<F: GgaKernelFunctional> PreparedRestrictedGgaKernelAction<'_, F> {
    /// Applies the cached restricted GGA kernel to one AO-density direction.
    pub fn apply(&self, density_direction: &Array2<f64>) -> Result<Array2<f64>> {
        let nao = self.integrator.number_of_aos();
        if density_direction.dim() != (nao, nao)
            || density_direction.iter().any(|value| !value.is_finite())
        {
            bail!("DFT GGA response direction does not match the prepared AO basis");
        }
        let _blas_guard = SingleThreadedBlas::acquire();
        let mut response = Array2::zeros((nao, nao));
        let cached = match &self.integrator.ao_storage {
            AoStorage::Cached(b) if b.len() != self.batches.len() => {
                bail!("prepared GGA response cache does not match AO batches");
            }
            AoStorage::Cached(b) => Some(b),
            AoStorage::OnDemand => None,
        };
        // One packed sum per work group replaces the retained square
        // product of every grid batch. Fixed groups and an ordered merge
        // make the sum independent of worker scheduling. Bound both the
        // concurrent AO scratch and the number of packed sums per wave.
        let step = self.integrator.batches_per_wave;
        for first in (0..self.batches.len()).step_by(step) {
            let count = step.min(self.batches.len() - first);
            let costs: Vec<u64> = (first..first + count)
                .map(|i| {
                    let active = cached.map_or(nao, |b| b[i].values.retained_ao_count());
                    (active as u64).pow(2) + 1
                })
                .collect();
            let groups = crate::numeric::parallel::contiguous_cost_balanced_ranges(
                &costs,
                count.div_ceil(4).min(32),
            );
            let partials = groups
                .into_par_iter()
                .map(|group| -> Result<_> {
                    let mut sum = vec![0.; nao * (nao + 1) / 2];
                    let mut work = GridWork::default();
                    for offset in group {
                        let i = first + offset;
                        let fixed = &self.batches[i];
                        let local;
                        let ao = if let Some(b) = cached {
                            &b[i].values
                        } else {
                            local = ScreenedAoBatch::from_complete(
                                &self.integrator.basis.evaluate_batch_with_gradient(
                                    self.integrator.grid.batch(fixed.start..fixed.end),
                                ),
                                AO_SCREENING_THRESHOLD,
                            );
                            &local
                        };
                        self.apply_batch(density_direction, fixed, ao, &mut work, &mut sum)?;
                    }
                    Ok(sum)
                })
                .collect::<Result<Vec<_>>>()?;
            for row in 0..nao {
                let offset = row * (2 * nao + 1 - row) / 2;
                let dst = &mut response.as_slice_mut().unwrap()[row * nao + row..(row + 1) * nao];
                for partial in &partials {
                    for (to, &from) in dst.iter_mut().zip(&partial[offset..]) {
                        *to += from;
                    }
                }
            }
        }
        complete_gga_xc_matrix(&mut response);
        Ok(response)
    }

    /// Applies the cached kernel to a Davidson block, one direction at a time.
    ///
    /// Stacking the block into one tall product per grid batch was measured and
    /// rejected: on toluene/def2-SVP it moved the XC kernel from 9.25 s to
    /// 12.47 s. The per-direction products are already well shaped, and the
    /// stacked form costs `block` times the scratch and loses cache locality
    /// across the batch. Parallelism here is across grid batches inside each
    /// direction, which already saturates the workers.
    pub fn apply_block(&self, directions: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        directions.iter().map(|d| self.apply(d)).collect()
    }

    /// Accumulate the two AO orientations of the linearized potential
    /// into the packed group triangle exactly once.
    fn apply_batch(
        &self,
        density_direction: &Array2<f64>,
        fixed: &RestrictedResponseGroundBatch,
        ao: &ScreenedAoBatch,
        work: &mut GridWork,
        matrix: &mut [f64],
    ) -> Result<()> {
        let retained = ao.retained_ao_count();
        if retained == 0 {
            return Ok(());
        }
        let profiling = response_kernel_profile::enabled();
        let mut clock = profiling.then(Instant::now);
        let lap = |phase: usize, clock: &mut Option<Instant>| {
            if let Some(start) = clock {
                let now = Instant::now();
                response_kernel_profile::add(phase, (now - *start).as_nanos());
                *start = now;
            }
        };
        let direction = direction_with_work(density_direction, ao, work)?;
        lap(1, &mut clock);
        let point_count = fixed.ground.rho.len();
        let mut value_weight = vec![0.0; point_count];
        let mut axis_weight = std::array::from_fn::<_, 3, _>(|_| vec![0.0; point_count]);
        for point in 0..point_count {
            let delta_sigma = 2.0
                * (0..3)
                    .map(|axis| {
                        fixed.ground.gradient[axis][point] * direction.gradient[axis][point]
                    })
                    .sum::<f64>();
            let kernel = fixed.kernels[point];
            let delta_vrho =
                kernel.density_density * direction.rho[point] + kernel.density_sigma * delta_sigma;
            let delta_vsigma =
                kernel.density_sigma * direction.rho[point] + kernel.sigma_sigma * delta_sigma;
            let v_sigma = fixed.values[point].restricted_sigma_potential();
            let weight = self.integrator.grid.weights()[fixed.start + point];
            value_weight[point] = 0.5 * weight * delta_vrho;
            for axis in 0..3 {
                axis_weight[axis][point] = 2.0
                    * weight
                    * (delta_vsigma * fixed.ground.gradient[axis][point]
                        + v_sigma * direction.gradient[axis][point]);
            }
        }
        lap(3, &mut clock);
        work.weight(ao, &value_weight, axis_weight.each_ref().map(Vec::as_slice));
        lap(4, &mut clock);
        work.scatter(ao, self.integrator.number_of_aos(), matrix);
        lap(5, &mut clock);
        Ok(())
    }
}

/// Evaluate a one-spin ground-state density with occupancy one.
fn contract_screened_spin_density(
    density: &Array2<f64>,
    ao: &ScreenedAoBatch,
    orbitals: Option<(&Array2<f64>, usize)>,
) -> Result<(Vec<f64>, [Vec<f64>; 3])> {
    let mut work = GridWork::default();
    let contracted = work.project(density, ao, orbitals, 1.);
    Ok(density_reduction(ao, contracted))
}

/// Reduce the common intermediate P Phi into rho and the three one-sided
/// derivatives. The caller adds the equal contribution from the other AO.
fn density_reduction(ao: &ScreenedAoBatch, contracted: &[f64]) -> (Vec<f64>, [Vec<f64>; 3]) {
    let point_count = ao.point_count();
    let mut rho = vec![0.0; point_count];
    let [mut gx, mut gy, mut gz] = std::array::from_fn(|_| vec![0.0; point_count]);
    let [x, y, z] = ao.gradient.each_ref().map(|a| a.as_slice().unwrap());
    for i in 0..ao.retained_ao_count() {
        let row = i * point_count..(i + 1) * point_count;
        let [v, dx, dy, dz, c] =
            [ao.values.as_slice().unwrap(), x, y, z, contracted].map(|a| &a[row.clone()]);
        for p in 0..point_count {
            rho[p] += v[p] * c[p];
            gx[p] += dx[p] * c[p];
            gy[p] += dy[p] * c[p];
            gz[p] += dz[p] * c[p];
        }
    }
    (rho, [gx, gy, gz])
}

/// Project a symmetric AO response density even when no ground-state
/// occupied factorization exists, as in a transition or orbital response.
pub(super) fn contract_screened_density_direction(
    density_direction: &Array2<f64>,
    ao: &ScreenedAoBatch,
) -> Result<DensityDirectionBatch> {
    direction_with_work(density_direction, ao, &mut GridWork::default())
}

/// Both AO factors can vary. The gradient therefore has twice the
/// one-sided contribution returned by the row-contiguous reduction.
fn direction_with_work(
    density_direction: &Array2<f64>,
    ao: &ScreenedAoBatch,
    work: &mut GridWork,
) -> Result<DensityDirectionBatch> {
    let contracted = work.project(density_direction, ao, None, 1.);
    let (rho, mut gradient) = density_reduction(ao, contracted);
    for value in gradient.iter_mut().flatten() {
        *value *= 2.;
    }
    if rho
        .iter()
        .chain(gradient.iter().flatten())
        .any(|x| !x.is_finite())
    {
        bail!("GGA density-response contraction produced a non-finite value");
    }
    Ok(DensityDirectionBatch { rho, gradient })
}

fn validate_gga_response_coefficients(
    label: &str,
    coefficients: ndarray::ArrayView2<'_, f64>,
    number_of_aos: usize,
) -> Result<()> {
    if coefficients.nrows() != number_of_aos || coefficients.ncols() == 0 {
        bail!("DFT GGA {label} coefficients do not match the prepared AO basis");
    }
    if coefficients.iter().any(|value| !value.is_finite()) {
        bail!("DFT GGA {label} coefficients contain a non-finite value");
    }
    Ok(())
}

pub(super) fn scatter_screened_matrix(target: &mut Array2<f64>, partial: &Array2<f64>, active: &[u32]) {
    for (row, &row_ao) in active.iter().enumerate() {
        for (column, &column_ao) in active.iter().enumerate() {
            target[(row_ao as usize, column_ao as usize)] += partial[(row, column)];
        }
    }
}

fn symmetrize_response_matrix(matrix: &mut Array2<f64>) {
    for row in 0..matrix.nrows() {
        for column in 0..row {
            let value = 0.5 * (matrix[(row, column)] + matrix[(column, row)]);
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
}

pub(super) fn complete_gga_xc_matrix(matrix: &mut Array2<f64>) {
    for row in 0..matrix.nrows() {
        matrix[(row, row)] *= 2.0;
        for column in 0..row {
            let value = matrix[(row, column)] + matrix[(column, row)];
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
}

impl<F: GgaKernelFunctional> PreparedUnrestrictedGgaKernelAction<'_, F> {
    /// Applies the cached polarized kernel to one pair of spin directions.
    ///
    /// Parallel across grid batches, which is the same shape the ground-state
    /// exchange-correlation gradient uses and the reason it is fast.
    pub fn apply(
        &self,
        alpha_direction: &Array2<f64>,
        beta_direction: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        let nao = self.integrator.number_of_aos();
        for matrix in [alpha_direction, beta_direction] {
            if matrix.dim() != (nao, nao) || matrix.iter().any(|value| !value.is_finite()) {
                bail!("DFT GGA response direction does not match the prepared AO basis");
            }
        }
        let _blas_guard = SingleThreadedBlas::acquire();
        let mut alpha = Array2::zeros((nao, nao));
        let mut beta = Array2::zeros((nao, nao));

        let contract = |fixed: &UnrestrictedResponseGroundBatch, ao: &ScreenedAoBatch| {
            self.integrator.unrestricted_kernel_contraction(
                &fixed.ground,
                &fixed.values,
                &fixed.kernels,
                alpha_direction,
                beta_direction,
                fixed.start,
                ao,
            )
        };

        let partials = match &self.integrator.ao_storage {
            AoStorage::Cached(cached) => {
                if cached.len() != self.batches.len() {
                    bail!("prepared GGA response cache does not match AO batches");
                }
                cached
                    .par_iter()
                    .zip(self.batches.par_iter())
                    .map(|(ao, fixed)| {
                        contract(fixed, &ao.values).map(|p| (ao.values.active.clone(), p))
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            AoStorage::OnDemand => self
                .batches
                .par_iter()
                .map(|fixed| {
                    let ao = ScreenedAoBatch::from_complete(
                        &self.integrator.basis.evaluate_batch_with_gradient(
                            self.integrator.grid.batch(fixed.start..fixed.end),
                        ),
                        AO_SCREENING_THRESHOLD,
                    );
                    contract(fixed, &ao).map(|p| (ao.active, p))
                })
                .collect::<Result<Vec<_>>>()?,
        };
        // Indexed Rayon collection preserves batch order, so serial scattering
        // stays deterministic.
        for (active, partial) in partials {
            scatter_screened_matrix(&mut alpha, &partial.alpha, &active);
            scatter_screened_matrix(&mut beta, &partial.beta, &active);
        }
        complete_gga_xc_matrix(&mut alpha);
        complete_gga_xc_matrix(&mut beta);
        Ok((alpha, beta))
    }
}
