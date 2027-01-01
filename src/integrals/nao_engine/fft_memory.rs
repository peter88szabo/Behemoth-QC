//! Shared memory target for the Linux FFT-J paths in the NAO RKS driver.
//!
//! The molecular grid, screened AO cache and SCF work coexist with the
//! Poisson provider and, for hybrids, the RI exchange tensor. Charge them
//! once before splitting the remainder. This is a conservative estimate of
//! application-owned arrays. Native-library heaps, allocator bookkeeping and
//! caller-owned data outside the driver can still affect process RSS.

use super::{MolecularAuxiliary, NaoBasis, NaoGrid, NaoRhfOptions};
use crate::integrals::nao_engine::{
    eval::{AoCacheLayout, DerivativeOrder, GridAoCache},
    hartree::{
        fft_hartree::{FftHartree, FftHartreeOptions},
        ri_exchange::partial_limit,
    },
};
use crate::solver::restricted_scf::{RestrictedScfIteration, ScfAcceleratorKind};
use anyhow::{ensure, Context, Result};
use std::mem::size_of;

const MIB: usize = 1024 * 1024;

/// Nonoverlapping limits in bytes, except for the provider's existing MiB API.
#[derive(Clone, Copy, Debug)]
pub(super) struct FftMemoryPlan {
    pub(super) fft: FftHartreeOptions,
    pub(super) exchange: Option<usize>,
    cache_bytes: usize,
    scf_workers: usize,
    per_worker: usize,
}

/// Accumulate products without ever wrapping a size down to a small allocation.
fn product(factors: &[usize]) -> Option<usize> {
    factors.iter().try_fold(1usize, |x, &y| x.checked_mul(y))
}

/// Combine independently checked array sizes. A single overflow invalidates
/// the estimate, regardless of the budget requested by the caller.
fn sum(terms: &[usize]) -> Option<usize> {
    terms.iter().try_fold(0usize, |x, &y| x.checked_add(y))
}

/// Dense SCF work includes the one-electron matrices, orthogonalization,
/// eigensolver, Fock, residual and update temporaries. Reserve 32 full squares
/// in total plus explicit mixer history. DIIS stores two vectors per entry.
/// The modified Broyden implementation preallocates 120 pairs of *packed*
/// symmetric vectors and two previous iterates even for a short SCF.
fn scf_bytes(n: usize, options: &NaoRhfOptions) -> Option<usize> {
    let scf = &options.scf;
    let history = if !scf.use_acceleration {
        0
    } else {
        match scf.accelerator {
            ScfAcceleratorKind::None => 0,
            ScfAcceleratorKind::Diis | ScfAcceleratorKind::AdaptiveDiis => {
                let d = scf.diis_subspace.checked_add(1)?;
                sum(&[product(&[2, d, n, n])?, product(&[4, d, d])?])?
            }
            ScfAcceleratorKind::Broyden => {
                let packed = n.checked_mul(n.checked_add(1)?)? / 2;
                sum(&[product(&[242, packed])?, 8 * 120 * 120])?
            }
        }
    };
    let doubles = product(&[32, n, n])?.checked_add(history)?;
    doubles.checked_mul(size_of::<f64>())?.checked_add(
        scf.max_iterations
            .checked_mul(size_of::<RestrictedScfIteration>())?,
    )
}

/// Bound simultaneous per-worker work in double-sized slots. The largest
/// batch can require 10 AO derivative planes plus density/gradient products,
/// local AO squares, an occupied projection, SSF pair data, shell pointers
/// and zero-row indices. The parallel S/T/V and GGA sums now retain at most
/// one matrix group per worker. Allow one dense triple even though S/T/V
/// are packed. The small fixed reserve covers batched XC conversion arrays.
fn worker_bytes(n: usize, atoms: usize, layout: AoCacheLayout) -> Option<usize> {
    let a = layout.max_active;
    let p = layout.max_points;
    let doubles = sum(&[
        product(&[24, a, p])?,
        product(&[6, a, a])?,
        product(&[3, n, n])?,
        product(&[2, n, p])?,
        product(&[2, n, a])?,
        product(&[4, atoms, atoms])?,
        product(&[24, atoms])?,
        product(&[4, a.max(4)])?,
        product(&[32, p])?,
        16 * 8192,
    ])?;
    doubles.checked_mul(size_of::<f64>())
}

/// Count the caller's live grid and all full-grid XC fields. Sixteen doubles
/// per point cover rho, three gradients, sigma, six GGA outputs, local and
/// weighted potentials and temporary fields. Each force batch contributes
/// an atom-by-three array and descriptors. Reserve extra small allocations
/// per batch and 16 MiB for bookkeeping not proportional to a matrix size.
fn shared_bytes(
    basis: &NaoBasis,
    grid: &NaoGrid,
    atoms: usize,
    options: &NaoRhfOptions,
    layout: AoCacheLayout,
    workers: usize,
) -> Option<usize> {
    let n = basis.orbital_count();
    let per_batch = product(&[3, atoms, size_of::<f64>()])?.checked_add(512)?;
    sum(&[
        grid.allocation_bytes()?,
        scf_bytes(n, options)?,
        product(&[16, grid.len(), size_of::<f64>()])?,
        grid.batches().len().checked_mul(per_batch)?,
        workers.checked_mul(worker_bytes(n, atoms, layout)?)?,
        16 * MIB,
    ])
}

impl FftMemoryPlan {
    /// Perform the entire size-only pass before any molecular AO evaluation.
    /// Round the FFT share down to whole MiB. The hybrid reservation includes
    /// simultaneous RI-K and FFT storage, even though setup is sequential.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn for_scf(
        basis: &NaoBasis,
        auxiliary: &MolecularAuxiliary,
        grid: &NaoGrid,
        nuclei: &[([f64; 3], f64)],
        options: &NaoRhfOptions,
        mut fft: FftHartreeOptions,
        hybrid: bool,
        order: DerivativeOrder,
    ) -> Result<Self> {
        let total = fft
            .max_memory_mb
            .checked_mul(MIB)
            .context("FFT memory budget overflow")?;
        let layout = AoCacheLayout::for_grid(basis, grid, options.tolerances.orbital_value, order)
            .context("FFT AO cache size overflow")?;
        let workers = rayon::current_num_threads().min(grid.batches().len());
        let shared = shared_bytes(basis, grid, nuclei.len(), options, layout, workers)
            .context("FFT SCF or worker memory estimate overflow")?;
        let required = layout
            .bytes
            .checked_add(shared)
            .context("FFT AO and workspace size overflow")?;
        ensure!(required < total,
            "NAO FFT AO cache ({} bytes) and grid/SCF work ({} bytes, {} workers) exhaust the {} MiB target before the FFT mesh or RI-K. Increase --memory or reduce the basis or grid",
            layout.bytes, shared, workers, fft.max_memory_mb);
        let remaining = total - required;
        let exchange = hybrid.then_some(remaining / 2);
        fft.max_memory_mb = (remaining - exchange.unwrap_or(0)) / MIB;
        if let Some(budget) = exchange {
            // Use the very same checked bound as the later RI builder.
            partial_limit(
                basis.orbital_count(),
                auxiliary.function_count(),
                layout.max_points,
                budget,
            )?;
        }
        let occupations = options
            .atomic_occupations
            .as_ref()
            .context("FFT Hartree needs native atomic occupations")?;
        FftHartree::preflight(basis, grid, nuclei, occupations, fft)?;
        if std::env::var_os("BEHEMOTH_NAO_PROFILE").is_some() {
            eprintln!("NAO FFT memory in bytes: target {total}, AO {}, grid/SCF/workers {shared}, FFT {}, RI-K {}",
                layout.bytes, fft.max_memory_mb * MIB, exchange.unwrap_or(0));
        }
        Ok(Self {
            fft,
            exchange,
            cache_bytes: layout.bytes,
            scf_workers: workers,
            per_worker: worker_bytes(basis.orbital_count(), nuclei.len(), layout)
                .context("FFT worker scratch overflow")?,
        })
    }

    /// Packing whole zero rows changes logical length only. Refuse a larger
    /// than predicted backing store before any additional provider is built.
    pub(super) fn verify_cache(&self, cache: &GridAoCache) -> Result<()> {
        let actual = cache
            .allocation_bytes()
            .context("FFT AO capacity overflow")?;
        ensure!(
            actual <= self.cache_bytes,
            "FFT AO cache reserved {actual} bytes, above the preflight estimate of {} bytes",
            self.cache_bytes
        );
        Ok(())
    }
}

impl super::NaoRksResult {
    /// Return the optional Hessian cache allowance in bytes for this pool.
    /// The FFT plans are gone at this stage. Their reserved half is shared
    /// between the full-grid Hessian cache and any new concurrent workers.
    /// A smaller pool never increases the original force-cache limit.
    /// The RI-only paths use no FFT cache and have no FFT memory target.
    pub(crate) fn fft_force_cache_bytes(&self, grid: &NaoGrid) -> Result<usize> {
        let Some(context) = &self.fft_gradient else {
            return Ok(0);
        };
        let plan = self.fft_plan.as_ref().context("missing FFT memory plan")?;
        let workers = rayon::current_num_threads().min(grid.batches().len());
        let additional = workers
            .saturating_sub(plan.scf_workers)
            .checked_mul(plan.per_worker)
            .context("FFT force worker scratch overflow")?;
        let remaining = (plan.fft.max_memory_mb * MIB / 2)
            .checked_sub(additional)
            .with_context(|| format!(
                "FFT force requires {additional} extra scratch bytes for {workers} workers. Use the SCF pool size of {} or rerun the SCF with more memory",
                plan.scf_workers
            ))?;
        Ok(remaining.min(context.gradient_cache_budget_bytes))
    }
}

#[cfg(test)]
#[path = "fft_memory_tests.rs"]
mod tests;
