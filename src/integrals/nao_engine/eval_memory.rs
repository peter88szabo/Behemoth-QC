//! Predict the storage that the actual screened evaluator requests from Vec.
//! The orbital cutoff and batch grouping are identical in both passes.
//! All sizes are bytes. Return None on overflow before evaluating any AO.

use super::{shells_for_batch, BatchValues, DerivativeOrder, GridAoCache, NaoBasis};
use crate::integrals::nao_engine::grid::molecular_grid::NaoGrid;
use std::mem::size_of;

/// Peak occupied subspace sizes are also needed for the matrix scratch
/// bound. Count the unsqueezed rows since zero-row packing retains capacity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AoCacheLayout {
    pub bytes: usize,
    pub max_active: usize,
    pub max_points: usize,
}

impl AoCacheLayout {
    /// Count screened shells by the same certified interval bound as the
    /// evaluator. No vectors of shell pointers or grid values are materialized.
    /// Batch fields use reserve_exact and the outer collection is indexed.
    pub(crate) fn for_grid(
        basis: &NaoBasis,
        grid: &NaoGrid,
        tolerance: f64,
        order: DerivativeOrder,
    ) -> Option<Self> {
        let fields = match order {
            DerivativeOrder::Value => 1,
            DerivativeOrder::Gradient => 4,
            DerivativeOrder::Hessian => 10,
        };
        let mut layout = Self {
            bytes: size_of::<GridAoCache>(),
            max_active: 0,
            max_points: 0,
        };
        for batch in grid.batches() {
            let rows = shells_for_batch(basis, batch, tolerance)
                .try_fold(0usize, |n, s| n.checked_add(s.component_count()))?;
            let payload = rows
                .checked_mul(batch.len())?
                .checked_mul(fields)?
                .checked_mul(size_of::<f64>())?;
            let indices = rows.checked_mul(size_of::<usize>())?;
            layout.bytes = layout
                .bytes
                .checked_add(size_of::<BatchValues>())?
                .checked_add(payload)?
                .checked_add(indices)?;
            layout.max_active = layout.max_active.max(rows);
            layout.max_points = layout.max_points.max(batch.len());
        }
        Some(layout)
    }
}

impl GridAoCache {
    /// Count reserved elements, including the backing memory kept after
    /// truncation. This independently checks the preflight against the
    /// allocator-facing capacities before subsequent large allocations.
    pub(crate) fn allocation_bytes(&self) -> Option<usize> {
        let mut bytes = size_of::<Self>().checked_add(
            self.batches
                .capacity()
                .checked_mul(size_of::<BatchValues>())?,
        )?;
        for batch in &self.batches {
            bytes = bytes.checked_add(
                batch
                    .active_orbitals
                    .capacity()
                    .checked_mul(size_of::<usize>())?,
            )?;
            for field in [
                &batch.values,
                &batch.gradient_x,
                &batch.gradient_y,
                &batch.gradient_z,
            ]
            .into_iter()
            .chain(&batch.hessian)
            {
                bytes = bytes.checked_add(field.capacity().checked_mul(size_of::<f64>())?)?;
            }
        }
        Some(bytes)
    }

    /// The optional force cache holds ten f64 fields per AO and grid point.
    /// Keep the original factor of two for capacity headroom. Also allow all
    /// active indices, batch records and per-worker screened-shell lists.
    /// Use the same bound at SCF handoff and at the later force evaluation.
    pub(crate) fn hessian_cache_bound_bytes(orbitals: usize, grid: &NaoGrid) -> Option<usize> {
        let batches = grid.batches().len();
        let data = orbitals
            .checked_mul(grid.len())?
            .checked_mul(10 * size_of::<f64>())?;
        let batch =
            size_of::<BatchValues>().checked_add(orbitals.checked_mul(size_of::<usize>())?)?;
        let workers = rayon::current_num_threads().min(batches);
        let shell_lists = workers
            .checked_mul(orbitals.max(4))?
            .checked_mul(size_of::<usize>())?;
        size_of::<Self>()
            .checked_add(data)?
            .checked_add(batch.checked_mul(batches)?)?
            .checked_add(shell_lists)?
            .checked_mul(2)
    }
}
