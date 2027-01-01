//! Bounded, deterministic Rayon contraction of nuclear-gradient batches.

use ndarray::Array2;
use rayon::prelude::*;

use crate::numeric::blas_threads::SingleThreadedBlas;

use super::grid::{molecular_grid::GridBatch, partition_derivative::ParentPartitionGradient};
use super::NaoGrid;

/// Keep the original accumulation order on one worker. With multiple workers,
/// each batch owns only an atom-by-three partial and workers reuse partition
/// scratch. The final merge follows grid order, independent of scheduling.
/// BLAS is capped once outside the parallel region, never inside workers.
pub(crate) fn contract_gradient_batches<F>(
    grid: &NaoGrid,
    centers: &[[f64; 3]],
    contract: F,
) -> Array2<f64>
where
    F: Fn(usize, &GridBatch, &mut ParentPartitionGradient<'_>, &mut Array2<f64>) + Sync,
{
    let mut gradient = Array2::zeros((centers.len(), 3));
    if rayon::current_num_threads() == 1 {
        let mut partition = ParentPartitionGradient::new(centers);
        for (index, batch) in grid.batches().iter().enumerate() {
            contract(index, batch, &mut partition, &mut gradient);
        }
        return gradient;
    }
    let _blas = SingleThreadedBlas::acquire();
    let parts: Vec<_> = grid
        .batches()
        .par_iter()
        .enumerate()
        .map_init(
            || ParentPartitionGradient::new(centers),
            |partition, (index, batch)| {
                let mut part = Array2::zeros((centers.len(), 3));
                contract(index, batch, partition, &mut part);
                part
            },
        )
        .collect();
    for part in parts {
        gradient += &part;
    }
    gradient
}
