//! Reusable memory-aware transformation of packed AO electron-repulsion integrals.
//!
//! The implementation transforms two orbital indices at a time. Every row of
//! the eightfold packed ERI array is expanded into one symmetric AO matrix.
//! Its two indices are transformed with a symmetric BLAS multiply followed by
//! a general BLAS multiply. The half-transformed rows remain in packed AO-pair
//! form and the same operation is then applied to the other index pair.
//!
//! This formulation preserves AO permutational symmetry, avoids a dense
//! four-index AO tensor, and keeps all fifth-order work inside tuned BLAS
//! kernels. Only the requested molecular-orbital block is constructed.

use std::{marker::PhantomData, ops::Range};

use anyhow::{anyhow, bail, Result};
use ndarray::{Array2, Array4};
use rayon::prelude::*;

use crate::molecule_integrals::PackedAoEri;
use crate::numeric::memory::{array_bytes, default_max_memory_mb, MemoryBudget};
use crate::numeric::tensor_contractions::SymmetricBilinearWorkspace;

/// Transforms a selected four-index AO ERI block to molecular orbitals.
///
/// The returned tensor has first, second, third, fourth index ordering and
/// contains chemists-notation integrals. Each range selects columns from the
/// common coefficient matrix. Occupied, virtual, frozen-core, active-space,
/// and response-method blocks can therefore share this implementation.
pub fn transform_ao_eri_block(
    ao_eris: &PackedAoEri,
    coefficients: &Array2<f64>,
    first: Range<usize>,
    second: Range<usize>,
    third: Range<usize>,
    fourth: Range<usize>,
) -> Result<Array4<f64>> {
    transform_ao_eri_block_with_memory(
        ao_eris,
        coefficients,
        first,
        second,
        third,
        fourth,
        default_max_memory_mb(),
    )
}

/// Transforms a selected AO ERI block under an explicit memory budget.
///
/// The output tensor is always retained in core. The half-transformed AO
/// pair matrix is retained only when it and the worker scratch areas fit.
/// Otherwise the same contraction is accumulated in AO-pair tiles.
pub fn transform_ao_eri_block_with_memory(
    ao_eris: &PackedAoEri,
    coefficients: &Array2<f64>,
    first: Range<usize>,
    second: Range<usize>,
    third: Range<usize>,
    fourth: Range<usize>,
    max_memory_mb: usize,
) -> Result<Array4<f64>> {
    transform_ao_eri_pairs_with_memory(
        ao_eris,
        (coefficients, first, second),
        (coefficients, third, fourth),
        MemoryBudget::from_megabytes(max_memory_mb)?,
        0,
    )
}

/// Transform `(pq|rs)` with one coefficient matrix per orbital pair. The two
/// matrices share the AO basis but can have different orbital counts, as in
/// unrestricted MP2. Using independent column ranges avoids concatenating the
/// spin matrices. The returned array is in chemists' order, in Hartree.
///
/// `resident_bytes` covers caller-owned arrays that remain live throughout
/// the transform. Charge them once, in bytes, in both full and tiled plans.
/// The public single-matrix entry point retains its workspace-only budget.
pub(crate) fn transform_ao_eri_pairs_with_memory(
    ao_eris: &PackedAoEri,
    (left, first, second): (&Array2<f64>, Range<usize>, Range<usize>),
    (right, third, fourth): (&Array2<f64>, Range<usize>, Range<usize>),
    budget: MemoryBudget,
    resident_bytes: usize,
) -> Result<Array4<f64>> {
    let number_of_aos = left.nrows();
    if number_of_aos == 0 || left.ncols() == 0 || right.ncols() == 0 {
        bail!("AO-to-MO transformation requires a nonempty coefficient matrix");
    }
    if ao_eris.number_of_aos() != number_of_aos || right.nrows() != number_of_aos {
        bail!("AO ERIs and molecular-orbital coefficients do not match");
    }
    validate_orbital_range(&first, left.ncols(), "first")?;
    validate_orbital_range(&second, left.ncols(), "second")?;
    validate_orbital_range(&third, right.ncols(), "third")?;
    validate_orbital_range(&fourth, right.ncols(), "fourth")?;

    let first_orbitals = first.end - first.start;
    let second_orbitals = second.end - second.start;
    let third_orbitals = third.end - third.start;
    let fourth_orbitals = fourth.end - fourth.start;
    let first_mo_pairs = first_orbitals
        .checked_mul(second_orbitals)
        .ok_or_else(|| anyhow!("AO-to-MO first orbital pair count overflow"))?;
    let second_mo_pairs = third_orbitals
        .checked_mul(fourth_orbitals)
        .ok_or_else(|| anyhow!("AO-to-MO second orbital pair count overflow"))?;
    let number_of_ao_pairs = number_of_aos
        .checked_add(1)
        .and_then(|n| n.checked_mul(number_of_aos))
        .ok_or_else(|| anyhow!("AO pair count overflow"))?
        / 2;

    let output_elements = first_mo_pairs
        .checked_mul(second_mo_pairs)
        .ok_or_else(|| anyhow!("AO-to-MO output size overflow"))?;
    let output_bytes = array_bytes::<f64>(output_elements)
        .ok_or_else(|| anyhow!("AO-to-MO output byte count overflow"))?;
    let resident_and_output = resident_bytes
        .checked_add(output_bytes)
        .ok_or_else(|| anyhow!("AO-to-MO resident and output byte count overflow"))?;
    if resident_and_output > budget.max_bytes() {
        bail!(
            "AO-to-MO result requires {output_bytes} bytes alongside {resident_bytes} resident bytes, exceeding max_memory_mb = {} MiB",
            budget.max_memory_mb()
        );
    }
    let coefficient_elements = number_of_aos
        .checked_mul(
            first_orbitals
                .checked_add(second_orbitals)
                .and_then(|sum| sum.checked_add(third_orbitals))
                .and_then(|sum| sum.checked_add(fourth_orbitals))
                .ok_or_else(|| anyhow!("AO-to-MO coefficient size overflow"))?,
        )
        .ok_or_else(|| anyhow!("AO-to-MO coefficient size overflow"))?;
    let coefficient_bytes = array_bytes::<f64>(coefficient_elements)
        .ok_or_else(|| anyhow!("AO-to-MO coefficient byte count overflow"))?;
    let shared_bytes = resident_and_output
        .checked_add(coefficient_bytes)
        .ok_or_else(|| anyhow!("AO-to-MO shared storage size overflow"))?;
    if shared_bytes > budget.max_bytes() {
        bail!("AO-to-MO resident arrays, output and coefficient copies require {shared_bytes} bytes, exceeding max_memory_mb = {} MiB", budget.max_memory_mb());
    }
    let half_elements = first_mo_pairs
        .checked_mul(number_of_ao_pairs)
        .ok_or_else(|| anyhow!("AO-to-MO half-transform size overflow"))?;
    let half_bytes = array_bytes::<f64>(half_elements)
        .ok_or_else(|| anyhow!("AO-to-MO half-transform byte count overflow"))?;

    // The two half-transform stages execute sequentially, so the larger of
    // their worker workspaces determines simultaneous private storage.
    let first_fixed_elements = number_of_ao_pairs
        .checked_add(number_of_aos * number_of_aos)
        .and_then(|sum| sum.checked_add(number_of_aos * first_orbitals.min(second_orbitals)))
        .and_then(|sum| sum.checked_add(first_mo_pairs))
        .ok_or_else(|| anyhow!("AO-to-MO worker scratch size overflow"))?;
    let second_fixed_elements = number_of_aos
        .checked_mul(number_of_aos)
        .and_then(|sum| sum.checked_add(number_of_aos * third_orbitals.min(fourth_orbitals)))
        .and_then(|sum| sum.checked_add(second_mo_pairs))
        .ok_or_else(|| anyhow!("AO-to-MO worker scratch size overflow"))?;
    let fixed_worker_bytes = array_bytes::<f64>(first_fixed_elements.max(second_fixed_elements))
        .ok_or_else(|| anyhow!("AO-to-MO worker scratch byte count overflow"))?;
    let in_core_shared_bytes = shared_bytes
        .checked_add(half_bytes)
        .ok_or_else(|| anyhow!("AO-to-MO in-core memory size overflow"))?;
    // tile_length always returns at least one pair. Reserve that minimum
    // for every active worker before deciding that the in-core path fits.
    let tile_bytes_per_pair = array_bytes::<f64>(first_mo_pairs)
        .ok_or_else(|| anyhow!("AO-to-MO tile byte count overflow"))?;
    let minimum_worker_bytes = fixed_worker_bytes
        .checked_add(tile_bytes_per_pair)
        .ok_or_else(|| anyhow!("AO-to-MO minimum worker size overflow"))?;
    let requested_workers = rayon::current_num_threads().max(1);
    let active_workers = budget.affordable_workers(
        requested_workers,
        in_core_shared_bytes,
        minimum_worker_bytes,
    );
    let in_core = in_core_shared_bytes
        .checked_add(minimum_worker_bytes.saturating_mul(active_workers))
        .is_some_and(|required| required <= budget.max_bytes());

    // Copy only selected columns, after accounting for the storage above.
    let first_coefficients = coefficient_block(left, &first);
    let second_coefficients = coefficient_block(left, &second);
    let third_coefficients = coefficient_block(right, &third);
    let fourth_coefficients = coefficient_block(right, &fourth);
    if !in_core {
        return transform_ao_eri_block_blocked(
            ao_eris,
            &first_coefficients,
            &second_coefficients,
            &third_coefficients,
            &fourth_coefficients,
            number_of_aos,
            first_orbitals,
            second_orbitals,
            third_orbitals,
            fourth_orbitals,
            first_mo_pairs,
            second_mo_pairs,
            number_of_ao_pairs,
            shared_bytes,
            budget,
        );
    }

    let ao_pair_block_size = budget.tile_length(
        number_of_ao_pairs,
        tile_bytes_per_pair,
        active_workers,
        in_core_shared_bytes,
        fixed_worker_bytes,
        PREFERRED_AO_PAIR_BLOCK_SIZE,
    );

    // Keep the established one-worker path completely unchanged. Small
    // transformations also remain serial because scheduling them would cost
    // more than the contractions themselves. Multiple workers use private
    // BLAS workspaces and write only disjoint output elements.
    let first_pass_flops =
        symmetric_bilinear_flop_estimate(number_of_aos, first_orbitals, second_orbitals)
            .saturating_mul(number_of_ao_pairs);
    let second_pass_flops =
        symmetric_bilinear_flop_estimate(number_of_aos, third_orbitals, fourth_orbitals)
            .saturating_mul(first_mo_pairs);
    if active_workers > 1
        && first_pass_flops.saturating_add(second_pass_flops) >= MINIMUM_PARALLEL_TRANSFORM_FLOPS
    {
        return transform_ao_eri_block_parallel(
            ao_eris,
            &first_coefficients,
            &second_coefficients,
            &third_coefficients,
            &fourth_coefficients,
            number_of_aos,
            first_orbitals,
            second_orbitals,
            third_orbitals,
            fourth_orbitals,
            first_mo_pairs,
            second_mo_pairs,
            number_of_ao_pairs,
            ao_pair_block_size,
            active_workers,
        );
    }

    let mut ao_pair_row = vec![0.0; number_of_ao_pairs];
    let mut symmetric_ao_matrix = Array2::<f64>::zeros((number_of_aos, number_of_aos));

    // MO pairs are rows of the half-transformed array. The second pass thus
    // reads complete packed AO-pair vectors contiguously. AO pairs are first
    // accumulated in a small cache-resident block and then transposed into
    // those rows. This avoids one distant write for every transformed value.
    let mut half_transformed = Array2::<f64>::zeros((first_mo_pairs, number_of_ao_pairs));
    let mut first_workspace =
        SymmetricBilinearWorkspace::new(number_of_aos, first_orbitals, second_orbitals)?;
    let mut first_result = Array2::<f64>::zeros((first_orbitals, second_orbitals));
    let mut transformed_block = vec![0.0; ao_pair_block_size * first_mo_pairs];

    for block_start in (0..number_of_ao_pairs).step_by(ao_pair_block_size) {
        let block_end = (block_start + ao_pair_block_size).min(number_of_ao_pairs);
        let block_pairs = block_end - block_start;

        for local_pair in 0..block_pairs {
            let ao_pair = block_start + local_pair;
            ao_eris.unpack_pair_row_into(ao_pair, &mut ao_pair_row);
            expand_ao_pair_matrix(&ao_pair_row, number_of_aos, &mut symmetric_ao_matrix);
            first_workspace.evaluate(
                symmetric_ao_matrix.view(),
                first_coefficients.view(),
                second_coefficients.view(),
                &mut first_result,
            )?;

            let transformed_values = first_result
                .as_slice()
                .ok_or_else(|| anyhow!("first transformed orbital-pair block is not contiguous"))?;
            let buffer_start = local_pair * first_mo_pairs;
            transformed_block[buffer_start..buffer_start + first_mo_pairs]
                .copy_from_slice(transformed_values);
        }

        let half_values = half_transformed
            .as_slice_mut()
            .ok_or_else(|| anyhow!("half-transformed ERI matrix is not contiguous"))?;
        for mo_pair in 0..first_mo_pairs {
            let output_start = mo_pair * number_of_ao_pairs + block_start;
            let output = &mut half_values[output_start..output_start + block_pairs];
            for (local_pair, value) in output.iter_mut().enumerate() {
                *value = transformed_block[local_pair * first_mo_pairs + mo_pair];
            }
        }
    }

    // Release first-half scratch before allocating the second workspace. This
    // keeps the live serial working set consistent with the memory plan.
    drop(ao_pair_row);
    drop(first_workspace);
    drop(first_result);
    drop(transformed_block);

    // The remaining AO pair is transformed from each contiguous half row.
    // Scratch matrices are allocated once and overwritten by every BLAS call.
    let mut second_workspace =
        SymmetricBilinearWorkspace::new(number_of_aos, third_orbitals, fourth_orbitals)?;
    let mut second_result = Array2::<f64>::zeros((third_orbitals, fourth_orbitals));
    let mut transformed = vec![0.0; first_mo_pairs * second_mo_pairs];

    for first_pair in 0..first_mo_pairs {
        let half_row = half_transformed.row(first_pair);
        let half_row_values = half_row
            .as_slice()
            .ok_or_else(|| anyhow!("half-transformed AO-pair row is not contiguous"))?;
        expand_ao_pair_matrix(half_row_values, number_of_aos, &mut symmetric_ao_matrix);
        second_workspace.evaluate(
            symmetric_ao_matrix.view(),
            third_coefficients.view(),
            fourth_coefficients.view(),
            &mut second_result,
        )?;
        let second_values = second_result
            .as_slice()
            .ok_or_else(|| anyhow!("second transformed orbital-pair block is not contiguous"))?;
        let output_start = first_pair * second_mo_pairs;
        transformed[output_start..output_start + second_mo_pairs].copy_from_slice(second_values);
    }

    Array4::from_shape_vec(
        (
            first_orbitals,
            second_orbitals,
            third_orbitals,
            fourth_orbitals,
        ),
        transformed,
    )
    .map_err(|error| anyhow!("could not shape transformed MO ERI block: {error}"))
}

/// Small transformations are faster without Rayon scheduling and extra scratch.
const MINIMUM_PARALLEL_TRANSFORM_FLOPS: usize = 5_000_000;

/// Number of AO-pair columns transformed before writing one cache-local block.
const PREFERRED_AO_PAIR_BLOCK_SIZE: usize = 32;

/// Accumulates the second half transformation one AO-pair tile at a time.
///
/// This path trades additional BLAS calls for bounded storage. It is selected
/// only when the complete half-transformed matrix would exceed max_memory_mb.
#[allow(clippy::too_many_arguments)]
fn transform_ao_eri_block_blocked(
    ao_eris: &PackedAoEri,
    first_coefficients: &Array2<f64>,
    second_coefficients: &Array2<f64>,
    third_coefficients: &Array2<f64>,
    fourth_coefficients: &Array2<f64>,
    number_of_aos: usize,
    first_orbitals: usize,
    second_orbitals: usize,
    third_orbitals: usize,
    fourth_orbitals: usize,
    first_mo_pairs: usize,
    second_mo_pairs: usize,
    number_of_ao_pairs: usize,
    base_shared_bytes: usize,
    budget: MemoryBudget,
) -> Result<Array4<f64>> {
    let pair_component_bytes = array_bytes::<(usize, usize)>(number_of_ao_pairs)
        .ok_or_else(|| anyhow!("AO-to-MO pair-component byte count overflow"))?;

    // One matrix buffer is reused by both halves. Both BLAS workspaces remain
    // allocated, while result buffers are small and avoid repeated allocation.
    let fixed_elements = number_of_ao_pairs
        .checked_add(number_of_aos * number_of_aos)
        .and_then(|sum| sum.checked_add(number_of_aos * first_orbitals.min(second_orbitals)))
        .and_then(|sum| sum.checked_add(first_mo_pairs))
        .and_then(|sum| sum.checked_add(number_of_aos * third_orbitals.min(fourth_orbitals)))
        .and_then(|sum| sum.checked_add(second_mo_pairs))
        .ok_or_else(|| anyhow!("blocked AO-to-MO scratch size overflow"))?;
    let fixed_bytes = array_bytes::<f64>(fixed_elements)
        .ok_or_else(|| anyhow!("blocked AO-to-MO scratch byte count overflow"))?;
    let shared_bytes = base_shared_bytes
        .checked_add(pair_component_bytes)
        .ok_or_else(|| anyhow!("blocked AO-to-MO shared byte count overflow"))?;
    let bytes_per_pair = array_bytes::<f64>(first_mo_pairs)
        .ok_or_else(|| anyhow!("blocked AO-to-MO tile byte count overflow"))?;
    let block_size = budget.tile_length(
        number_of_ao_pairs,
        bytes_per_pair,
        1,
        shared_bytes,
        fixed_bytes,
        PREFERRED_AO_PAIR_BLOCK_SIZE,
    );
    let required_bytes = shared_bytes
        .checked_add(fixed_bytes)
        .and_then(|sum| sum.checked_add(bytes_per_pair.saturating_mul(block_size)))
        .ok_or_else(|| anyhow!("blocked AO-to-MO memory size overflow"))?;
    if required_bytes > budget.max_bytes() {
        bail!(
            "AO-to-MO transformation needs at least {} MiB of working memory but max_memory_mb is {}",
            required_bytes.div_ceil(1024 * 1024),
            budget.max_memory_mb()
        );
    }

    let pair_components = ao_pair_components(number_of_aos);
    let mut ao_pair_row = vec![0.0; number_of_ao_pairs];
    let mut symmetric_ao_matrix = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    let mut first_workspace =
        SymmetricBilinearWorkspace::new(number_of_aos, first_orbitals, second_orbitals)?;
    let mut first_result = Array2::<f64>::zeros((first_orbitals, second_orbitals));
    let mut second_workspace =
        SymmetricBilinearWorkspace::new(number_of_aos, third_orbitals, fourth_orbitals)?;
    let mut second_result = Array2::<f64>::zeros((third_orbitals, fourth_orbitals));
    let mut transformed_block = vec![0.0; block_size * first_mo_pairs];
    let mut transformed = vec![0.0; first_mo_pairs * second_mo_pairs];

    for block_start in (0..number_of_ao_pairs).step_by(block_size) {
        let block_end = (block_start + block_size).min(number_of_ao_pairs);
        let block_pairs = block_end - block_start;

        for local_pair in 0..block_pairs {
            let ao_pair = block_start + local_pair;
            ao_eris.unpack_pair_row_into(ao_pair, &mut ao_pair_row);
            expand_ao_pair_matrix(&ao_pair_row, number_of_aos, &mut symmetric_ao_matrix);
            first_workspace.evaluate(
                symmetric_ao_matrix.view(),
                first_coefficients.view(),
                second_coefficients.view(),
                &mut first_result,
            )?;
            let values = first_result
                .as_slice()
                .ok_or_else(|| anyhow!("blocked first transformed block is not contiguous"))?;
            let start = local_pair * first_mo_pairs;
            transformed_block[start..start + first_mo_pairs].copy_from_slice(values);
        }

        for first_pair in 0..first_mo_pairs {
            symmetric_ao_matrix.fill(0.0);
            for local_pair in 0..block_pairs {
                let (larger, smaller) = pair_components[block_start + local_pair];
                let value = transformed_block[local_pair * first_mo_pairs + first_pair];
                symmetric_ao_matrix[(larger, smaller)] = value;
                symmetric_ao_matrix[(smaller, larger)] = value;
            }
            second_workspace.evaluate(
                symmetric_ao_matrix.view(),
                third_coefficients.view(),
                fourth_coefficients.view(),
                &mut second_result,
            )?;
            let values = second_result
                .as_slice()
                .ok_or_else(|| anyhow!("blocked second transformed block is not contiguous"))?;
            let output_start = first_pair * second_mo_pairs;
            for (output, value) in transformed[output_start..output_start + second_mo_pairs]
                .iter_mut()
                .zip(values)
            {
                *output += value;
            }
        }
    }

    Array4::from_shape_vec(
        (
            first_orbitals,
            second_orbitals,
            third_orbitals,
            fourth_orbitals,
        ),
        transformed,
    )
    .map_err(|error| anyhow!("could not shape blocked transformed MO ERI block: {error}"))
}

/// Lists lower-triangular AO pairs in packed-integral order.
fn ao_pair_components(number_of_aos: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(number_of_aos * (number_of_aos + 1) / 2);
    for larger in 0..number_of_aos {
        for smaller in 0..=larger {
            pairs.push((larger, smaller));
        }
    }
    pairs
}
/// Performs the same two half transformations with independent Rayon work.
#[allow(clippy::too_many_arguments)]
fn transform_ao_eri_block_parallel(
    ao_eris: &PackedAoEri,
    first_coefficients: &Array2<f64>,
    second_coefficients: &Array2<f64>,
    third_coefficients: &Array2<f64>,
    fourth_coefficients: &Array2<f64>,
    number_of_aos: usize,
    first_orbitals: usize,
    second_orbitals: usize,
    third_orbitals: usize,
    fourth_orbitals: usize,
    first_mo_pairs: usize,
    second_mo_pairs: usize,
    number_of_ao_pairs: usize,
    block_size: usize,
    active_workers: usize,
) -> Result<Array4<f64>> {
    let mut half_transformed = Array2::<f64>::zeros((first_mo_pairs, number_of_ao_pairs));
    let block_count = number_of_ao_pairs.div_ceil(block_size);

    // Each task owns a distinct AO-pair column block. Rows are shared only in
    // the address space: no two tasks write the same scalar element.
    {
        let half_values = half_transformed
            .as_slice_mut()
            .ok_or_else(|| anyhow!("half-transformed ERI matrix is not contiguous"))?;
        let writer =
            ParallelHalfTransformWriter::new(half_values, first_mo_pairs, number_of_ao_pairs);
        let worker_tasks = active_workers.min(block_count).max(1);
        (0..worker_tasks).into_par_iter().try_for_each(|task| {
            let mut worker = FirstHalfTransformWorker::new(
                number_of_aos,
                number_of_ao_pairs,
                first_orbitals,
                second_orbitals,
                first_mo_pairs,
                block_size,
            );
            for block in (task..block_count).step_by(worker_tasks) {
                let block_start = block * block_size;
                let block_end = (block_start + block_size).min(number_of_ao_pairs);
                worker.transform_block(
                    ao_eris,
                    first_coefficients,
                    second_coefficients,
                    block_start,
                    block_end,
                    &writer,
                )?;
            }
            Ok::<(), anyhow::Error>(())
        })?;
    }

    // Rows of both arrays are contiguous and independent. A worker therefore
    // reads one complete half-transformed AO-pair row and writes one complete
    // final MO-pair row without synchronization.
    let half_values = half_transformed
        .as_slice()
        .ok_or_else(|| anyhow!("half-transformed ERI matrix is not contiguous"))?;
    let mut transformed = vec![0.0; first_mo_pairs * second_mo_pairs];
    let rows_per_task = first_mo_pairs.div_ceil(active_workers).max(1);
    half_values
        .par_chunks(rows_per_task * number_of_ao_pairs)
        .zip(transformed.par_chunks_mut(rows_per_task * second_mo_pairs))
        .try_for_each(|(half_rows, output_rows)| {
            let mut worker =
                SecondHalfTransformWorker::new(number_of_aos, third_orbitals, fourth_orbitals);
            for (half_row, output) in half_rows
                .chunks(number_of_ao_pairs)
                .zip(output_rows.chunks_mut(second_mo_pairs))
            {
                worker.transform_row(half_row, third_coefficients, fourth_coefficients, output)?;
            }
            Ok::<(), anyhow::Error>(())
        })?;

    Array4::from_shape_vec(
        (
            first_orbitals,
            second_orbitals,
            third_orbitals,
            fourth_orbitals,
        ),
        transformed,
    )
    .map_err(|error| anyhow!("could not shape transformed MO ERI block: {error}"))
}

/// Reusable scratch for one worker in the first half transformation.
struct FirstHalfTransformWorker {
    ao_pair_row: Vec<f64>,
    symmetric_ao_matrix: Array2<f64>,
    workspace: SymmetricBilinearWorkspace,
    result: Array2<f64>,
    transformed_block: Vec<f64>,
    first_mo_pairs: usize,
}

impl FirstHalfTransformWorker {
    fn new(
        number_of_aos: usize,
        number_of_ao_pairs: usize,
        first_orbitals: usize,
        second_orbitals: usize,
        first_mo_pairs: usize,
        block_size: usize,
    ) -> Self {
        Self {
            ao_pair_row: vec![0.0; number_of_ao_pairs],
            symmetric_ao_matrix: Array2::zeros((number_of_aos, number_of_aos)),
            workspace: SymmetricBilinearWorkspace::new(
                number_of_aos,
                first_orbitals,
                second_orbitals,
            )
            .expect("validated AO-to-MO dimensions must form a workspace"),
            result: Array2::zeros((first_orbitals, second_orbitals)),
            transformed_block: vec![0.0; block_size * first_mo_pairs],
            first_mo_pairs,
        }
    }

    fn transform_block(
        &mut self,
        ao_eris: &PackedAoEri,
        first_coefficients: &Array2<f64>,
        second_coefficients: &Array2<f64>,
        block_start: usize,
        block_end: usize,
        writer: &ParallelHalfTransformWriter<'_>,
    ) -> Result<()> {
        let block_pairs = block_end - block_start;
        for local_pair in 0..block_pairs {
            let ao_pair = block_start + local_pair;
            ao_eris.unpack_pair_row_into(ao_pair, &mut self.ao_pair_row);
            expand_ao_pair_matrix(
                &self.ao_pair_row,
                self.symmetric_ao_matrix.nrows(),
                &mut self.symmetric_ao_matrix,
            );
            self.workspace.evaluate(
                self.symmetric_ao_matrix.view(),
                first_coefficients.view(),
                second_coefficients.view(),
                &mut self.result,
            )?;

            let values = self
                .result
                .as_slice()
                .ok_or_else(|| anyhow!("first transformed orbital-pair block is not contiguous"))?;
            let start = local_pair * self.first_mo_pairs;
            self.transformed_block[start..start + self.first_mo_pairs].copy_from_slice(values);
        }
        writer.write_block(
            block_start,
            block_pairs,
            &self.transformed_block[..block_pairs * self.first_mo_pairs],
        );
        Ok(())
    }
}

/// Reusable scratch for one worker in the second half transformation.
struct SecondHalfTransformWorker {
    number_of_aos: usize,
    symmetric_ao_matrix: Array2<f64>,
    workspace: SymmetricBilinearWorkspace,
    result: Array2<f64>,
}

impl SecondHalfTransformWorker {
    fn new(number_of_aos: usize, third_orbitals: usize, fourth_orbitals: usize) -> Self {
        Self {
            number_of_aos,
            symmetric_ao_matrix: Array2::zeros((number_of_aos, number_of_aos)),
            workspace: SymmetricBilinearWorkspace::new(
                number_of_aos,
                third_orbitals,
                fourth_orbitals,
            )
            .expect("validated AO-to-MO dimensions must form a workspace"),
            result: Array2::zeros((third_orbitals, fourth_orbitals)),
        }
    }

    fn transform_row(
        &mut self,
        half_row: &[f64],
        third_coefficients: &Array2<f64>,
        fourth_coefficients: &Array2<f64>,
        output: &mut [f64],
    ) -> Result<()> {
        expand_ao_pair_matrix(half_row, self.number_of_aos, &mut self.symmetric_ao_matrix);
        self.workspace.evaluate(
            self.symmetric_ao_matrix.view(),
            third_coefficients.view(),
            fourth_coefficients.view(),
            &mut self.result,
        )?;
        output.copy_from_slice(
            self.result.as_slice().ok_or_else(|| {
                anyhow!("second transformed orbital-pair block is not contiguous")
            })?,
        );
        Ok(())
    }
}

/// Exclusive row-major storage exposed as disjoint AO-pair column blocks.
struct ParallelHalfTransformWriter<'a> {
    pointer: *mut f64,
    rows: usize,
    columns: usize,
    exclusive_borrow: PhantomData<&'a mut [f64]>,
}

impl<'a> ParallelHalfTransformWriter<'a> {
    fn new(values: &'a mut [f64], rows: usize, columns: usize) -> Self {
        debug_assert_eq!(values.len(), rows * columns);
        Self {
            pointer: values.as_mut_ptr(),
            rows,
            columns,
            exclusive_borrow: PhantomData,
        }
    }

    fn write_block(&self, block_start: usize, block_pairs: usize, values: &[f64]) {
        debug_assert_eq!(values.len(), block_pairs * self.rows);
        debug_assert!(block_start + block_pairs <= self.columns);
        for row in 0..self.rows {
            for local_pair in 0..block_pairs {
                let output = row * self.columns + block_start + local_pair;
                let input = local_pair * self.rows + row;
                // Every Rayon task owns a distinct column interval. The
                // exclusive borrow remains active until all tasks have joined.
                unsafe {
                    self.pointer.add(output).write(*values.get_unchecked(input));
                }
            }
        }
    }
}

// The column-block ownership documented above supplies the guarantee that raw
// pointers cannot express through Rust's type system.
unsafe impl Sync for ParallelHalfTransformWriter<'_> {}
unsafe impl Send for ParallelHalfTransformWriter<'_> {}

/// Estimates the two dense contractions performed by one symmetric evaluation.
fn symmetric_bilinear_flop_estimate(rows: usize, left: usize, right: usize) -> usize {
    let shorter = left.min(right);
    2usize
        .saturating_mul(rows)
        .saturating_mul(rows)
        .saturating_mul(shorter)
        .saturating_add(
            2usize
                .saturating_mul(rows)
                .saturating_mul(left)
                .saturating_mul(right),
        )
}

/// Copies selected coefficient columns into standard row-major storage.
fn coefficient_block(coefficients: &Array2<f64>, range: &Range<usize>) -> Array2<f64> {
    let number_of_aos = coefficients.nrows();
    let number_of_orbitals = range.end - range.start;
    Array2::from_shape_fn((number_of_aos, number_of_orbitals), |(ao, orbital)| {
        coefficients[(ao, range.start + orbital)]
    })
}

/// Expands lower-triangular AO-pair values into a symmetric AO matrix.
fn expand_ao_pair_matrix(values: &[f64], number_of_aos: usize, matrix: &mut Array2<f64>) {
    debug_assert_eq!(values.len(), number_of_aos * (number_of_aos + 1) / 2);
    debug_assert_eq!(matrix.dim(), (number_of_aos, number_of_aos));
    let matrix_values = matrix
        .as_slice_mut()
        .expect("AO-pair expansion requires contiguous matrix storage");
    let mut pair = 0usize;
    for larger in 0..number_of_aos {
        for smaller in 0..=larger {
            let value = values[pair];
            matrix_values[larger * number_of_aos + smaller] = value;
            matrix_values[smaller * number_of_aos + larger] = value;
            pair += 1;
        }
    }
}

/// Rejects empty or out-of-bounds orbital selections before allocation.
fn validate_orbital_range(range: &Range<usize>, number_of_mos: usize, label: &str) -> Result<()> {
    if range.start >= range.end {
        bail!("AO-to-MO {label} orbital range must be nonempty");
    }
    if range.end > number_of_mos {
        bail!("AO-to-MO {label} orbital range exceeds the coefficient matrix");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keep a sub-MiB remainder in bytes. Here 384 bytes cover the output
    /// and copied columns exactly, leaving no room for one worker and tile.
    #[test]
    fn caller_storage_must_leave_room_for_scratch_and_a_pair_tile() {
        let packed = PackedAoEri::zeros(4);
        let coefficients = Array2::eye(4);
        let budget = MemoryBudget::from_megabytes(1).unwrap();
        let run = |resident| {
            transform_ao_eri_pairs_with_memory(
                &packed,
                (&coefficients, 0..2, 2..4),
                (&coefficients, 0..2, 2..4),
                budget,
                resident,
            )
        };
        assert!(run(budget.max_bytes() - 384)
            .unwrap_err()
            .to_string()
            .contains("working memory"));
        assert!(run(budget.max_bytes() - 4096).is_ok());
        assert!(run(usize::MAX)
            .unwrap_err()
            .to_string()
            .contains("overflow"));
    }

    #[test]
    fn blocked_and_in_core_transformations_agree() {
        let nao = 10usize;
        let tensor = Array4::from_shape_fn((nao, nao, nao, nao), |(mu, nu, la, si)| {
            let pair_one = mu.max(nu) * (mu.max(nu) + 1) / 2 + mu.min(nu);
            let pair_two = la.max(si) * (la.max(si) + 1) / 2 + la.min(si);
            1.0 / (1 + pair_one.max(pair_two) + pair_one.min(pair_two)) as f64
        });
        let packed = PackedAoEri::from_tensor(&tensor);
        let coefficients = Array2::eye(nao);
        let in_core =
            transform_ao_eri_block(&packed, &coefficients, 0..5, 0..4, 5..10, 5..10).unwrap();

        let first_coefficients = coefficient_block(&coefficients, &(0..5));
        let second_coefficients = coefficient_block(&coefficients, &(0..4));
        let third_coefficients = coefficient_block(&coefficients, &(5..10));
        let fourth_coefficients = coefficient_block(&coefficients, &(5..10));
        let first_mo_pairs = 20usize;
        let second_mo_pairs = 25usize;
        let number_of_ao_pairs = nao * (nao + 1) / 2;
        let output_bytes = array_bytes::<f64>(first_mo_pairs * second_mo_pairs).unwrap();
        let coefficient_bytes = array_bytes::<f64>(nao * (5 + 4 + 5 + 5)).unwrap();
        let blocked = transform_ao_eri_block_blocked(
            &packed,
            &first_coefficients,
            &second_coefficients,
            &third_coefficients,
            &fourth_coefficients,
            nao,
            5,
            4,
            5,
            5,
            first_mo_pairs,
            second_mo_pairs,
            number_of_ao_pairs,
            output_bytes + coefficient_bytes,
            MemoryBudget::from_megabytes(1).unwrap(),
        )
        .unwrap();

        assert_eq!(in_core.dim(), blocked.dim());
        for (expected, actual) in in_core.iter().zip(blocked.iter()) {
            assert!(
                (expected - actual).abs() < 1.0e-13,
                "blocked AO-to-MO value {actual} differs from in-core value {expected}"
            );
        }
    }
}
