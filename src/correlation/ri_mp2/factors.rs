//! AO-to-MO transformation and Coulomb-metric whitening for RI factors.

use anyhow::{bail, Result};
use ndarray::{s, Array2, ArrayView1, Axis};
use rayon::prelude::*;

use crate::integrals::ri_three_center::PackedThreeCenterIntegrals;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::{array_bytes, MemoryBudget};

use super::metric::CoulombMetricFactor;

/// Accumulate one real transition-density column in unique AO pairs.
/// The weights are ordered (occupied i, virtual a) with a fastest.
/// For Y = C_occ Z C_vir^t, the adjoint of the symmetric AO transform
/// takes Y(mu,mu) once and Y(mu,nu)+Y(nu,mu) for each off-diagonal pair.
/// Different spins add to the same output. Units are those of Z.
pub(crate) fn add_packed_transition_column(
    l: &LinAlg,
    occupied: &Array2<f64>,
    virtuals: &Array2<f64>,
    weights: ArrayView1<'_, f64>,
    out: &mut [f64],
) {
    let n = occupied.nrows();
    debug_assert_eq!(virtuals.nrows(), n);
    debug_assert_eq!(out.len(), n * (n + 1) / 2);
    let z = weights
        .to_owned()
        .into_shape((occupied.ncols(), virtuals.ncols()))
        .expect("occupied-virtual weight dimension");
    let zv = l.matmul_views(z.view(), virtuals.t());
    let y = l.matmul(occupied, &zv);
    for i in 0..n {
        for j in 0..i {
            out[ao_pair_index(i, j)] += y[(i, j)] + y[(j, i)];
        }
        out[ao_pair_index(i, i)] += y[(i, i)];
    }
}

/// Whitened occupied-virtual three-index rows.
pub(crate) struct ActiveOvFactors {
    pub(crate) whitened: Array2<f64>,
}

/// Transforms J(mu nu,P) to J(ia,P), then solves for B(ia,Q).
///
/// These are Eqs. 3 and 4 of Hattig, Hellweg, and Kohn, Phys. Chem. Chem. Phys.
/// 8, 1159 (2006), DOI 10.1039/B515355G. The implementation performs the two AO
/// transforms in large matrix products and applies the Cholesky factor only to
/// the required active occupied-virtual rows.
pub(crate) fn build_active_ov_factors(
    integrals: &PackedThreeCenterIntegrals,
    coefficients: &Array2<f64>,
    active_occupied: &[usize],
    active_virtual: &[usize],
    metric: &CoulombMetricFactor,
    max_memory_mb: usize,
) -> Result<ActiveOvFactors> {
    let raw = transform_three_center_block(
        integrals,
        coefficients,
        active_occupied,
        active_virtual,
        max_memory_mb,
    )?;
    let whitened = metric.whiten_rows(&raw)?;
    Ok(ActiveOvFactors { whitened })
}

/// Transforms a symmetric three-center AO tensor to arbitrary MO pair rows.
pub(crate) fn transform_three_center_block(
    integrals: &PackedThreeCenterIntegrals,
    coefficients: &Array2<f64>,
    left_orbitals: &[usize],
    right_orbitals: &[usize],
    max_memory_mb: usize,
) -> Result<Array2<f64>> {
    let nao = integrals.number_of_aos();
    let naux = integrals.number_of_auxiliaries();
    if coefficients.nrows() != nao {
        bail!("RI three-center integrals and MO coefficients have different AO dimensions");
    }
    if left_orbitals
        .iter()
        .chain(right_orbitals)
        .any(|&mo| mo >= coefficients.ncols())
    {
        bail!("RI three-center transform requested an out-of-range molecular orbital");
    }
    let nleft = left_orbitals.len();
    let nright = right_orbitals.len();
    let first_elements = nleft
        .checked_mul(nao)
        .and_then(|value| value.checked_mul(naux))
        .ok_or_else(|| anyhow::anyhow!("RI first transformation is too large"))?;
    let output_elements = nleft
        .checked_mul(nright)
        .and_then(|value| value.checked_mul(naux))
        .ok_or_else(|| anyhow::anyhow!("RI MO factor block is too large"))?;
    let scratch_elements = nao
        .checked_mul(naux)
        .and_then(|value| value.checked_add(first_elements))
        .and_then(|value| value.checked_add(output_elements))
        .ok_or_else(|| anyhow::anyhow!("RI transformation memory size overflow"))?;
    let required_bytes = array_bytes::<f64>(scratch_elements)
        .ok_or_else(|| anyhow::anyhow!("RI transformation memory size overflow"))?;
    let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
    if required_bytes > budget.max_bytes() {
        bail!(
            "RI three-center transformation requires {:.1} MiB, exceeding max_memory_mb={}. A blocked transformation is required for this calculation",
            required_bytes as f64 / (1024.0 * 1024.0),
            max_memory_mb
        );
    }

    let left = selected_columns(coefficients, left_orbitals);
    let right = selected_columns(coefficients, right_orbitals);
    let linalg = LinAlg::new(Backend::Auto)?;
    let mut first = Array2::<f64>::zeros((nleft * nao, naux));
    let mut ao_auxiliary = Array2::<f64>::zeros((nao, naux));

    // For fixed nu, J(mu nu,P) is one nao by naux matrix. Multiplication by
    // C(mu,i) transforms the first AO index for all auxiliary functions at
    // once. Repeating by nu gives a contiguous i,nu,P intermediate.
    for nu in 0..nao {
        ao_auxiliary
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(16)
            .enumerate()
            .for_each(|(mu, mut target)| {
                let row = integrals.pair_row(ao_pair_index(mu, nu));
                target.assign(&ArrayView1::from(&row[..naux]));
            });
        let transformed = linalg.matmul_views(left.t(), ao_auxiliary.view());
        first
            .axis_chunks_iter_mut(Axis(0), nao)
            .into_par_iter()
            .with_min_len(4)
            .enumerate()
            .for_each(|(i, mut slab)| slab.row_mut(nu).assign(&transformed.row(i)));
    }

    // Each occupied-like index now owns an nao by naux slab. A second matrix
    // product transforms nu to the selected right orbital and leaves P
    // contiguous in the final composite-pair row.
    let mut output = Array2::<f64>::zeros((nleft * nright, naux));
    for i in 0..nleft {
        let slab = first.slice(s![i * nao..(i + 1) * nao, ..]);
        let transformed = linalg.matmul_views(right.t(), slab);
        output
            .slice_mut(s![i * nright..(i + 1) * nright, ..])
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(16)
            .zip(transformed.axis_iter(Axis(0)))
            .for_each(|(mut target, source)| target.assign(&source));
    }
    Ok(output)
}

/// Transforms only the first AO index and retains the second AO explicitly.
///
/// Gradient response contractions need B(p,mu,Q) for occupied, virtual, and
/// frozen orbitals. Retaining this one-index form avoids building a complete
/// four-index fitted MO tensor.
pub(crate) fn transform_three_center_left_to_ao(
    integrals: &PackedThreeCenterIntegrals,
    coefficients: &Array2<f64>,
    left_orbitals: &[usize],
    max_memory_mb: usize,
) -> Result<Array2<f64>> {
    let nao = integrals.number_of_aos();
    let naux = integrals.number_of_auxiliaries();
    if coefficients.nrows() != nao
        || left_orbitals
            .iter()
            .any(|&orbital| orbital >= coefficients.ncols())
    {
        bail!("RI one-index transform has inconsistent orbital dimensions");
    }
    let nleft = left_orbitals.len();
    let rows = nleft
        .checked_mul(nao)
        .ok_or_else(|| anyhow::anyhow!("RI one-index row count overflow"))?;
    let elements = rows
        .checked_mul(naux)
        .ok_or_else(|| anyhow::anyhow!("RI one-index transformation is too large"))?;
    let available = MemoryBudget::from_megabytes(max_memory_mb)?.max_bytes() / 8;
    if nleft == 0 || nao == 0 || naux == 0 {
        return Ok(Array2::zeros((rows, naux)));
    }
    // A prepared transition usually passes every orbital in natural
    // order. In that case the coefficient matrix already has the desired
    // row-major layout. Budget an actual gather for all other cases.
    let borrow = coefficients.is_standard_layout()
        && coefficients.ncols() == nleft
        && left_orbitals.iter().copied().eq(0..nleft);
    let panel_rows = nao
        .checked_add(nleft)
        .ok_or_else(|| anyhow::anyhow!("RI one-index scratch size overflow"))?;
    let room = available
        .saturating_sub(elements)
        .saturating_sub(if borrow { 0 } else { rows });
    if room < panel_rows {
        bail!("RI one-index transformation exceeds max_memory_mb={max_memory_mb} even with one auxiliary column");
    }
    let mut output = Array2::<f64>::zeros((rows, naux));
    let gathered = (!borrow).then(|| selected_columns(coefficients, left_orbitals));
    let selected = gathered.as_ref().unwrap_or(coefficients);
    // Workers own disjoint nu ranges of the final (i,nu,P) tensor.
    // Previously every transformed row survived until a serial scatter
    // into a second tensor of equal size. Here there is only one output
    // and a private AO panel plus an orbital panel per active worker.
    // Tile the auxiliary index too if the caller supplied a tight budget.
    let tasks = rayon::current_num_threads()
        .min(nao)
        .min((room / panel_rows / naux).max(1));
    let batch = nao.div_ceil(tasks);
    let width = naux.min(room / tasks / panel_rows);
    let mut view = output.view_mut().into_shape((nleft, nao, naux))?;
    view.axis_chunks_iter_mut(Axis(1), batch)
        .into_par_iter()
        .enumerate()
        .for_each(|(task, mut chunk)| {
            let mut ao = vec![0.; nao * width];
            let mut mo = vec![0.; nleft * width];
            for (local, mut dest) in chunk.axis_iter_mut(Axis(1)).enumerate() {
                let nu = task * batch + local;
                for start in (0..naux).step_by(width) {
                    let k = width.min(naux - start);
                    for (mu, row) in ao[..nao * k].chunks_exact_mut(k).enumerate() {
                        let src = integrals.pair_row(ao_pair_index(mu, nu));
                        row.copy_from_slice(&src[start..start + k]);
                    }
                    crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed(
                        nao,
                        nleft,
                        k,
                        selected.as_slice().unwrap(),
                        &ao[..nao * k],
                        &mut mo[..nleft * k],
                    );
                    for (mut row, src) in dest
                        .rows_mut()
                        .into_iter()
                        .zip(mo[..nleft * k].chunks_exact(k))
                    {
                        row.as_slice_mut().unwrap()[start..start + k].copy_from_slice(src);
                    }
                }
            }
        });
    Ok(output)
}

/// Transforms the retained AO index of a one-index three-center block.
pub(crate) fn transform_retained_ao_index(
    one_index: ndarray::ArrayView2<'_, f64>,
    number_of_left_orbitals: usize,
    coefficients: &Array2<f64>,
    right_orbitals: &[usize],
) -> Result<Array2<f64>> {
    let nao = coefficients.nrows();
    let naux = one_index.ncols();
    if one_index.nrows() != number_of_left_orbitals * nao
        || right_orbitals
            .iter()
            .any(|&orbital| orbital >= coefficients.ncols())
    {
        bail!("RI retained-index transformation has inconsistent dimensions");
    }
    let right = selected_columns(coefficients, right_orbitals);
    let linalg = LinAlg::new(Backend::Auto)?;
    let mut output = Array2::<f64>::zeros((number_of_left_orbitals * right_orbitals.len(), naux));
    for left in 0..number_of_left_orbitals {
        let slab = one_index.slice(s![left * nao..(left + 1) * nao, ..]);
        let transformed = linalg.matmul_views(right.t(), slab);
        for right_local in 0..right_orbitals.len() {
            output
                .slice_mut(s![left * right_orbitals.len() + right_local, ..])
                .assign(&transformed.slice(s![right_local, ..]));
        }
    }
    Ok(output)
}

fn selected_columns(coefficients: &Array2<f64>, orbitals: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((coefficients.nrows(), orbitals.len()), |(ao, local)| {
        coefficients[(ao, orbitals[local])]
    })
}

#[inline]
fn ao_pair_index(first: usize, second: usize) -> usize {
    let (larger, smaller) = if first >= second {
        (first, second)
    } else {
        (second, first)
    };
    larger * (larger + 1) / 2 + smaller
}

/// A 1 MiB budget fits the output but forces an auxiliary-axis split.
/// Check the final partial tile and a nontrivial gather against literal
/// AO sums. Also exercise the zero-width and pre-allocation error paths.
#[cfg(test)]
#[test]
fn one_index_transform_with_a_tight_budget() -> Result<()> {
    let (n, k) = (13, 764);
    let raw = PackedThreeCenterIntegrals::from_pair_values(
        n,
        k,
        (0..n * (n + 1) / 2 * k)
            .map(|p| ((p * 7) as f64).cos())
            .collect(),
    )?;
    let c = Array2::from_shape_fn((n, n), |(i, j)| ((i * 11 + j) as f64).sin());
    for cols in [(0..n).collect::<Vec<_>>(), (0..n).rev().collect()] {
        let out = transform_three_center_left_to_ao(&raw, &c, &cols, 1)?;
        for (i, &mo) in cols.iter().enumerate() {
            for nu in 0..n {
                for p in 0..k {
                    let value: f64 = (0..n)
                        .map(|mu| c[(mu, mo)] * raw.pair_row(ao_pair_index(mu, nu))[p])
                        .sum();
                    assert!((value - out[(i * n + nu, p)]).abs() < 5e-14);
                }
            }
        }
    }
    assert_eq!(
        transform_three_center_left_to_ao(&raw, &c, &[], 1)?.dim(),
        (0, k)
    );
    assert!(transform_three_center_left_to_ao(&raw, &c, &vec![0; n + 1], 1).is_err());
    Ok(())
}
