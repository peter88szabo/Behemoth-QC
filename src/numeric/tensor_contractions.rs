//! Specialized dense contractions used by molecular-integral transformations.
//!
//! General matrix products already live in the linear-algebra interface. This
//! module adds the symmetric two-sided contraction needed by AO-pair kernels.
//! It is isolated here so correlation methods never call CBLAS directly.

use anyhow::{anyhow, Result};
use ndarray::{Array2, ArrayView2};

#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
use cblas_sys::{
    cblas_dgemm, cblas_dsymm, cblas_dsyr2k, cblas_dsyrk, cblas_sgemm, CblasLeft, CblasLower, CblasNoTrans,
    CblasRowMajor, CblasTrans,
};

/// Minimum multiply-add count at which a small row-major product uses BLAS.
///
/// Shell transformations frequently contain dimensions between one and ten.
/// Calling an external kernel for those products costs more than the arithmetic.
/// Larger f, g, and h pair blocks cross this threshold and can benefit from BLAS.
const SMALL_GEMM_BLAS_THRESHOLD: usize = 4096;

/// Multiplies two contiguous row-major matrices into caller-owned storage.
///
/// The dimensions are left_rows by inner and inner by right_columns. This
/// interface keeps all CBLAS details in the numerical module while allowing
/// integral transformations to reuse flat allocation-free shell buffers.
pub(crate) fn row_major_matrix_product(
    left_rows: usize,
    inner: usize,
    right_columns: usize,
    left: &[f64],
    right: &[f64],
    output: &mut [f64],
) {
    assert_eq!(left.len(), left_rows * inner);
    assert_eq!(right.len(), inner * right_columns);
    assert_eq!(output.len(), left_rows * right_columns);

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    if left_rows * inner * right_columns >= SMALL_GEMM_BLAS_THRESHOLD {
        unsafe {
            cblas_dgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasNoTrans,
                left_rows as i32,
                right_columns as i32,
                inner as i32,
                1.0,
                left.as_ptr(),
                inner as i32,
                right.as_ptr(),
                right_columns as i32,
                0.0,
                output.as_mut_ptr(),
                right_columns as i32,
            );
        }
        return;
    }

    output.fill(0.0);
    for row in 0..left_rows {
        let output_row = row * right_columns;
        for shared in 0..inner {
            let coefficient = left[row * inner + shared];
            if coefficient == 0.0 {
                continue;
            }
            let right_row = shared * right_columns;
            for column in 0..right_columns {
                output[output_row + column] += coefficient * right[right_row + column];
            }
        }
    }
}

/// Multiplies A^T B for contiguous row-major A and B with a common row count.
///
/// ndarray 0.15's BLAS dispatcher falls back for a rectangular transposed
/// operand. Explicit dispatch keeps occupied-orbital projection in BLAS.
pub(crate) fn row_major_matrix_product_left_transposed(
    shared_rows: usize,
    left_columns: usize,
    right_columns: usize,
    left: &[f64],
    right: &[f64],
    output: &mut [f64],
) {
    assert_eq!(left.len(), shared_rows * left_columns);
    assert_eq!(right.len(), shared_rows * right_columns);
    assert_eq!(output.len(), left_columns * right_columns);
    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    if shared_rows * left_columns * right_columns >= SMALL_GEMM_BLAS_THRESHOLD {
        unsafe {
            cblas_dgemm(
                CblasRowMajor, CblasTrans, CblasNoTrans,
                left_columns as i32, right_columns as i32, shared_rows as i32,
                1.0, left.as_ptr(), left_columns as i32,
                right.as_ptr(), right_columns as i32,
                0.0, output.as_mut_ptr(), right_columns as i32,
            );
        }
        return;
    }
    output.fill(0.0);
    for row in 0..left_columns {
        for shared in 0..shared_rows {
            let coefficient = left[shared * left_columns + row];
            for column in 0..right_columns {
                output[row * right_columns + column] +=
                    coefficient * right[shared * right_columns + column];
            }
        }
    }
}

/// Multiplies a row-major matrix by the transpose of another row-major matrix.
///
/// Left has dimensions left_rows by inner. Right has dimensions right_rows by
/// inner. The result therefore has dimensions left_rows by right_rows.
pub(crate) fn row_major_matrix_product_right_transposed(
    left_rows: usize,
    inner: usize,
    right_rows: usize,
    left: &[f64],
    right: &[f64],
    output: &mut [f64],
) {
    assert_eq!(left.len(), left_rows * inner);
    assert_eq!(right.len(), right_rows * inner);
    assert_eq!(output.len(), left_rows * right_rows);

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    if left_rows * inner * right_rows >= SMALL_GEMM_BLAS_THRESHOLD {
        unsafe {
            cblas_dgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                left_rows as i32,
                right_rows as i32,
                inner as i32,
                1.0,
                left.as_ptr(),
                inner as i32,
                right.as_ptr(),
                inner as i32,
                0.0,
                output.as_mut_ptr(),
                right_rows as i32,
            );
        }
        return;
    }

    for row in 0..left_rows {
        for right_row in 0..right_rows {
            let mut value = 0.0;
            let left_offset = row * inner;
            let right_offset = right_row * inner;
            for shared in 0..inner {
                value += left[left_offset + shared] * right[right_offset + shared];
            }
            output[row * right_rows + right_row] = value;
        }
    }
}

/// Adds A B^T + B A^T to a packed global upper triangle, keeping half
/// diagonals for the XC completion convention. Sorted `active` maps local
/// rows to global rows. Only a small output tile is materialized at a time.
pub(crate) fn accumulate_screened_symmetric_product(
    dimension: usize, active: &[u32], inner: usize,
    left: &[f64], right: &[f64], output: &mut [f64],
) {
    accumulate_screened_symmetric_product_with_scratch(
        dimension,
        active,
        inner,
        left,
        right,
        output,
        &mut Vec::new(),
    );
}

/// Reuse one tile for a group of batches. The first GEMM always overwrites
/// the tile, including on an edge, so no reset is needed between calls.
/// The dimensions, AO mapping and half-diagonal convention are the same
/// as in `accumulate_screened_symmetric_product`.
pub(crate) fn accumulate_screened_symmetric_product_with_scratch(
    dimension: usize,
    active: &[u32],
    inner: usize,
    left: &[f64],
    right: &[f64],
    output: &mut [f64],
    scratch: &mut Vec<f64>,
) {
    let n = active.len();
    assert_eq!(left.len(), n * inner);
    assert_eq!(right.len(), n * inner);
    assert_eq!(output.len(), dimension * (dimension + 1) / 2);
    assert!(active.windows(2).all(|w| w[0] < w[1]));
    assert!(active.last().map_or(true, |&i| (i as usize) < dimension));
    if n == 0 || inner == 0 { return; }
    // Keep the same number of BLAS tiles, but distribute their widths so
    // a dimension such as 257 does not end with a one-row GEMM remainder.
    // Eight-row alignment suits vector kernels without increasing work.
    let tiles = n.div_ceil(128);
    let width = n.div_ceil(tiles).div_ceil(8) * 8;
    let needed = width.min(n).pow(2);
    if scratch.len() < needed {
        scratch.resize(needed, 0.0);
    }
    for row in (0..n).step_by(width) {
        let rows = width.min(n - row);
        for column in (row..n).step_by(width) {
            let columns = width.min(n - column);
            let tile = &mut scratch[..rows * columns];
            row_major_matrix_product_right_transposed(rows, inner, columns,
                &left[row*inner..(row+rows)*inner],
                &right[column*inner..(column+columns)*inner], tile);
            if row != column {
                #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
                unsafe {
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        rows as i32, columns as i32, inner as i32,
                        1.0, right[row*inner..].as_ptr(), inner as i32,
                        left[column*inner..].as_ptr(), inner as i32,
                        1.0, tile.as_mut_ptr(), columns as i32);
                }
                #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
                for i in 0..rows { for j in 0..columns {
                    tile[i*columns+j] += (0..inner).map(|k|
                        right[(row+i)*inner+k] * left[(column+j)*inner+k]).sum::<f64>();
                }}
            }
            for i in 0..rows {
                let global_row = active[row+i] as usize;
                let base = global_row * (2*dimension + 1 - global_row) / 2;
                let destination = &mut output[base..base + dimension - global_row];
                let first = if row == column { i } else { 0 };
                for j in first..columns {
                    let value = if row == column && i != j {
                        tile[i*columns+j] + tile[j*columns+i]
                    } else { tile[i*columns+j] };
                    destination[active[column+j] as usize - global_row] += value;
                }
            }
        }
    }
}

/// Single-precision counterpart used by explicitly mixed-precision integral
/// accumulation. Inputs and output are caller-owned so a batch loop can reuse
/// its buffers instead of allocating three ndarray temporaries per GEMM.
pub(crate) fn row_major_matrix_product_right_transposed_f32(
    left_rows: usize,
    inner: usize,
    right_rows: usize,
    left: &[f32],
    right: &[f32],
    output: &mut [f32],
) {
    assert_eq!(left.len(), left_rows * inner);
    assert_eq!(right.len(), right_rows * inner);
    assert_eq!(output.len(), left_rows * right_rows);

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    if left_rows * inner * right_rows >= SMALL_GEMM_BLAS_THRESHOLD {
        unsafe {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                left_rows as i32,
                right_rows as i32,
                inner as i32,
                1.0,
                left.as_ptr(),
                inner as i32,
                right.as_ptr(),
                inner as i32,
                0.0,
                output.as_mut_ptr(),
                right_rows as i32,
            );
        }
        return;
    }

    for row in 0..left_rows {
        for right_row in 0..right_rows {
            let mut value = 0.0_f32;
            let left_offset = row * inner;
            let right_offset = right_row * inner;
            for shared in 0..inner {
                value += left[left_offset + shared] * right[right_offset + shared];
            }
            output[row * right_rows + right_row] = value;
        }
    }
}

/// Form `alpha A^T diag(scale(i)^2) A` from a small panel of rows at
/// a time. The caller supplies row multipliers, including any square
/// roots required by the physical normalization. The input may be
/// strided. Pack at most `tile` rows contiguously, accumulate one
/// triangle and mirror once, even when the last panel is short.
pub(crate) fn scaled_column_gram(
    matrix: ArrayView2<'_, f64>,
    alpha: f64,
    tile: usize,
    scale: impl Fn(usize) -> f64,
) -> Array2<f64> {
    let (k, n) = matrix.dim();
    let mut gram = Array2::zeros((n, n));
    if k == 0 || n == 0 {
        return gram;
    }
    let tile = tile.clamp(1, k);
    let mut work = vec![0.0; tile * n];
    let out = gram.as_slice_mut().expect("square Gram matrix");
    for first in (0..k).step_by(tile) {
        let count = tile.min(k - first);
        let x = &mut work[..count * n];
        for (i, dst) in x.chunks_exact_mut(n).enumerate() {
            let factor = scale(first + i);
            let row = matrix.row(first + i);
            if let Some(src) = row.as_slice() {
                for (y, &a) in dst.iter_mut().zip(src) {
                    *y = factor * a;
                }
            } else {
                for (y, &a) in dst.iter_mut().zip(row) {
                    *y = factor * a;
                }
            }
        }
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        // Both contiguous buffers have n columns. For row-major A^T A
        // the input leading dimension is n, including the final panel.
        unsafe {
            cblas_dsyrk(
                CblasRowMajor, CblasLower, CblasTrans, n as i32, count as i32,
                alpha, x.as_ptr(), n as i32, 1.0, out.as_mut_ptr(), n as i32,
            );
        }
        #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
        for row in x.chunks_exact(n) {
            for i in 0..n {
                for j in 0..=i {
                    out[i * n + j] += alpha * row[i] * row[j];
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            out[j * n + i] = out[i * n + j];
        }
    }
    gram
}

/// Accumulates alpha times A A-transpose into a symmetric square matrix.
///
/// Only one triangle is evaluated. The completed lower triangle is mirrored
/// afterward so callers always receive an ordinary dense symmetric matrix.
/// Keeping this interface here prevents grid code from depending on CBLAS
/// layout constants and also provides the same operation without BLAS.
pub(crate) fn symmetric_rank_k_update(
    matrix: &Array2<f64>,
    alpha: f64,
    output: &mut Array2<f64>,
) -> Result<()> {
    symmetric_rank_k_update_lower(matrix, alpha, output)?;
    let rows = output.nrows();
    let result = output.as_slice_memory_order_mut().unwrap();
    for row in 0..rows {
        for column in 0..row {
            result[column * rows + row] = result[row * rows + column];
        }
    }
    Ok(())
}

/// Accumulates only the lower triangle of alpha A A^T. The upper triangle
/// is untouched: callers accumulating several symmetric terms can complete
/// the global matrix once instead of mirroring every local contribution.
/// Inputs and output must have contiguous row-major storage.
pub(crate) fn symmetric_rank_k_update_lower(
    matrix: &Array2<f64>,
    alpha: f64,
    output: &mut Array2<f64>,
) -> Result<()> {
    let (rows, inner) = matrix.dim();
    if output.dim() != (rows, rows) {
        return Err(anyhow!("symmetric rank-k output dimension mismatch"));
    }
    let input = matrix
        .as_slice_memory_order()
        .ok_or_else(|| anyhow!("symmetric rank-k input must be contiguous"))?;
    let result = output
        .as_slice_memory_order_mut()
        .ok_or_else(|| anyhow!("symmetric rank-k output must be contiguous"))?;

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    unsafe {
        cblas_dsyrk(
            CblasRowMajor,
            CblasLower,
            CblasNoTrans,
            rows as i32,
            inner as i32,
            alpha,
            input.as_ptr(),
            inner as i32,
            1.0,
            result.as_mut_ptr(),
            rows as i32,
        );
    }

    #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
    for row in 0..rows {
        for column in 0..=row {
            let mut value = 0.0;
            for shared in 0..inner {
                value += input[row * inner + shared] * input[column * inner + shared];
            }
            result[row * rows + column] += alpha * value;
        }
    }

    Ok(())
}

/// Reusable storage for left transpose times symmetric times right.
///
/// The shorter coefficient block is contracted first. This minimizes the
/// intermediate dimensions and reduces the memory traffic of the AO-to-MO
/// transformation.
pub struct SymmetricBilinearWorkspace {
    rows: usize,
    left_columns: usize,
    right_columns: usize,
    contract_left_first: bool,
    scratch: Array2<f64>,
}

impl SymmetricBilinearWorkspace {
    /// Allocates fixed scratch storage for one pair of coefficient blocks.
    pub fn new(rows: usize, left_columns: usize, right_columns: usize) -> Result<Self> {
        if rows == 0 || left_columns == 0 || right_columns == 0 {
            return Err(anyhow!(
                "symmetric bilinear workspace dimensions must be nonzero"
            ));
        }
        let contract_left_first = left_columns <= right_columns;
        let scratch_columns = left_columns.min(right_columns);
        Ok(Self {
            rows,
            left_columns,
            right_columns,
            contract_left_first,
            scratch: Array2::zeros((rows, scratch_columns)),
        })
    }

    /// Evaluates left transpose times symmetric times right into result.
    ///
    /// Symmetric is read from its lower triangle. All arrays must use ordinary
    /// row-major contiguous storage when a BLAS backend is enabled.
    pub fn evaluate(
        &mut self,
        symmetric: ArrayView2<'_, f64>,
        left: ArrayView2<'_, f64>,
        right: ArrayView2<'_, f64>,
        result: &mut Array2<f64>,
    ) -> Result<()> {
        if symmetric.dim() != (self.rows, self.rows)
            || left.dim() != (self.rows, self.left_columns)
            || right.dim() != (self.rows, self.right_columns)
            || result.dim() != (self.left_columns, self.right_columns)
        {
            return Err(anyhow!(
                "symmetric bilinear contraction received incompatible dimensions"
            ));
        }

        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        {
            self.evaluate_blas(symmetric, left, right, result)
        }
        #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
        {
            self.evaluate_pure(symmetric, left, right, result);
            Ok(())
        }
    }

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    fn evaluate_blas(
        &mut self,
        symmetric: ArrayView2<'_, f64>,
        left: ArrayView2<'_, f64>,
        right: ArrayView2<'_, f64>,
        result: &mut Array2<f64>,
    ) -> Result<()> {
        if !symmetric.is_standard_layout()
            || !left.is_standard_layout()
            || !right.is_standard_layout()
            || !self.scratch.is_standard_layout()
            || !result.is_standard_layout()
        {
            return Err(anyhow!(
                "BLAS symmetric bilinear contraction requires contiguous row-major arrays"
            ));
        }

        let rows = blas_dimension(self.rows)?;
        let left_columns = blas_dimension(self.left_columns)?;
        let right_columns = blas_dimension(self.right_columns)?;
        let scratch_columns = blas_dimension(self.left_columns.min(self.right_columns))?;
        let shorter_pointer = if self.contract_left_first {
            left.as_ptr()
        } else {
            right.as_ptr()
        };

        unsafe {
            cblas_dsymm(
                CblasRowMajor,
                CblasLeft,
                CblasLower,
                rows,
                scratch_columns,
                1.0,
                symmetric.as_ptr(),
                rows,
                shorter_pointer,
                scratch_columns,
                0.0,
                self.scratch.as_mut_ptr(),
                scratch_columns,
            );

            if self.contract_left_first {
                cblas_dgemm(
                    CblasRowMajor,
                    CblasTrans,
                    CblasNoTrans,
                    left_columns,
                    right_columns,
                    rows,
                    1.0,
                    self.scratch.as_ptr(),
                    left_columns,
                    right.as_ptr(),
                    right_columns,
                    0.0,
                    result.as_mut_ptr(),
                    right_columns,
                );
            } else {
                cblas_dgemm(
                    CblasRowMajor,
                    CblasTrans,
                    CblasNoTrans,
                    left_columns,
                    right_columns,
                    rows,
                    1.0,
                    left.as_ptr(),
                    left_columns,
                    self.scratch.as_ptr(),
                    right_columns,
                    0.0,
                    result.as_mut_ptr(),
                    right_columns,
                );
            }
        }
        Ok(())
    }

    #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
    fn evaluate_pure(
        &mut self,
        symmetric: ArrayView2<'_, f64>,
        left: ArrayView2<'_, f64>,
        right: ArrayView2<'_, f64>,
        result: &mut Array2<f64>,
    ) {
        if self.contract_left_first {
            for row in 0..self.rows {
                for orbital in 0..self.left_columns {
                    let mut value = 0.0;
                    for inner in 0..self.rows {
                        value += symmetric[(row, inner)] * left[(inner, orbital)];
                    }
                    self.scratch[(row, orbital)] = value;
                }
            }
            for left_orbital in 0..self.left_columns {
                for right_orbital in 0..self.right_columns {
                    let mut value = 0.0;
                    for row in 0..self.rows {
                        value += self.scratch[(row, left_orbital)] * right[(row, right_orbital)];
                    }
                    result[(left_orbital, right_orbital)] = value;
                }
            }
        } else {
            for row in 0..self.rows {
                for orbital in 0..self.right_columns {
                    let mut value = 0.0;
                    for inner in 0..self.rows {
                        value += symmetric[(row, inner)] * right[(inner, orbital)];
                    }
                    self.scratch[(row, orbital)] = value;
                }
            }
            for left_orbital in 0..self.left_columns {
                for right_orbital in 0..self.right_columns {
                    let mut value = 0.0;
                    for row in 0..self.rows {
                        value += left[(row, left_orbital)] * self.scratch[(row, right_orbital)];
                    }
                    result[(left_orbital, right_orbital)] = value;
                }
            }
        }
    }
}

/// General row-major `C = alpha op(A) op(B) + beta C` with leading dimensions.
///
/// `op(A)` is `m x k` and `op(B)` is `k x n`. When `transpose_left` is set,
/// `A` is stored `k x m` (leading dimension `lda >= m`), otherwise `m x k`
/// (`lda >= k`); likewise for `B`. Coupled-cluster residuals are sums of many
/// products into one tensor, often of strided sub-blocks, which the
/// overwriting wrappers above cannot express without a scratch copy per term.
#[allow(clippy::too_many_arguments)]
pub(crate) fn row_major_gemm(
    transpose_left: bool,
    transpose_right: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    left: &[f64],
    lda: usize,
    right: &[f64],
    ldb: usize,
    beta: f64,
    output: &mut [f64],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let (left_rows, left_columns) = if transpose_left { (k, m) } else { (m, k) };
    let (right_rows, right_columns) = if transpose_right { (n, k) } else { (k, n) };
    assert!(lda >= left_columns.max(1) && ldb >= right_columns.max(1) && ldc >= n);
    if k > 0 {
        assert!(left.len() >= (left_rows - 1) * lda + left_columns);
        assert!(right.len() >= (right_rows - 1) * ldb + right_columns);
    }
    assert!(output.len() >= (m - 1) * ldc + n);

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    if k > 0 {
        let transpose = |flag: bool| if flag { CblasTrans } else { CblasNoTrans };
        unsafe {
            cblas_dgemm(
                CblasRowMajor,
                transpose(transpose_left),
                transpose(transpose_right),
                m as i32,
                n as i32,
                k as i32,
                alpha,
                left.as_ptr(),
                lda as i32,
                right.as_ptr(),
                ldb as i32,
                beta,
                output.as_mut_ptr(),
                ldc as i32,
            );
        }
        return;
    }

    let left_at = |row: usize, shared: usize| {
        if transpose_left { left[shared * lda + row] } else { left[row * lda + shared] }
    };
    let right_at = |shared: usize, column: usize| {
        if transpose_right { right[column * ldb + shared] } else { right[shared * ldb + column] }
    };
    for row in 0..m {
        for column in 0..n {
            let mut sum = 0.0;
            for shared in 0..k {
                sum += left_at(row, shared) * right_at(shared, column);
            }
            let slot = &mut output[row * ldc + column];
            *slot = if beta == 0.0 { alpha * sum } else { alpha * sum + beta * *slot };
        }
    }
}

#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
fn blas_dimension(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| anyhow!("matrix dimension exceeds the CBLAS integer limit"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn screened_symmetric_tiles_match_full_product() {
        for (n, points) in [(0, 7), (1, 0), (1, 1), (17, 9), (127, 33),
            (128, 128), (129, 65), (257, 128), (624, 128)] {
            let dimension = 2*n + 3;
            let active: Vec<_> = (0..n).map(|i| (2*i+1) as u32).collect();
            let left: Vec<_> = (0..n*points).map(|i| (i as f64*0.17).sin()).collect();
            let right: Vec<_> = (0..n*points).map(|i| (i as f64*0.23).cos()).collect();
            let mut expected = vec![0.25; dimension*(dimension+1)/2];
            let mut actual = expected.clone();
            let mut full = vec![0.0; n*n];
            row_major_matrix_product_right_transposed(n, points, n, &left, &right, &mut full);
            for i in 0..n { for j in i..n {
                let row = active[i] as usize;
                let offset = row*(2*dimension+1-row)/2 + active[j] as usize - row;
                expected[offset] += if i == j { full[i*n+j] } else { full[i*n+j]+full[j*n+i] };
            }}
            accumulate_screened_symmetric_product(dimension, &active, points, &left, &right, &mut actual);
            assert!(actual.iter().zip(&expected).all(|(a,b)| (a-b).abs() < 2e-12),
                "n={n}, points={points}");
        }
    }

    #[test]
    fn rectangular_left_transposed_product_matches_scalar_oracle() {
        for (k, m, n) in [(0, 3, 5), (1, 1, 1), (7, 3, 11), (37, 7, 61), (129, 17, 64)] {
            let left: Vec<_> = (0..k*m).map(|i| (i as f64 * 0.13).sin()).collect();
            let right: Vec<_> = (0..k*n).map(|i| (i as f64 * 0.17).cos()).collect();
            let mut actual = vec![f64::NAN; m*n];
            row_major_matrix_product_left_transposed(k, m, n, &left, &right, &mut actual);
            for i in 0..m {
                for j in 0..n {
                    let expected: f64 = (0..k).map(|p| left[p*m+i] * right[p*n+j]).sum();
                    assert!((actual[i*n+j] - expected).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn symmetric_bilinear_contraction_matches_direct_sum() {
        let symmetric = array![[2.0, -0.4, 0.3], [-0.4, 1.5, 0.7], [0.3, 0.7, 3.0]];
        let left = array![[1.0], [0.2], [-0.5]];
        let right = array![[0.4, -0.3], [0.7, 0.1], [-0.2, 0.8]];
        let mut result = Array2::zeros((1, 2));
        let mut workspace = SymmetricBilinearWorkspace::new(3, 1, 2).unwrap();
        workspace
            .evaluate(symmetric.view(), left.view(), right.view(), &mut result)
            .unwrap();

        for right_orbital in 0..2 {
            let mut reference = 0.0;
            for first in 0..3 {
                for second in 0..3 {
                    reference += left[(first, 0)]
                        * symmetric[(first, second)]
                        * right[(second, right_orbital)];
                }
            }
            assert!((result[(0, right_orbital)] - reference).abs() < 1.0e-13);
        }
    }

    /// Exercise strided input, partial panels, and the empty-response limit.
    #[test]
    fn column_gram_matches_dense_contraction() {
        let a = array![[1.0, -0.2, 0.7], [0.4, 0.9, -0.1]];
        for x in [a.clone(), a.reversed_axes(), Array2::zeros((0, 3)), Array2::zeros((2, 0))] {
            let scale = |i: usize| (1 + i) as f64;
            let mut scaled = x.clone();
            for (i, mut row) in scaled.rows_mut().into_iter().enumerate() {
                row *= scale(i);
            }
            let expected = -0.25 * scaled.t().dot(&scaled);
            for tile in [1, 2, 4] {
                let actual = super::scaled_column_gram(x.view(), -0.25, tile, scale);
                assert_eq!(actual, actual.t());
                assert!((&actual - &expected).iter().all(|z| z.abs() < 1e-14));
            }
        }
    }

    #[test]
    fn symmetric_rank_k_update_matches_direct_product() {
        let matrix = array![[1.0, -0.2, 0.7], [0.4, 0.9, -0.1]];
        let mut result = array![[0.3, -0.4], [-0.4, 0.8]];
        let original = result.clone();
        symmetric_rank_k_update(&matrix, -0.7, &mut result).unwrap();
        for row in 0..2 {
            for column in 0..2 {
                let product = (0..3)
                    .map(|inner| matrix[(row, inner)] * matrix[(column, inner)])
                    .sum::<f64>();
                let expected = original[(row, column)] - 0.7 * product;
                assert!((result[(row, column)] - expected).abs() < 2.0e-14);
            }
        }
    }
}

/// Writes the lower triangle of `A B^T + B A^T` into `output`.
///
/// The GGA response kernel forms `Phi W^T` and then folds it with its own
/// transpose, so both triangles are computed and one is discarded. This is
/// that same quantity as a symmetric rank-2k update: half the arithmetic, and
/// the caller mirrors the result once instead of adding two full matrices.
/// Inputs are row-major `rows x inner`; only the lower triangle of `output`
/// is written.
pub(crate) fn symmetric_rank_2k_lower(
    left: &Array2<f64>,
    right: &Array2<f64>,
    output: &mut Array2<f64>,
) -> Result<()> {
    let (rows, inner) = left.dim();
    if right.dim() != (rows, inner) {
        return Err(anyhow!("symmetric rank-2k operands have different shapes"));
    }
    if output.dim() != (rows, rows) {
        return Err(anyhow!("symmetric rank-2k output dimension mismatch"));
    }
    let a = left
        .as_slice()
        .ok_or_else(|| anyhow!("symmetric rank-2k left operand must be contiguous"))?;
    let b = right
        .as_slice()
        .ok_or_else(|| anyhow!("symmetric rank-2k right operand must be contiguous"))?;
    let c = output
        .as_slice_mut()
        .ok_or_else(|| anyhow!("symmetric rank-2k output must be contiguous"))?;

    #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
    unsafe {
        cblas_dsyr2k(
            CblasRowMajor,
            CblasLower,
            CblasNoTrans,
            rows as i32,
            inner as i32,
            1.0,
            a.as_ptr(),
            inner as i32,
            b.as_ptr(),
            inner as i32,
            0.0,
            c.as_mut_ptr(),
            rows as i32,
        );
    }

    #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
    for row in 0..rows {
        for column in 0..=row {
            let mut value = 0.0;
            for shared in 0..inner {
                value += a[row * inner + shared] * b[column * inner + shared]
                    + b[row * inner + shared] * a[column * inner + shared];
            }
            c[row * rows + column] = value;
        }
    }
    Ok(())
}
