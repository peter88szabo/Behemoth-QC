//! Small tensor helpers shared by the CCSD terms.
//!
//! Every expensive CCSD contraction is a matrix product once its indices are
//! grouped into rows and columns, so the terms are written as row-major GEMMs
//! on contiguous arrays (threaded CBLAS through `numeric::tensor_contractions`).
//! The index regrouping between products is a permuted copy; at `O(o^2 v^2)`
//! it is cheap, but done serially it would rival the GEMMs at small sizes, so
//! it is parallel over the outermost output index.

use ndarray::{Array2, Array4};
use rayon::prelude::*;

use crate::numeric::tensor_contractions::row_major_gemm;

/// Contiguous storage of a standard-layout array.
pub(crate) fn flat(array: &Array4<f64>) -> &[f64] {
    array.as_slice().expect("CCSD tensors are standard layout")
}

/// Mutable contiguous storage of a standard-layout array.
pub(crate) fn flat_mut(array: &mut Array4<f64>) -> &mut [f64] {
    array.as_slice_mut().expect("CCSD tensors are standard layout")
}

/// `C = alpha op(A) op(B) + beta C` for contiguous row-major operands.
///
/// `op(A)` is `m x k`, `op(B)` is `k x n`, `C` is `m x n`; leading dimensions
/// follow from the shapes, so callers only name the grouping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm(
    transpose_left: bool,
    transpose_right: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    left: &[f64],
    right: &[f64],
    beta: f64,
    output: &mut [f64],
) {
    let lda = if transpose_left { m } else { k };
    let ldb = if transpose_right { k } else { n };
    row_major_gemm(
        transpose_left,
        transpose_right,
        m,
        n,
        k,
        alpha,
        left,
        lda.max(1),
        right,
        ldb.max(1),
        beta,
        output,
        n.max(1),
    );
}

/// Element strides of `source` seen through `permuted_axes(axes)`.
fn permuted_strides(source: &Array4<f64>, axes: [usize; 4]) -> [usize; 4] {
    let strides = source.strides();
    axes.map(|axis| strides[axis] as usize)
}

/// `target[p] (op)= source[permuted p]` over `(p0, p1)` rows in parallel; the
/// innermost loop is unit-stride in the target.
fn permute_into(target: &mut Array4<f64>, source: &Array4<f64>, axes: [usize; 4], alpha: f64, accumulate: bool) {
    let stride = permuted_strides(source, axes);
    let source_shape = source.shape();
    assert_eq!(
        target.shape(),
        axes.map(|axis| source_shape[axis]).as_slice(),
        "permuted copy: target shape does not match the relabelled source"
    );
    let (n0, n1, n2, n3) = target.dim();
    let src = flat(source);
    // Innermost target index strided in the source: copy in tiles so the
    // source is read contiguously along the axis that is unit-stride there.
    if stride[3] != 1 && n3 >= 4 {
        if let Some(axis) = (0..3).find(|&a| stride[a] == 1) {
            tiled_permute(flat_mut(target), [n0, n1, n2, n3], src, stride, axis, alpha, accumulate);
            return;
        }
    }
    let out = flat_mut(target);
    out.par_chunks_mut((n2 * n3).max(1)).enumerate().for_each(|(row, chunk)| {
        let base = (row / n1) * stride[0] + (row % n1) * stride[1];
        for p2 in 0..n2 {
            let start = base + p2 * stride[2];
            let line = &mut chunk[p2 * n3..(p2 + 1) * n3];
            if stride[3] == 1 {
                let source_line = &src[start..start + n3];
                if accumulate {
                    line.iter_mut().zip(source_line).for_each(|(o, &x)| *o += alpha * x);
                } else {
                    line.iter_mut().zip(source_line).for_each(|(o, &x)| *o = alpha * x);
                }
            } else if accumulate {
                for (p3, o) in line.iter_mut().enumerate() {
                    *o += alpha * src[start + p3 * stride[3]];
                }
            } else {
                for (p3, o) in line.iter_mut().enumerate() {
                    *o = alpha * src[start + p3 * stride[3]];
                }
            }
        }
    });
}

/// Raw pointer shared by workers that write disjoint elements.
#[derive(Clone, Copy)]
struct SharedOut(*mut f64);
unsafe impl Send for SharedOut {}
unsafe impl Sync for SharedOut {}

/// Tiled `target (op)= alpha * source` for a permutation whose source
/// unit-stride axis is target axis `axis` (< 3). Workers own disjoint
/// `(other, other)` index pairs; inside, 32 x 32 tiles of `(axis, 3)` keep
/// both the contiguous source reads and the strided target writes in L1.
#[allow(clippy::too_many_arguments)]
fn tiled_permute(
    out: &mut [f64],
    dims: [usize; 4],
    src: &[f64],
    stride: [usize; 4],
    axis: usize,
    alpha: f64,
    accumulate: bool,
) {
    const TILE: usize = 32;
    let target_stride = [dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1];
    let others: Vec<usize> = (0..3).filter(|&a| a != axis).collect();
    let (first, second) = (others[0], others[1]);
    assert!(out.len() == dims.iter().product::<usize>());
    let shared = SharedOut(out.as_mut_ptr());
    (0..dims[first] * dims[second]).into_par_iter().for_each(|pair| {
        let shared = shared;
        let (r1, r2) = (pair / dims[second], pair % dims[second]);
        let target_base = r1 * target_stride[first] + r2 * target_stride[second];
        let source_base = r1 * stride[first] + r2 * stride[second];
        for q0 in (0..dims[axis]).step_by(TILE) {
            let q1 = (q0 + TILE).min(dims[axis]);
            for p0 in (0..dims[3]).step_by(TILE) {
                let p1 = (p0 + TILE).min(dims[3]);
                for p3 in p0..p1 {
                    let source_line = &src[source_base + p3 * stride[3] + q0..source_base + p3 * stride[3] + q1];
                    for (offset, &value) in source_line.iter().enumerate() {
                        let index = target_base + (q0 + offset) * target_stride[axis] + p3;
                        // SAFETY: `index` < out.len() (all coordinates are in
                        // range) and only this worker's (r1, r2) slab writes it.
                        unsafe {
                            let slot = shared.0.add(index);
                            if accumulate {
                                *slot += alpha * value;
                            } else {
                                *slot = alpha * value;
                            }
                        }
                    }
                }
            }
        }
    });
}

/// `alpha * source.permuted_axes(axes)` as a standard-layout copy.
pub(super) fn permuted_scaled(source: &Array4<f64>, alpha: f64, axes: [usize; 4]) -> Array4<f64> {
    let dim = source.dim();
    let shape = [dim.0, dim.1, dim.2, dim.3];
    let mut output = Array4::<f64>::zeros((shape[axes[0]], shape[axes[1]], shape[axes[2]], shape[axes[3]]));
    permute_into(&mut output, source, axes, alpha, false);
    output
}

/// A standard-layout copy of `source.permuted_axes(axes)`.
///
/// Output axis `n` is input axis `axes[n]`, ndarray's convention.
pub(crate) fn permuted(source: &Array4<f64>, axes: [usize; 4]) -> Array4<f64> {
    let dim = source.dim();
    let shape = [dim.0, dim.1, dim.2, dim.3];
    let mut output = Array4::<f64>::zeros((shape[axes[0]], shape[axes[1]], shape[axes[2]], shape[axes[3]]));
    permute_into(&mut output, source, axes, 1.0, false);
    output
}

/// `target += alpha * source.permuted_axes(axes)`, parallel over the target.
pub(crate) fn add_permuted(target: &mut Array4<f64>, alpha: f64, source: &Array4<f64>, axes: [usize; 4]) {
    permute_into(target, source, axes, alpha, true);
}

/// `target += alpha * source`, parallel.
pub(super) fn add_scaled(target: &mut Array4<f64>, alpha: f64, source: &Array4<f64>) {
    flat_mut(target)
        .par_chunks_mut(4096)
        .zip(flat(source).par_chunks(4096))
        .for_each(|(out, src)| out.iter_mut().zip(src).for_each(|(o, &x)| *o += alpha * x));
}

/// Flat read-only access to a standard-layout 4-index array.
#[derive(Clone, Copy)]
pub(super) struct View4<'a> {
    data: &'a [f64],
    s0: usize,
    s1: usize,
    s2: usize,
}

impl<'a> View4<'a> {
    pub(super) fn new(array: &'a Array4<f64>) -> Self {
        let (_, n1, n2, n3) = array.dim();
        Self { data: flat(array), s0: n1 * n2 * n3, s1: n2 * n3, s2: n3 }
    }

    #[inline(always)]
    pub(super) fn at(&self, p0: usize, p1: usize, p2: usize, p3: usize) -> f64 {
        self.data[p0 * self.s0 + p1 * self.s1 + p2 * self.s2 + p3]
    }
}

/// Flat read-only access to a standard-layout matrix.
#[derive(Clone, Copy)]
pub(super) struct View2<'a> {
    data: &'a [f64],
    s0: usize,
}

impl<'a> View2<'a> {
    pub(super) fn new(array: &'a Array2<f64>) -> Self {
        Self { data: array.as_slice().expect("standard layout"), s0: array.ncols() }
    }

    #[inline(always)]
    pub(super) fn at(&self, p0: usize, p1: usize) -> f64 {
        self.data[p0 * self.s0 + p1]
    }
}

/// An `[n0, n1, n2, n3]` array filled from `value(p0, p1, p2, p3)`, parallel
/// over `(p0, p1)` rows.
pub(super) fn build4<F>(shape: (usize, usize, usize, usize), value: F) -> Array4<f64>
where
    F: Fn(usize, usize, usize, usize) -> f64 + Sync,
{
    let (_, n1, n2, n3) = shape;
    let mut output = Array4::<f64>::zeros(shape);
    flat_mut(&mut output).par_chunks_mut((n2 * n3).max(1)).enumerate().for_each(|(row, chunk)| {
        let (p0, p1) = (row / n1, row % n1);
        for p2 in 0..n2 {
            for p3 in 0..n3 {
                chunk[p2 * n3 + p3] = value(p0, p1, p2, p3);
            }
        }
    });
    output
}
