//! Applying the VV10 descriptor Hessian B = E_YY to one or more
//! perturbations. Each endpoint contributes three rows (q, ω, κ).
//! The full symmetric matrix would require 9 P² doubles for P sites.
//! Instead form small ordered tiles and consume each tile immediately.

use super::SiteKernel;
use crate::correlation::dft::vv10::response::{cross, Site};
use crate::numeric::tensor_contractions::row_major_gemm;
use ndarray::Array2;
use rayon::prelude::*;

pub(super) const TILE: usize = 32;

/// Multiply B by a stack of row-major nuclear and/or orbital derivatives.
/// At i=j both the same-end and opposite-end parts are present. Assign
/// disjoint output rows to workers to keep their reduction order fixed.
/// The BLAS thread guard is held by the enclosing CPKS grid operation.
pub(super) fn multiply(points: &[Site], kernels: &[SiteKernel], x: &Array2<f64>) -> Array2<f64> {
    let count = points.len();
    let cols = x.ncols();
    debug_assert_eq!(x.nrows(), 3 * count);
    debug_assert_eq!(kernels.len(), count);
    let mut result = Array2::zeros(x.raw_dim());
    if count == 0 || cols == 0 {
        return result;
    }
    let input = x.as_slice().unwrap();
    result
        .as_slice_mut()
        .unwrap()
        .par_chunks_mut(3 * TILE * cols)
        .enumerate()
        .for_each_init(
            || vec![0.; 9 * TILE * TILE],
            |tile, (t, out)| {
                let start = t * TILE;
                let ni = (count - start).min(TILE);
                for j0 in (0..count).step_by(TILE) {
                    let nj = (count - j0).min(TILE);
                    for i in 0..ni {
                        for j in 0..nj {
                            let cross = cross(&points[start + i], &points[j0 + j]);
                            for a in 0..3 {
                                let off = (3 * i + a) * (3 * nj) + 3 * j;
                                tile[off..off + 3].copy_from_slice(&cross[a]);
                                if start + i == j0 + j {
                                    for b in 0..3 {
                                        tile[off + b] += kernels[start + i].diagonal[a][b];
                                    }
                                }
                            }
                        }
                    }
                    row_major_gemm(
                        false,
                        false,
                        3 * ni,
                        cols,
                        3 * nj,
                        1.,
                        tile,
                        3 * nj,
                        &input[3 * j0 * cols..],
                        cols,
                        1.,
                        out,
                        cols,
                    );
                }
            },
        );
    result
}
