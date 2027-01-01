//! Symmetric pair matrices stored as lower-triangular row blocks.
//!
//! The ladder's `V+` and `V-` are symmetric. Row block `k` holds rows
//! `[r0, r1)` over columns `[0, r1)`: the strictly lower part of those rows
//! plus the whole diagonal block, about half of a full square. The product
//! with a dense left factor costs the same flops as with the full square,
//! as two GEMMs per block:
//!
//! ```text
//! out[:, 0..r1]  += left[:, r0..r1] V[r0..r1, 0..r1]
//! out[:, r0..r1] += left[:, 0..r0]  V[r0..r1, 0..r0]^T
//! ```

use rayon::prelude::*;

use crate::numeric::tensor_contractions::row_major_gemm;

pub(crate) struct TriangleBlocks {
    n: usize,
    /// Row boundaries `0 = b_0 <= b_1 <= ... = n`.
    bounds: Vec<usize>,
    /// Start of each block in `values`.
    offsets: Vec<usize>,
    values: Vec<f64>,
}

impl TriangleBlocks {
    /// Doubles held for the given row boundaries.
    pub(crate) fn doubles(bounds: &[usize]) -> usize {
        bounds.windows(2).map(|w| (w[1] - w[0]) * w[1]).sum()
    }

    /// Storage for the given row boundaries, each row filled by
    /// `row(r, columns)` with `columns.len() == r1` of its block.
    pub(crate) fn from_rows(bounds: Vec<usize>, row: impl Fn(usize, &mut [f64]) + Sync) -> Self {
        let mut blocks = Self::zeros(bounds);
        for k in 0..blocks.block_count() {
            let (r0, r1) = blocks.rows(k);
            if r1 > r0 {
                blocks.block_mut(k).par_chunks_mut(r1).enumerate().for_each(|(local, columns)| row(r0 + local, columns));
            }
        }
        blocks
    }

    pub(crate) fn zeros(bounds: Vec<usize>) -> Self {
        assert!(bounds.first() == Some(&0) && bounds.windows(2).all(|w| w[0] <= w[1]), "row boundaries");
        let n = *bounds.last().expect("row boundaries");
        let mut offsets = Vec::with_capacity(bounds.len() - 1);
        let mut total = 0;
        for w in bounds.windows(2) {
            offsets.push(total);
            total += (w[1] - w[0]) * w[1];
        }
        Self { n, bounds, offsets, values: vec![0.0; total] }
    }

    /// Doubles held.
    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    pub(crate) fn block_count(&self) -> usize {
        self.bounds.len() - 1
    }

    /// Rows `[r0, r1)` of block `k`.
    pub(crate) fn rows(&self, k: usize) -> (usize, usize) {
        (self.bounds[k], self.bounds[k + 1])
    }

    /// Block `k` as `[r1 - r0, r1]`, row-major.
    pub(crate) fn block_mut(&mut self, k: usize) -> &mut [f64] {
        let (r0, r1) = self.rows(k);
        &mut self.values[self.offsets[k]..self.offsets[k] + (r1 - r0) * r1]
    }

    fn block(&self, k: usize) -> &[f64] {
        let (r0, r1) = self.rows(k);
        &self.values[self.offsets[k]..self.offsets[k] + (r1 - r0) * r1]
    }

    /// `out = left V` for `left` and `out` `[m, n]`, row-major.
    pub(crate) fn multiply(&self, m: usize, left: &[f64], out: &mut [f64]) {
        let n = self.n;
        assert!(left.len() == m * n && out.len() == m * n);
        out.fill(0.0);
        if m == 0 {
            return;
        }
        for k in 0..self.block_count() {
            let (r0, r1) = self.rows(k);
            if r1 == r0 {
                continue;
            }
            let block = self.block(k);
            row_major_gemm(false, false, m, r1, r1 - r0, 1.0, &left[r0..], n, block, r1, 1.0, out, n);
            if r0 > 0 {
                row_major_gemm(false, true, m, r1 - r0, r0, 1.0, left, n, block, r1, 1.0, &mut out[r0..], n);
            }
        }
    }
}
