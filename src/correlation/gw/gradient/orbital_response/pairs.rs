//! Exact BSE integral gradients for real orbitals in unordered pair space.
//! A primal integral has equal (ij) and (ji) entries. Its conjugate weight
//! is their sum, so expanding an adjoint splits each off-diagonal in half.

use crate::molecule_integrals::PackedAoEri;
use anyhow::{ensure, Result};
use ndarray::{linalg::general_mat_mul, Array2, Array4, ArrayView1, Axis};
use rayon::prelude::*;

type Mat = Array2<f64>;

/// Triangular ordering shared by the AO engine and the MO derivative seeds.
#[inline]
pub(in super::super) fn pair(i: usize, j: usize) -> usize {
    let p = i.max(j);
    p * (p + 1) / 2 + i.min(j)
}

/// Pull the ordered Coulomb, self-energy and exchange weights back to
/// (ij|kl) in the full MO space, including distinct Green and screening
/// window offsets. The dimensionless result contracts directly with a
/// symmetric matrix of integral variations in Hartree. The two pair
/// orders each receive half their combined weight if the pairs differ.
pub(in super::super) fn fold(
    n: usize,
    (g, o, v): (usize, usize, usize),
    coulomb: &Array4<f64>,
    vertex: &Array4<f64>,
    exchange: &Array4<f64>,
) -> Mat {
    let np = pair(n, 0);
    let mut eri = Mat::zeros((np, np));
    for ((i, a, j, b), &c) in coulomb.indexed_iter() {
        eri[(pair(o + i, v + a), pair(o + j, v + b))] += c;
    }
    for ((p, q, j, b), &c) in vertex.indexed_iter() {
        eri[(pair(g + p, g + q), pair(o + j, v + b))] += c;
    }
    for ((i, j, a, b), &c) in exchange.indexed_iter() {
        eri[(pair(o + i, o + j), pair(v + a, v + b))] += c;
    }
    for i in 0..np {
        for j in 0..i {
            let value = 0.5 * (eri[(i, j)] + eri[(j, i)]);
            eri[(i, j)] = value;
            eri[(j, i)] = value;
        }
    }
    eri
}

/// One canonical AO weight per quartet. The second triangle of the
/// pair matrix is implicit. Each row already includes all permutations.
pub(super) struct QuartetWeights(Vec<Vec<f64>>);

impl QuartetWeights {
    /// Total dimensionless derivative coefficient of one canonical ERI.
    #[inline]
    pub(super) fn get(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let i = pair(a, b);
        let j = pair(c, d);
        self.0[i.max(j)][i.min(j)]
    }
}

/// Workspace for the two one-index transformations of a packed MO row.
/// Splitting a weight and taking C W C^T also handles rectangular C.
struct Row {
    mo: Mat,
    half: Mat,
    ao: Mat,
}

impl Row {
    /// Allocate three reusable matrix buffers for one worker.
    fn new(c: &Mat) -> Self {
        Self {
            mo: Mat::zeros((c.ncols(), c.ncols())),
            half: Mat::zeros(c.dim()),
            ao: Mat::zeros((c.nrows(), c.nrows())),
        }
    }

    /// Transform a dual MO row to ordered AO weights. The uncontracted
    /// factor C W remains in half for the orbital response below.
    fn transform(&mut self, c: &Mat, weights: ArrayView1<'_, f64>) {
        for i in 0..c.ncols() {
            self.mo[(i, i)] = weights[pair(i, i)];
            for j in 0..i {
                let w = 0.5 * weights[pair(i, j)];
                self.mo[(i, j)] = w;
                self.mo[(j, i)] = w;
            }
        }
        general_mat_mul(1., c, &self.mo, 0., &mut self.half);
        general_mat_mul(1., &self.half, &c.t(), 0., &mut self.ao);
    }

    /// Fold the two orientations of a transformed AO pair into one weight.
    #[inline]
    fn weight(&self, i: usize, j: usize) -> f64 {
        if i == j {
            self.ao[(i, i)]
        } else {
            self.ao[(i, j)] + self.ao[(j, i)]
        }
    }
}

/// Transform a symmetric pair adjoint A without making an ordered MO ERI
/// tensor. For the packed product map P, first form H = P A one column at
/// a time. Each AO pair b then supplies one row of P A P^T and its share
/// of the rotation coefficient for dC=C U,
///
///   N = 4 C^T sum_b G_b C unpack_dual(H[b,:]).
///
/// G_b is the symmetric AO integral slice (mu nu|b) in Hartree. All four
/// orbital legs contribute equally. The fixed blocks make the reduction
/// independent of worker count. Work is O(n^5), scratch beyond H and the
/// final canonical weights consists of small two-index matrices only.
pub(super) fn back_transform(
    c: &Mat,
    packed: &PackedAoEri,
    adjoint: &Mat,
) -> Result<(Mat, QuartetWeights)> {
    let (aos, n) = c.dim();
    let (na, nm) = (pair(aos, 0), pair(n, 0));
    ensure!(
        aos > 0 && n > 0 && aos == packed.number_of_aos() && adjoint.dim() == (nm, nm),
        "inconsistent packed BSE gradient dimensions"
    );
    let mut half = Mat::zeros((na, nm));
    half.axis_iter_mut(Axis(1))
        .into_par_iter()
        .enumerate()
        .for_each_init(
            || Row::new(c),
            |work, (k, mut out)| {
                work.transform(c, adjoint.row(k));
                for i in 0..aos {
                    for j in 0..=i {
                        out[pair(i, j)] = work.weight(i, j);
                    }
                }
            },
        );

    // Keep only one pair ordering. Multiply by two for a distinct partner
    // because the derivative engine visits every canonical quartet once.
    let mut rows: Vec<_> = (0..na).map(|p| vec![0.; p + 1]).collect();
    let stride = na.div_ceil(16);
    let parts: Vec<_> = rows
        .par_chunks_mut(stride)
        .enumerate()
        .map(|(block, rows)| {
            let mut work = Row::new(c);
            let mut rotation = Mat::zeros(c.dim());
            for (offset, out) in rows.iter_mut().enumerate() {
                let b = block * stride + offset;
                work.transform(c, half.row(b));
                for i in 0..aos {
                    for j in 0..=i {
                        let p = pair(i, j);
                        if p <= b {
                            out[p] = work.weight(i, j) * if p == b { 1. } else { 2. };
                        }
                        // Reuse the AO buffer for the primal integral row.
                        let g = packed.get_pair(b, p);
                        work.ao[(i, j)] = g;
                        work.ao[(j, i)] = g;
                    }
                }
                general_mat_mul(4., &work.ao, &work.half, 1., &mut rotation);
            }
            rotation
        })
        .collect();
    let mut rotation = Mat::zeros(c.dim());
    for block in parts {
        rotation += &block;
    }
    Ok((c.t().dot(&rotation), QuartetWeights(rows)))
}

#[cfg(test)]
mod tests;
