//! Rotation of the doubly occupied (one-orbital) subspaces.
//!
//! The SLG reference is invariant to rotations among these orbitals (they are
//! all doubly occupied), but the perturbation theory is not: each one has its
//! own geminal Hamiltonian (theory note, Sec. 5.5). Two choices, as in the
//! paper: pseudo-canonical orbitals, which diagonalize the generalized Fock
//! matrix `F^alpha + F^beta` of the reference within this block, and
//! Foster-Boys localized orbitals.

use anyhow::{ensure, Result};
use ndarray::{Array2, Axis};

use super::options::OccupiedOrbitalChoice;
use super::partition::GeminalPartition;
use crate::numeric::linalg::LinAlg;

/// MO indices of the one-orbital subspaces.
pub(crate) fn doubly_occupied(partition: &GeminalPartition) -> Vec<usize> {
    partition
        .subspaces
        .iter()
        .filter(|o| o.len() == 1)
        .map(|o| o[0])
        .collect()
}

/// Rotates the doubly occupied orbitals of `partition` in place.
///
/// `fock_sum` is `F^alpha + F^beta` over all MOs; `dipoles_ao` are the AO
/// dipole matrices (needed for Boys only).
pub(crate) fn rotate_doubly_occupied(
    partition: &mut GeminalPartition,
    choice: OccupiedOrbitalChoice,
    fock_sum: &Array2<f64>,
    dipoles_ao: Option<&[Array2<f64>; 3]>,
    linalg: &LinAlg,
) -> Result<()> {
    let block = doubly_occupied(partition);
    let n = block.len();
    if n < 2 {
        return Ok(());
    }
    let rotation = match choice {
        OccupiedOrbitalChoice::PseudoCanonical => {
            let f = Array2::from_shape_fn((n, n), |(a, b)| fock_sum[(block[a], block[b])]);
            let (w, v) = linalg.eigh(&f)?;
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&x, &y| w[x].partial_cmp(&w[y]).unwrap_or(std::cmp::Ordering::Equal));
            let mut u = Array2::from_shape_fn((n, n), |(r, c)| v[(r, order[c])]);
            let sorted: Vec<f64> = order.iter().map(|&k| w[k]).collect();
            align_degenerate_blocks(&mut u, &sorted, linalg)?;
            u
        }
        OccupiedOrbitalChoice::Boys => {
            let dipoles = dipoles_ao.expect("Boys localization needs AO dipole matrices");
            let c = partition.coefficients.select(Axis(1), &block);
            let ct = c.t().to_owned();
            let mut x: Vec<Array2<f64>> = dipoles
                .iter()
                .map(|d| linalg.matmul(&linalg.matmul(&ct, d), &c))
                .collect();
            boys_rotation(&mut x, 1.0e-12, 500)?
        }
    };
    let old = partition.coefficients.select(Axis(1), &block);
    let new = linalg.matmul(&old, &rotation);
    for (k, &p) in block.iter().enumerate() {
        partition.coefficients.column_mut(p).assign(&new.column(k));
    }
    Ok(())
}

/// Within each block of degenerate eigenvalues the eigenvectors are an
/// arbitrary orthonormal mixture, and the perturbation theory is not invariant
/// to that mixture (each doubly occupied orbital has its own Hamiltonian).
/// Each block is rotated onto the original orbitals it overlaps most
/// (orthogonal Procrustes), so the choice follows the UHF solution instead of
/// the eigensolver's rounding.
fn align_degenerate_blocks(u: &mut Array2<f64>, eigenvalues: &[f64], linalg: &LinAlg) -> Result<()> {
    let n = eigenvalues.len();
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && (eigenvalues[end] - eigenvalues[start]).abs() < 1.0e-6 {
            end += 1;
        }
        let k = end - start;
        if k > 1 {
            let block = u.slice(ndarray::s![.., start..end]).to_owned();
            // The k original orbitals with the largest weight in this block.
            let mut weight: Vec<(f64, usize)> = (0..n)
                .map(|r| ((0..k).map(|c| block[(r, c)].powi(2)).sum::<f64>(), r))
                .collect();
            weight.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut rows: Vec<usize> = weight.iter().take(k).map(|&(_, r)| r).collect();
            rows.sort_unstable();
            // Procrustes: R = M (M^T M)^(-1/2) with M = block^T E.
            let m = Array2::from_shape_fn((k, k), |(c, j)| block[(rows[j], c)]);
            let (w, v) = linalg.eigh(&m.t().dot(&m))?;
            if w.iter().any(|&x| x < 1.0e-12) {
                start = end;
                continue;
            }
            let inv_sqrt = Array2::from_shape_fn((k, k), |(a, b)| {
                (0..k).map(|t| v[(a, t)] * v[(b, t)] / w[t].sqrt()).sum::<f64>()
            });
            let r = m.dot(&inv_sqrt);
            let rotated = block.dot(&r);
            u.slice_mut(ndarray::s![.., start..end]).assign(&rotated);
        }
        start = end;
    }
    Ok(())
}

/// Jacobi sweeps maximizing `sum_i sum_x <i|x|i>^2` (Foster-Boys).
/// `x` are the MO dipole matrices of the block; returns the rotation.
fn boys_rotation(x: &mut [Array2<f64>], tolerance: f64, max_sweeps: usize) -> Result<Array2<f64>> {
    let n = x[0].nrows();
    let mut u = Array2::<f64>::eye(n);
    let mut converged = false;
    for _ in 0..max_sweeps {
        let mut largest = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let mut a = 0.0;
                let mut b = 0.0;
                for m in x.iter() {
                    let xij = m[(i, j)];
                    let d = m[(i, i)] - m[(j, j)];
                    a += xij * xij - 0.25 * d * d;
                    b += xij * d;
                }
                let norm = (a * a + b * b).sqrt();
                if norm < 1.0e-14 {
                    continue;
                }
                // Change of the functional for angle t: A (1 - cos 4t) + B sin 4t;
                // maximal for cos 4t = -A/|.|, sin 4t = B/|.|.
                let four_t = b.atan2(-a);
                let t = 0.25 * four_t;
                let gain = a + norm;
                largest = largest.max(gain);
                if gain < tolerance {
                    continue;
                }
                let (s, c) = t.sin_cos();
                for m in x.iter_mut() {
                    rotate_symmetric(m, i, j, c, s);
                }
                for r in 0..n {
                    let ui = u[(r, i)];
                    let uj = u[(r, j)];
                    u[(r, i)] = c * ui + s * uj;
                    u[(r, j)] = -s * ui + c * uj;
                }
            }
        }
        if largest < tolerance {
            converged = true;
            break;
        }
    }
    ensure!(converged, "Boys localization of the doubly occupied orbitals did not converge");
    Ok(u)
}

/// `M <- R^T M R` for the plane rotation of columns i, j:
/// `i' = c i + s j`, `j' = -s i + c j`.
fn rotate_symmetric(m: &mut Array2<f64>, i: usize, j: usize, c: f64, s: f64) {
    let n = m.nrows();
    for r in 0..n {
        let mi = m[(r, i)];
        let mj = m[(r, j)];
        m[(r, i)] = c * mi + s * mj;
        m[(r, j)] = -s * mi + c * mj;
    }
    for col in 0..n {
        let mi = m[(i, col)];
        let mj = m[(j, col)];
        m[(i, col)] = c * mi + s * mj;
        m[(j, col)] = -s * mi + c * mj;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two orbitals with dipoles along x: the localized pair is the one that
    /// separates them, and the functional does not decrease.
    #[test]
    fn boys_rotation_increases_the_functional() {
        let x0 = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        let zero = Array2::<f64>::zeros((2, 2));
        let mut x = vec![x0.clone(), zero.clone(), zero];
        let before: f64 = x.iter().map(|m| m[(0, 0)].powi(2) + m[(1, 1)].powi(2)).sum();
        let u = boys_rotation(&mut x, 1.0e-14, 100).unwrap();
        let after: f64 = x.iter().map(|m| m[(0, 0)].powi(2) + m[(1, 1)].powi(2)).sum();
        assert!(after > before + 1.0);
        assert!((after - 2.0).abs() < 1.0e-10);
        let check = u.t().dot(&x0).dot(&u);
        assert!((check[(0, 0)].abs() - 1.0).abs() < 1.0e-10);
    }
}
