//! Signed rank-k factorization of the unrestricted GGA occupied-virtual kernel.
//!
//! The unrestricted analogue of [`super::gga_ov_kernel_factor`]. At one grid
//! point the kernel is a symmetric bilinear form in the descriptors
//! `x = (q_a, h_a, q_b, h_b)` (transition density and its gradient, per spin):
//! an 8x8 matrix `M`, with a configuration of spin `s` touching only its own
//! four components. `M` is built by evaluating the established per-point
//! response formula (`build_unrestricted_ov_kernel_batch_gemm`, kept as the
//! test oracle) on unit descriptors, so the two cannot disagree on the
//! physics. A cyclic Jacobi diagonalisation then gives `M = sum_k l_k v_k v_k^T`
//! and the batch becomes `K += Z+ Z+^T - Z- Z-^T` over all alpha and beta
//! configurations at once, two symmetric rank-k updates into one lower
//! triangle.
//!
//! The flop count is the GEMM form's (`8 N^2 points`); the gain is everything
//! around it: the GEMM form built all four spin blocks (both off-diagonal ones),
//! weighted each source configuration point by point in a serial loop, and
//! copied every block into a fresh `N x N` matrix per grid batch.

use anyhow::{bail, Result};
use ndarray::Array2;
use rayon::prelude::*;

use super::functionals::{GgaOutput, SpinGgaKernelOutput};

/// The 8x8 point matrix in descriptor order `(q_a, hx_a, hy_a, hz_a, q_b, ...)`.
pub(super) fn point_matrix(
    weight: f64,
    kernel: &SpinGgaKernelOutput,
    value: &GgaOutput,
    gradient_alpha: [f64; 3],
    gradient_beta: [f64; 3],
) -> [[f64; 8]; 8] {
    let mut matrix = [[0.0; 8]; 8];
    for source_spin in 0..2 {
        for unit in 0..4 {
            // Source descriptor: e_unit in spin `source_spin`.
            let delta_rho = if unit == 0 { 1.0 } else { 0.0 };
            let delta_gradient: [f64; 3] = std::array::from_fn(|axis| if unit == axis + 1 { 1.0 } else { 0.0 });
            let mut delta_sigma = [0.0; 3];
            for axis in 0..3 {
                if source_spin == 0 {
                    delta_sigma[0] += 2.0 * gradient_alpha[axis] * delta_gradient[axis];
                    delta_sigma[1] += gradient_beta[axis] * delta_gradient[axis];
                } else {
                    delta_sigma[1] += gradient_alpha[axis] * delta_gradient[axis];
                    delta_sigma[2] += 2.0 * gradient_beta[axis] * delta_gradient[axis];
                }
            }
            let delta_vsigma: [f64; 3] = std::array::from_fn(|sigma| {
                kernel.density_sigma[source_spin][sigma] * delta_rho
                    + (0..3).map(|other| kernel.sigma_sigma[sigma][other] * delta_sigma[other]).sum::<f64>()
            });
            for target_spin in 0..2 {
                let delta_vrho = kernel.density_density[target_spin][source_spin] * delta_rho
                    + (0..3).map(|sigma| kernel.density_sigma[target_spin][sigma] * delta_sigma[sigma]).sum::<f64>();
                let column = 4 * source_spin + unit;
                matrix[4 * target_spin][column] = weight * delta_vrho;
                for axis in 0..3 {
                    let delta_w = if target_spin == 0 {
                        2.0 * delta_vsigma[0] * gradient_alpha[axis]
                            + delta_vsigma[1] * gradient_beta[axis]
                            + if source_spin == 0 {
                                2.0 * value.potential_sigma_aa * delta_gradient[axis]
                            } else {
                                value.potential_sigma_ab * delta_gradient[axis]
                            }
                    } else {
                        2.0 * delta_vsigma[2] * gradient_beta[axis]
                            + delta_vsigma[1] * gradient_alpha[axis]
                            + if source_spin == 1 {
                                2.0 * value.potential_sigma_bb * delta_gradient[axis]
                            } else {
                                value.potential_sigma_ab * delta_gradient[axis]
                            }
                    };
                    matrix[4 * target_spin + 1 + axis][column] = weight * delta_w;
                }
            }
        }
    }
    // Symmetric by construction up to rounding; average the two halves.
    for row in 0..8 {
        for column in 0..row {
            let mean = 0.5 * (matrix[row][column] + matrix[column][row]);
            matrix[row][column] = mean;
            matrix[column][row] = mean;
        }
    }
    matrix
}

/// Eigenvalues and eigenvectors (`vectors[k]` is the k-th) of a symmetric
/// 8x8 matrix by cyclic Jacobi rotations.
pub(super) fn jacobi_eigen(mut matrix: [[f64; 8]; 8]) -> ([f64; 8], [[f64; 8]; 8]) {
    const N: usize = 8;
    let mut vectors = [[0.0; N]; N];
    for (k, row) in vectors.iter_mut().enumerate() {
        row[k] = 1.0;
    }
    let scale = matrix.iter().flatten().fold(0.0_f64, |m, &v| m.max(v.abs()));
    if scale == 0.0 {
        return ([0.0; N], vectors);
    }
    for _sweep in 0..50 {
        let off: f64 = (0..N).flat_map(|p| (p + 1..N).map(move |q| (p, q))).map(|(p, q)| matrix[p][q] * matrix[p][q]).sum();
        if off.sqrt() <= 1.0e-15 * scale {
            break;
        }
        for p in 0..N {
            for q in p + 1..N {
                let apq = matrix[p][q];
                if apq.abs() <= 1.0e-300 {
                    continue;
                }
                let theta = (matrix[q][q] - matrix[p][p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..N {
                    let (akp, akq) = (matrix[k][p], matrix[k][q]);
                    matrix[k][p] = c * akp - s * akq;
                    matrix[k][q] = s * akp + c * akq;
                }
                for k in 0..N {
                    let (apk, aqk) = (matrix[p][k], matrix[q][k]);
                    matrix[p][k] = c * apk - s * aqk;
                    matrix[q][k] = s * apk + c * aqk;
                }
                for k in 0..N {
                    let (vkp, vkq) = (vectors[p][k], vectors[q][k]);
                    vectors[p][k] = c * vkp - s * vkq;
                    vectors[q][k] = s * vkp + c * vkq;
                }
            }
        }
    }
    (std::array::from_fn(|k| matrix[k][k]), vectors)
}

/// Adds one batch's unrestricted kernel to the **lower triangle** of
/// `output`, whose rows are every alpha configuration followed by every beta
/// one. `descriptors[spin]` is `[q, hx, hy, hz]`, each `n_spin x points`.
pub(super) fn accumulate_lower(
    output: &mut Array2<f64>,
    descriptors: [&[Array2<f64>; 4]; 2],
    matrices: &[[[f64; 8]; 8]],
) -> Result<()> {
    let points = matrices.len();
    let rows = [descriptors[0][0].nrows(), descriptors[1][0].nrows()];
    let total = rows[0] + rows[1];
    if output.dim() != (total, total) {
        bail!("unrestricted GGA kernel factor output is {:?}, expected {total} x {total}", output.dim());
    }
    for spin in 0..2 {
        if descriptors[spin].iter().any(|array| array.dim() != (rows[spin], points)) {
            bail!("unrestricted GGA kernel factor descriptor dimensions do not match");
        }
    }
    if total == 0 || points == 0 {
        return Ok(());
    }
    // (point, signed root eigenvector) for every non-zero eigenvalue.
    let factors: Vec<(usize, f64, [f64; 8])> = matrices
        .par_iter()
        .enumerate()
        .flat_map_iter(|(point, matrix)| {
            let (values, vectors) = jacobi_eigen(*matrix);
            let largest = values.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
            (0..8).filter_map(move |k| {
                let value = values[k];
                (value != 0.0 && value.abs() > 1.0e-14 * largest).then(|| {
                    let root = value.abs().sqrt();
                    (point, value.signum(), vectors[k].map(|component| root * component))
                })
            })
        })
        .collect();
    let slices = [0, 1].map(|spin| descriptors[spin].each_ref().map(|array| array.as_slice().expect("row-major descriptors")));
    for sign in [1.0, -1.0] {
        let selected: Vec<(usize, [f64; 8])> =
            factors.iter().filter(|(_, s, _)| *s == sign).map(|&(point, _, f)| (point, f)).collect();
        if selected.is_empty() {
            continue;
        }
        let columns = selected.len();
        let mut packed = Array2::<f64>::zeros((total, columns));
        packed
            .as_slice_mut()
            .expect("a new matrix is contiguous")
            .par_chunks_exact_mut(columns)
            .enumerate()
            .for_each(|(row, target)| {
                let (spin, local) = if row < rows[0] { (0, row) } else { (1, row - rows[0]) };
                let [q, hx, hy, hz] = slices[spin].map(|values| &values[local * points..(local + 1) * points]);
                let offset = 4 * spin;
                for (value, &(point, f)) in target.iter_mut().zip(&selected) {
                    *value = f[offset] * q[point]
                        + f[offset + 1] * hx[point]
                        + f[offset + 2] * hy[point]
                        + f[offset + 3] * hz[point];
                }
            });
        crate::numeric::tensor_contractions::symmetric_rank_k_update_lower(&packed, sign, output)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_rebuilds_a_signed_symmetric_matrix() {
        let mut matrix = [[0.0; 8]; 8];
        for i in 0..8 {
            for j in 0..=i {
                let value = ((i * 3 + j * 5) as f64).sin() * if (i + j) % 3 == 0 { -2.0 } else { 1.0 };
                matrix[i][j] = value;
                matrix[j][i] = value;
            }
        }
        let (values, vectors) = jacobi_eigen(matrix);
        for i in 0..8 {
            for j in 0..8 {
                let rebuilt: f64 = (0..8).map(|k| values[k] * vectors[k][i] * vectors[k][j]).sum();
                assert!((rebuilt - matrix[i][j]).abs() < 1e-13, "({i},{j}) {rebuilt} vs {}", matrix[i][j]);
            }
        }
        assert!(values.iter().any(|&v| v < 0.0) && values.iter().any(|&v| v > 0.0));
    }
}
