//! Rank-four factorization of the restricted GGA occupied-virtual kernel.
//!
//! For a transition `I = (i,a)` with density `q_I = phi_i phi_a` and gradient
//! `h_I = grad q_I`, the closed-shell singlet GGA kernel at one grid point is
//!
//! ```text
//! K_IJ = w [ 2 f_rr q_I q_J + 4 f_rs (q_I g.h_J + g.h_I q_J)
//!          + 8 f_ss (g.h_I)(g.h_J) + 4 v_s h_I.h_J ],      g = grad rho
//! ```
//!
//! In descriptor space `x = (q, h_x, h_y, h_z)` that is the 4x4 matrix
//! `[[a, beta u^T], [beta u, t_perp I + (t_u - t_perp) u u^T]]` with `u = g/|g|`,
//! `a = 2 w f_rr`, `beta = 4 w f_rs |g|`, `t_u = 8 w f_ss |g|^2 + 4 w v_s` and
//! `t_perp = 4 w v_s`. Rotating `h` onto `u` leaves a 2x2 block on
//! `(q, u.h)` and two tangent directions with eigenvalue `t_perp` -- the arrow
//! of [`super::mgga_xc_integrator`]'s `descriptor_factor` with an anisotropic
//! `tau`. Signed square roots of the four eigenvalues give
//! `A = L+ L+^T - L- L-^T`, so a whole grid batch becomes two symmetric
//! rank-k updates, `K += Z+ Z+^T - Z- Z-^T`.
//!
//! Against the six (nS x points)(points x nS) GEMMs it replaces this is
//! `4 nS^2 points` instead of `12 nS^2 points` flops, accumulates in place
//! into one lower triangle (no per-batch nS x nS temporaries), and has no
//! serial O(nS^2) pass per batch. dHPALD/cc-pVDZ full TDDFT/PBE0 (nS 3751,
//! 180176 points), 2026-10-03: the GEMM form spent 421 s in the kernel.

use anyhow::{bail, Result};
use ndarray::Array2;
use rayon::prelude::*;

/// The descriptor-space kernel of one grid point.
#[derive(Clone, Copy, Debug)]
pub(super) struct PointKernel {
    /// `2 w f_rr`.
    pub a: f64,
    /// `4 w f_rs |g|`.
    pub beta: f64,
    /// `8 w f_ss |g|^2 + 4 w v_s`.
    pub t_along: f64,
    /// `4 w v_s`.
    pub t_perpendicular: f64,
    /// `g / |g|`, or `None` where the density gradient vanishes.
    pub direction: Option<[f64; 3]>,
}

impl PointKernel {
    /// The point kernel from the functional derivatives at one point.
    pub(super) fn new(weight: f64, f_rr: f64, f_rs: f64, f_ss: f64, v_s: f64, gradient: [f64; 3]) -> Self {
        let norm = gradient[0].hypot(gradient[1]).hypot(gradient[2]);
        let t_perpendicular = 4.0 * weight * v_s;
        Self {
            a: 2.0 * weight * f_rr,
            beta: 4.0 * weight * f_rs * norm,
            t_along: 8.0 * weight * f_ss * norm * norm + t_perpendicular,
            t_perpendicular,
            direction: (norm > 0.0).then(|| gradient.map(|component| component / norm)),
        }
    }

    /// Four descriptor-space factor rows and their signs, `A = sum_k s_k f_k f_k^T`.
    fn factor(&self) -> ([[f64; 4]; 4], [f64; 4]) {
        let sign = |value: f64| if value == 0.0 { 0.0 } else { value.signum() };
        let Some(u) = self.direction else {
            // No gradient: beta = 0 and t_along = t_perpendicular, diagonal.
            let eigenvalues = [self.a, self.t_perpendicular, self.t_perpendicular, self.t_perpendicular];
            return (
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| if i == j { eigenvalues[i].abs().sqrt() } else { 0.0 })
                }),
                eigenvalues.map(sign),
            );
        };
        // A stable Householder reflection supplies two axes perpendicular to u
        // (as in descriptor_factor).
        let mut v = u;
        v[0] += if u[0] < 0.0 { -1.0 } else { 1.0 };
        let inverse_norm = 1.0 / (2.0 * (1.0 + u[0].abs())).sqrt();
        for value in &mut v {
            *value *= inverse_norm;
        }
        let tangent: [[f64; 3]; 2] = std::array::from_fn(|axis| {
            std::array::from_fn(|j| {
                if j == axis + 1 {
                    1.0 - 2.0 * v[axis + 1] * v[j]
                } else {
                    -2.0 * v[axis + 1] * v[j]
                }
            })
        });

        // Jacobi rotation of [[a, beta], [beta, t_along]], scaled for range.
        let scale = self.a.abs().max(self.t_along.abs()).max(self.beta.abs());
        let (rotation, eigenvalues_2x2) = if scale == 0.0 {
            (0.0, [0.0, 0.0])
        } else if self.beta == 0.0 {
            // Already diagonal; the formula below would be 0/0 when a = t_along.
            (0.0, [self.a, self.t_along])
        } else {
            let aa = self.a / scale;
            let tt = self.t_along / scale;
            let bb = self.beta / scale;
            let delta = 0.5 * (tt - aa);
            let rotation = bb / (delta.abs() + delta.hypot(bb));
            let rotation = if delta < 0.0 { -rotation } else { rotation };
            (rotation, [scale * (aa - rotation * bb), scale * (tt + rotation * bb)])
        };
        let c = 1.0 / (1.0 + rotation * rotation).sqrt();
        let s = rotation * c;
        let eigenvalues = [eigenvalues_2x2[0], eigenvalues_2x2[1], self.t_perpendicular, self.t_perpendicular];
        let roots = eigenvalues.map(|value| value.abs().sqrt());
        let factors = [
            [roots[0] * c, -roots[0] * s * u[0], -roots[0] * s * u[1], -roots[0] * s * u[2]],
            [roots[1] * s, roots[1] * c * u[0], roots[1] * c * u[1], roots[1] * c * u[2]],
            [0.0, roots[2] * tangent[0][0], roots[2] * tangent[0][1], roots[2] * tangent[0][2]],
            [0.0, roots[3] * tangent[1][0], roots[3] * tangent[1][1], roots[3] * tangent[1][2]],
        ];
        (factors, eigenvalues.map(sign))
    }
}

/// Adds the batch's kernel to the **lower triangle** of `output`.
///
/// `transitions` is `nS x points` (`q`), `gradients` the three `nS x points`
/// components of `h`, all row-major. The upper triangle is not touched; the
/// caller mirrors once after the last batch.
pub(super) fn accumulate_lower(
    output: &mut Array2<f64>,
    transitions: &Array2<f64>,
    gradients: &[Array2<f64>; 3],
    kernels: &[PointKernel],
) -> Result<()> {
    let (rows, points) = transitions.dim();
    if kernels.len() != points || gradients.iter().any(|gradient| gradient.dim() != (rows, points)) {
        bail!("GGA kernel factor dimensions do not match");
    }
    if output.dim() != (rows, rows) {
        bail!("GGA kernel factor output is {:?}, expected {rows} x {rows}", output.dim());
    }
    if rows == 0 || points == 0 {
        return Ok(());
    }
    let factors: Vec<_> = kernels.iter().map(PointKernel::factor).collect();
    let descriptors = [transitions, &gradients[0], &gradients[1], &gradients[2]]
        .map(|array| array.as_slice().expect("transition descriptors are row-major"));
    for sign in [1.0, -1.0] {
        let selected: Vec<(usize, [f64; 4])> = factors
            .iter()
            .enumerate()
            .flat_map(|(point, (rows_of_factor, signs))| {
                (0..4).filter_map(move |channel| (signs[channel] == sign).then_some((point, rows_of_factor[channel])))
            })
            .collect();
        if selected.is_empty() {
            continue;
        }
        let columns = selected.len();
        let mut packed = Array2::<f64>::zeros((rows, columns));
        packed
            .as_slice_mut()
            .expect("a new matrix is contiguous")
            .par_chunks_exact_mut(columns)
            .enumerate()
            .for_each(|(row, target)| {
                let [q, hx, hy, hz] = descriptors.map(|values| &values[row * points..(row + 1) * points]);
                for (value, &(point, f)) in target.iter_mut().zip(&selected) {
                    *value = f[0] * q[point] + f[1] * hx[point] + f[2] * hy[point] + f[3] * hz[point];
                }
            });
        crate::numeric::tensor_contractions::symmetric_rank_k_update_lower(&packed, sign, output)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The four signed rank-one terms rebuild the 4x4 descriptor matrix for
    /// every sign pattern, a vanishing gradient and extreme scales.
    #[test]
    fn the_factor_rebuilds_the_descriptor_matrix() {
        for scale in [1e-100, 1e-12, 1.0, 1e12, 1e100] {
            for f_rr in [-2.0, 0.0, 1.0] {
                for f_rs in [-0.7, 0.0, 0.4] {
                    for f_ss in [-0.3, 0.0, 0.9] {
                        for v_s in [-1.0, 0.0, 0.5] {
                            for g in [[0.0; 3], [0.3, -0.7, 0.2], [1e-14, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 2.0]] {
                                let kernel = PointKernel::new(scale, f_rr, f_rs, f_ss, v_s, g);
                                let (f, signs) = kernel.factor();
                                let gg = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                                for i in 0..4 {
                                    for j in 0..4 {
                                        let actual: f64 = (0..4).map(|k| signs[k] * f[k][i] * f[k][j]).sum();
                                        let expected = scale
                                            * match (i, j) {
                                                (0, 0) => 2.0 * f_rr,
                                                (0, j) => 4.0 * f_rs * g[j - 1],
                                                (i, 0) => 4.0 * f_rs * g[i - 1],
                                                (i, j) => {
                                                    8.0 * f_ss * g[i - 1] * g[j - 1]
                                                        + if i == j { 4.0 * v_s } else { 0.0 }
                                                }
                                            };
                                        let size = scale * (2.0 + 4.0 * gg.sqrt() + 8.0 * gg + 4.0);
                                        assert!(
                                            (actual - expected).abs() <= 1e-14 * size,
                                            "scale {scale} f ({f_rr},{f_rs},{f_ss},{v_s}) g {g:?} ({i},{j}): {actual} != {expected}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The accumulated lower triangle equals the direct point sum of the
    /// kernel formula, including over a non-zero starting matrix.
    #[test]
    fn the_accumulated_kernel_matches_the_direct_formula() {
        for rows in [1, 7, 65] {
            let points = 23;
            let q = Array2::from_shape_fn((rows, points), |(i, p)| ((i + 3 * p) as f64).cos());
            let h: [Array2<f64>; 3] =
                std::array::from_fn(|k| Array2::from_shape_fn((rows, points), |(i, p)| (0.2 * (i + 2 * p + k) as f64).sin()));
            let input: Vec<(f64, f64, f64, f64, f64, [f64; 3])> = (0..points)
                .map(|p| {
                    let x = p as f64;
                    let g = if p % 5 == 0 { [0.0; 3] } else { [(0.3 * x).sin(), (0.7 * x).cos(), 0.1 * x - 1.0] };
                    (0.1 + 0.01 * x, (0.5 * x).cos(), -(0.3 * x).sin(), 0.2 * (0.9 * x).cos(), -0.1 * (1.3 * x).sin(), g)
                })
                .collect();
            let kernels: Vec<PointKernel> =
                input.iter().map(|&(w, rr, rs, ss, vs, g)| PointKernel::new(w, rr, rs, ss, vs, g)).collect();
            let mut output = Array2::from_elem((rows, rows), 0.25);
            accumulate_lower(&mut output, &q, &h, &kernels).unwrap();
            for i in 0..rows {
                for j in 0..=i {
                    let mut expected = 0.25;
                    for (p, &(w, rr, rs, ss, vs, g)) in input.iter().enumerate() {
                        let gh = |n: usize| (0..3).map(|k| g[k] * h[k][(n, p)]).sum::<f64>();
                        let hh: f64 = (0..3).map(|k| h[k][(i, p)] * h[k][(j, p)]).sum();
                        expected += w
                            * (2.0 * rr * q[(i, p)] * q[(j, p)]
                                + 4.0 * rs * (q[(i, p)] * gh(j) + gh(i) * q[(j, p)])
                                + 8.0 * ss * gh(i) * gh(j)
                                + 4.0 * vs * hh);
                    }
                    assert!((output[(i, j)] - expected).abs() < 1e-12, "({i},{j}) {} != {expected}", output[(i, j)]);
                }
                for j in i + 1..rows {
                    assert_eq!(output[(i, j)], 0.25, "the upper triangle must be untouched");
                }
            }
        }
    }
}
