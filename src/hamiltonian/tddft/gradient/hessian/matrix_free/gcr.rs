//! Restarted block generalized conjugate residuals (GCR).
//!
//! A single basis is shared by the nuclear and field right-hand sides.
//! The operator may be symmetric indefinite. We orthogonalize its
//! *images* rather than assuming a positive response metric. Preconditioning
//! changes trial vectors only. All residual tests use the original operator.
//! See Eisenstat, Elman & Schultz, SIAM J. Numer. Anal. 20, 345 (1983).

use super::{ensure, maximum, LinAlg, Mat, Result};
use ndarray::{s, ArrayView2};

/// Restart before either stack exceeds this many vectors. This bound
/// is independent of the number of particle-hole configurations.
pub const RESTART: usize = 160;

/// Orthogonalize columns against their accepted predecessors using two
/// passes of modified Gram-Schmidt. When orthogonalizing AP, perform the
/// identical column operations on P. Only redundant *trial columns* are
/// skipped. All physical RHS columns stay in the residual and solution.
fn compress(x: &mut Mat, mut paired: Option<&mut Mat>) -> usize {
    let mut rank = 0;
    for j in 0..x.ncols() {
        let scale = x.column(j).dot(&x.column(j)).sqrt();
        if scale == 0. {
            continue;
        }
        for _ in 0..2 {
            for i in 0..rank {
                let w = x.column(j).dot(&x.column(i));
                let (mut dst, src) = x.multi_slice_mut((s![.., j], s![.., i]));
                dst.scaled_add(-w, &src);
                if let Some(p) = paired.as_deref_mut() {
                    let (mut dst, src) = p.multi_slice_mut((s![.., j], s![.., i]));
                    dst.scaled_add(-w, &src);
                }
            }
        }
        let norm = x.column(j).dot(&x.column(j)).sqrt();
        if norm <= 1e-11 * scale || (paired.is_some() && norm < 1e-12) {
            continue;
        }
        let normalize = |a: &mut Mat| {
            if j == rank {
                a.column_mut(j).mapv_inplace(|v| v / norm);
            } else {
                let (mut dst, src) = a.multi_slice_mut((s![.., rank], s![.., j]));
                dst.assign(&src);
                dst /= norm;
            }
        };
        normalize(x);
        if let Some(p) = paired.as_deref_mut() {
            normalize(p);
        }
        rank += 1;
    }
    rank
}

/// Subtract the projection of all trial images on the existing basis
/// in BLAS blocks. The second pass is important when trial columns are
/// nearly dependent (rotations and translations of a small molecule).
fn remove(
    l: &LinAlg,
    basis: ArrayView2<'_, f64>,
    images: ArrayView2<'_, f64>,
    p: &mut Mat,
    y: &mut Mat,
) {
    for _ in 0..2 {
        let coef = l.matmul_views(images.t(), y.view());
        *p -= &l.matmul_views(basis, coef.view());
        *y -= &l.matmul_views(images, coef.view());
    }
}

/// Solve A X=B in batches. The number of rows can be much larger than
/// both the number of perturbations and the restart bound. A nonzero
/// residual when the image space is exhausted signals a singular or
/// ill-conditioned physical response and is never silently accepted.
pub(super) fn solve(
    l: &LinAlg,
    b: &Mat,
    maxiter: usize,
    name: &str,
    action: impl Fn(&Mat) -> Result<Mat>,
    precondition: impl Fn(&mut Mat),
    width: usize,
) -> Result<(Mat, f64, usize)> {
    ensure!(
        maximum(b).is_finite() && b.nrows() > 0 && width > 0 && maxiter > 0,
        "invalid {name} Krylov system"
    );
    let mut x = Mat::zeros(b.dim());
    let mut worst = 0.0_f64;
    let mut steps = 0;
    let cap = RESTART.min(b.nrows());
    for first in (0..b.ncols()).step_by(width) {
        let last = (first + width).min(b.ncols());
        let target = b.slice(s![.., first..last]);
        let mut rhs = target.to_owned();
        let mut sol = Mat::zeros(rhs.dim());
        let mut basis = Mat::zeros((b.nrows(), cap));
        let mut images = Mat::zeros(basis.dim());
        let mut used = 0;
        // Tight absolute tolerance in Eh per bohr (or field) plus a
        // small relative allowance. Verify again from A x before return.
        let tol = 5e-11 * (1. + maximum(&rhs));
        let mut error = maximum(&rhs);
        for _ in 0..maxiter {
            if error < tol {
                break;
            }
            let mut raw = rhs.clone();
            precondition(&mut raw);
            ensure!(
                maximum(&raw).is_finite(),
                "{name} preconditioner returned nonfinite data"
            );
            let rank = compress(&mut raw, None);
            ensure!(
                rank > 0,
                "{name} lost all trial directions (residual {error:.3e})"
            );
            if used + rank > cap && cap < b.nrows() {
                used = 0;
            }
            let mut p = raw.slice(s![.., ..rank]).to_owned();
            let mut y = action(&p)?;
            ensure!(
                y.dim() == p.dim() && maximum(&y).is_finite(),
                "invalid {name} operator action"
            );
            if used > 0 {
                remove(
                    l,
                    basis.slice(s![.., ..used]),
                    images.slice(s![.., ..used]),
                    &mut p,
                    &mut y,
                );
            }
            let keep = compress(&mut y, Some(&mut p)).min(cap - used);
            ensure!(keep > 0, "singular {name} response, residual {error:.3e}");
            let trial = p.slice(s![.., ..keep]);
            let image = y.slice(s![.., ..keep]);
            let alpha = l.matmul_views(image.t(), rhs.view());
            sol += &l.matmul_views(trial, alpha.view());
            rhs -= &l.matmul_views(image, alpha.view());
            basis.slice_mut(s![.., used..used + keep]).assign(&trial);
            images.slice_mut(s![.., used..used + keep]).assign(&image);
            used += keep;
            steps += 1;
            error = maximum(&rhs);
            if error < tol || used == cap {
                rhs = &target - &action(&sol)?;
                error = maximum(&rhs);
                used = 0;
            }
        }
        let residual = error;
        ensure!(residual<tol && maximum(&sol).is_finite(),
          "matrix-free {name} failed to converge in {maxiter} steps (residual {residual:.3e}, target {tol:.3e})");
        worst = worst.max(residual);
        x.slice_mut(s![.., first..last]).assign(&sol);
    }
    Ok((x, worst, steps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::linalg::Backend;
    /// Several RHS, an exactly dependent column, a vanishing RHS, an
    /// indefinite diagonal and several Krylov restarts. A failure at
    /// the iteration limit must be a diagnostic, never a partial force.
    #[test]
    fn analytical_matrix_free_restarts() -> Result<()> {
        let l = LinAlg::new(Backend::Auto)?;
        let n = 419;
        let x = Mat::from_shape_fn((n, 19), |(i, j)| {
            if j == 18 {
                0.
            } else {
                ((i * (1 + j % 17)) as f64 * 0.234).sin()
            }
        });
        let action = |u: &Mat| {
            Ok(Mat::from_shape_fn(u.dim(), |(i, j)| {
                let d = if i % 3 == 0 { -1. } else { 1. };
                u[(i, j)] * d * (0.6 + 1.6 * i as f64 / n as f64)
            }))
        };
        let b = action(&x)?;
        assert!(solve(&l, &b, 1, "limit", action, |_| {}, 19).is_err());
        let (ans, err, steps) = solve(&l, &b, 200, "Krylov unit test", action, |_| {}, 19)?;
        assert!(steps * 17 > RESTART && err < 2e-10 && maximum(&(ans - x)) < 5e-10);
        Ok(())
    }
}
