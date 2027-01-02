//! Solve the coupled response for all perturbations. No level shift,
//! orbital truncation, or empirical damping enters the physical matrix.

use super::{
    operator::{action, action_with_projection, dense, Kernel},
    reference::Reference,
    CphfSolver,
};
use crate::numeric::krylov::{solve_with_pcg_and_gmres, KrylovOptions};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// Above this number of orbital rotations the solver always applies the
/// operator iteratively. A one-RHS XC grid can avoid the dense matrix too.
pub(crate) const DENSE_ROTATION_LIMIT: usize = 1800;

/// Largest absolute matrix element, propagating non-finite arithmetic as
/// infinity so an invalid response can never masquerade as convergence.
pub(super) fn maximum(x: &Array2<f64>) -> f64 {
    x.iter()
        .map(|x| {
            if x.is_finite() {
                x.abs()
            } else {
                f64::INFINITY
            }
        })
        .fold(0., f64::max)
}

/// On small packed calculations reuse one Cholesky factor for the complete
/// matrix of RHSs. For a saddle in orbital space the response may be
/// indefinite. Solve with the signed eigenvalues in that case. An exactly
/// decoupled symmetry null space has no effect on a second derivative.
/// Reject a nonzero driving force in a null direction.
pub(super) fn factor(
    r: &Reference,
    a: &Array2<f64>,
    b: &Array2<f64>,
) -> Result<(Array2<f64>, CphfSolver)> {
    let l = &r.l;
    let scale = maximum(a).max(1.);
    ensure!(
        scale.is_finite() && maximum(&(a - &a.t())) < 1e-9 * scale,
        "non-symmetric or non-finite orbital response matrix"
    );
    // Rank threshold relative to the energy scale of the actual operator,
    // never to an individual occupied–virtual orbital gap.
    let cutoff = 64. * f64::EPSILON * (a.nrows() as f64).sqrt() * scale;
    if let Ok(chol) = l.cholesky_lower(a) {
        if chol.diag().iter().all(|d| d.is_finite() && d * d > cutoff) {
            let mut x = Array2::zeros(b.dim());
            for (rhs, mut col) in b.columns().into_iter().zip(x.columns_mut()) {
                col.assign(&l.solve_cholesky_vector(&chol, &rhs.to_owned())?);
            }
            return Ok((x, CphfSolver::Cholesky));
        }
    }
    let (e, u) = l
        .eigh(a)
        .context("diagonalizing indefinite orbital response")?;
    let mut t = l.matmul_views(u.t(), b.view());
    for (row, &value) in e.iter().enumerate() {
        ensure!(value.is_finite(), "non-finite orbital response eigenvalue");
        if value.abs() <= cutoff {
            ensure!(
                t.row(row).iter().all(|x| x.abs() < 1e-10),
                "singular response driven along an orbital mode of curvature {value:.3e} Eh"
            );
            t.row_mut(row).fill(0.);
        } else {
            t.row_mut(row).mapv_inplace(|x| x / value);
        }
    }
    Ok((l.matmul(&u, &t), CphfSolver::SymmetricEigen))
}

/// Matrix-free fallback. Use the diagonal of the one-electron part to
/// precondition the original orbital equations. Scaling each RHS to a
/// common norm keeps the PCG curvature test away from its absolute
/// roundoff threshold for small nuclear perturbations. Verify the true
/// unscaled residual by a fresh product after either PCG or GMRES.
fn iterative(
    r: &Reference,
    k: &mut Kernel,
    rhs: &Array2<f64>,
    pt2: bool,
) -> Result<(Array2<f64>, f64)> {
    let projected = if pt2 { k.projected_pt2(r) } else { None };
    let mut diagonal = vec![0.; r.nrot];
    for s in &r.spins {
        for ((a, i), &index) in s.map.indexed_iter() {
            diagonal[index] += s.fock[(a + s.occ, a + s.occ)] - s.fock[(i, i)];
        }
    }
    for x in &mut diagonal {
        *x = x.abs()
    }
    let mut x = Array2::zeros(rhs.dim());
    let mut worst = 0f64;
    for (q, col) in rhs.columns().into_iter().enumerate() {
        let size = col.iter().map(|v| v.abs()).fold(0., f64::max);
        if size < 1e-14 {
            worst = worst.max(size);
            continue;
        }
        let scale = 1e5 / size;
        let b = col.iter().map(|v| v * scale).collect::<Vec<_>>();
        let accuracy = 2e-11 / size.max(1.);
        let options = KrylovOptions {
            maximum_iterations: 180,
            relative_tolerance: accuracy,
            maximum_tolerance: 1e5 * accuracy,
            gmres_restart: 36,
        };
        let solution = solve_with_pcg_and_gmres(&b, &diagonal, 1e-5, options, |p| {
            action_with_projection(r, k, p, projected.as_ref())
        })
        .with_context(|| format!("orbital response for Cartesian displacement {q}"))?;
        let p = solution
            .vector
            .into_iter()
            .map(|v| v / scale)
            .collect::<Vec<_>>();
        let residual = action(r, k, &p)?;
        for (i, &v) in residual.iter().enumerate() {
            let error = (v - col[i]).abs();
            ensure!(
                error.is_finite() && error <= 1e-9 && p[i].is_finite(),
                "orbital response failed for coordinate {q}, residual {error:.3e} after {} iterations",
                solution.report.iterations
            );
            worst = worst.max(error);
            x[(i, q)] = p[i];
        }
    }
    Ok((x, worst))
}

/// Each column of rhs is minus the partial orbital gradient (without
/// the overall factor 2w). Limit cubic factorization work for large
/// rotation spaces and reserve room for the transformed blocks and LAPACK
/// workspace. The AO action remains available even without packed ERIs.
pub(crate) fn solve(
    r: &Reference,
    k: &mut Kernel,
    rhs: &Array2<f64>,
) -> Result<(Array2<f64>, CphfSolver, f64)> {
    solve_impl(r, k, rhs, false)
}

/// MP2 and double hybrids can reuse transformed auxiliary factors over
/// all Krylov products in a Z-vector or nuclear response solve. The
/// dense algorithm, tolerance and independent AO residual are unchanged.
pub(crate) fn solve_pt2(
    r: &Reference,
    k: &mut Kernel,
    rhs: &Array2<f64>,
) -> Result<(Array2<f64>, CphfSolver, f64)> {
    solve_impl(r, k, rhs, true)
}

/// Select a direct factorization or a matrix-free solve under the same
/// total memory limit. A projected kernel only lives in iterative().
fn solve_impl(
    r: &Reference,
    k: &mut Kernel,
    rhs: &Array2<f64>,
    pt2: bool,
) -> Result<(Array2<f64>, CphfSolver, f64)> {
    let magnitude = maximum(rhs);
    ensure!(
        magnitude.is_finite(),
        "non-finite orbital response nuclear perturbation"
    );
    if r.nrot == 0 || magnitude == 0. {
        return Ok((Array2::zeros(rhs.dim()), CphfSolver::Trivial, 0.));
    }
    let n = r.nao() as u128;
    let dim = r.nrot as u128;
    // RI transforms eight auxiliary columns at a time into occupied and
    // virtual panels. Include them even for a single-threaded build.
    let extra = if k.is_fitted() { 24 } else { 0 };
    let dense_bytes =
        8 * (6 * dim * dim + (12 + extra + 6 * rayon::current_num_threads() as u128) * n * n);
    if (k.packed().is_some() || k.is_fitted())
        && !matches!(&k.xc, Some(super::ks::OrbitalKernel::Direct(_)))
        && r.nrot <= DENSE_ROTATION_LIMIT
        && dense_bytes <= k.budget.remaining_after(k.resident) as u128
    {
        let a = dense(r, k)?;
        let (x, method) = factor(r, &a, rhs)?;
        let err = maximum(&(r.l.matmul(&a, &x) - rhs));
        ensure!(
            err <= 1e-9,
            "orbital response residual {err:.3e} exceeds tolerance"
        );
        return Ok((x, method, err));
    }
    let (x, err) = iterative(r, k, rhs, pt2)?;
    Ok((
        x,
        if k.is_fitted() {
            CphfSolver::FittedKrylov
        } else if k.packed().is_some() {
            CphfSolver::PackedKrylov
        } else {
            CphfSolver::DirectKrylov
        },
        err,
    ))
}
