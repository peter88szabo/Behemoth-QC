use anyhow::{anyhow, Result};
use ndarray::{s, Array1, Array2};

use crate::numeric::linalg::symmetrize_in_place_array2;
use crate::numeric::linalg::{Backend, LinAlg};

fn to_array2(a: &[Vec<f64>]) -> Result<Array2<f64>> {
    let n = a.len();
    if n == 0 {
        return Ok(Array2::<f64>::zeros((0, 0)));
    }
    if a.iter().any(|r| r.len() != n) {
        return Err(anyhow!("matrix must be square"));
    }
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = a[i][j];
        }
    }
    Ok(out)
}

fn to_vec2(a: &Array2<f64>) -> Vec<Vec<f64>> {
    let (n, m) = a.dim();
    let mut out = vec![vec![0.0f64; m]; n];
    for i in 0..n {
        for j in 0..m {
            out[i][j] = a[(i, j)];
        }
    }
    out
}

/// Validate the dimensionless AO metric before passing it to an eigensolver.
/// Nonpositive `eps` retains the historical default threshold of 1e-14.
fn validate_overlap(s: &Array2<f64>, eps: f64) -> Result<f64> {
    if s.nrows() == 0 || s.nrows() != s.ncols() {
        return Err(anyhow!("overlap matrix must be nonempty and square"));
    }
    if !eps.is_finite() || s.iter().any(|value| !value.is_finite()) {
        return Err(anyhow!(
            "overlap matrix and eigenvalue threshold must be finite"
        ));
    }
    Ok(if eps > 0.0 { eps } else { 1e-14 })
}

/// Construct the symmetric Löwdin inverse square root from `S = U s U^T`.
///
/// Every retained direction must satisfy `X^T S X = I`: this is what makes
/// `C^T S C = I` and `Tr(P S) = N_e` hold after orbital diagonalization.
/// Replacing an eigenvalue `s_i` by a floor would instead give metric norm
/// `s_i / floor` in that direction, changing the physical electron count.
/// The current callers require a square, full-rank orthogonalizer, so reject
/// dependent directions rather than silently changing the overlap metric.
fn inverse_sqrt_from_eigenpairs(
    evals: &Array1<f64>,
    evecs: &Array2<f64>,
    floor: f64,
) -> Result<Array2<f64>> {
    let mut d_inv_sqrt = Array2::<f64>::zeros((evals.len(), evals.len()));
    for (i, &lam) in evals.iter().enumerate() {
        if !lam.is_finite() || lam <= 0.0 {
            return Err(anyhow!("overlap matrix not SPD: eigenvalue[{i}]={lam}"));
        }
        if lam < floor {
            return Err(anyhow!(
                "linearly dependent or ill-conditioned AO basis: overlap eigenvalue[{i}]={lam:.6e} \
                 is below the threshold {floor:.6e}; remove dependent basis functions"
            ));
        }
        d_inv_sqrt[(i, i)] = 1.0 / lam.sqrt();
    }
    Ok(evecs.dot(&d_inv_sqrt).dot(&evecs.t()))
}

/// Diagonalize the AO metric and form its full-rank inverse square root.
fn lowdin_s_inv_sqrt(linalg: &LinAlg, s: &Array2<f64>, eps: f64) -> Result<Array2<f64>> {
    let floor = validate_overlap(s, eps)?;
    let (evals, evecs) = linalg.eigh(s)?;
    inverse_sqrt_from_eigenpairs(&evals, &evecs, floor)
}

/// Use the divide-and-conquer eigensolver with the same metric checks.
fn lowdin_s_inv_sqrt_divide_conquer(
    linalg: &LinAlg,
    s: &Array2<f64>,
    eps: f64,
) -> Result<Array2<f64>> {
    let floor = validate_overlap(s, eps)?;
    let (evals, evecs) = linalg.eigh_divide_conquer(s)?;
    inverse_sqrt_from_eigenpairs(&evals, &evecs, floor)
}

/// Precompute the Lowdin orthogonalizer X = S^{-1/2}.
///
/// In an SCF loop at fixed geometry, S is constant, so X can be computed once
/// and reused for all subsequent diagonalizations.
/// Returns an error for a nonpositive eigenvalue or one below `eps`; no
/// eigenvalue is clamped. Both the overlap and its threshold are dimensionless.
pub fn lowdin_orthogonalizer(s: &Array2<f64>, eps: f64) -> Result<Array2<f64>> {
    let linalg = LinAlg::new(Backend::Auto)?;
    lowdin_s_inv_sqrt(&linalg, s, eps)
}

/// xTB-oriented Lowdin construction using LAPACK DSYEVD when BLAS is present.
/// Applies the same full-rank metric requirement as [`lowdin_orthogonalizer`].
pub fn lowdin_orthogonalizer_divide_conquer(s: &Array2<f64>, eps: f64) -> Result<Array2<f64>> {
    let linalg = LinAlg::new(Backend::Auto)?;
    lowdin_s_inv_sqrt_divide_conquer(&linalg, s, eps)
}

/// Diagonalize a symmetric matrix `h` in an orthonormal basis defined by `x = S^{-1/2}`.
///
/// Computes:
/// - H' = X H X
/// - H' U = U diag(e)
/// - C = X U   (so that the columns of C satisfy H C = S C diag(e))
///
/// Returns (eigenvalues, C), where columns of C are molecular orbitals.
pub fn diag_in_orthonormal_basis(
    h: &Array2<f64>,
    x: &Array2<f64>,
    iord: usize,
) -> Result<(Array1<f64>, Array2<f64>)> {
    let linalg = LinAlg::new(Backend::Auto)?;
    diag_in_orthonormal_basis_with_linalg(&linalg, h, x, iord)
}

pub fn diag_in_orthonormal_basis_with_linalg(
    linalg: &LinAlg,
    h: &Array2<f64>,
    x: &Array2<f64>,
    iord: usize,
) -> Result<(Array1<f64>, Array2<f64>)> {
    let hx = linalg.matmul(h, x);
    let mut hprime = linalg.matmul(x, &hx);
    symmetrize_in_place_array2(&mut hprime);

    let (evals, u) = linalg.eigh(&hprime)?;
    let mut evals_out = evals;
    let mut u_mat = u;
    if iord == 2 {
        let mut v = evals_out.to_vec();
        v.reverse();
        evals_out = Array1::from_vec(v);
        u_mat = u_mat.slice_move(s![.., ..;-1]);
    }
    let c = linalg.matmul(x, &u_mat);
    Ok((evals_out, c))
}

/// xTB-oriented orthonormal-basis diagonalization using LAPACK DSYEVD.
pub fn diag_in_orthonormal_basis_divide_conquer_with_linalg(
    linalg: &LinAlg,
    h: &Array2<f64>,
    x: &Array2<f64>,
    iord: usize,
) -> Result<(Array1<f64>, Array2<f64>)> {
    let hx = linalg.matmul(h, x);
    let mut hprime = linalg.matmul(x, &hx);
    symmetrize_in_place_array2(&mut hprime);

    let (evals, u) = linalg.eigh_divide_conquer(&hprime)?;
    let mut evals_out = evals;
    let mut u_mat = u;
    if iord == 2 {
        let mut v = evals_out.to_vec();
        v.reverse();
        evals_out = Array1::from_vec(v);
        u_mat = u_mat.slice_move(s![.., ..;-1]);
    }
    let c = linalg.matmul(x, &u_mat);
    Ok((evals_out, c))
}

/// Solve the generalized symmetric eigenproblem H C = S C diag(E) using Löwdin orthogonalization.
/// Returns (eigenvalues, eigenvectors C), where columns of C are molecular orbitals.
pub fn lowdin_gendiag(
    n: usize,
    eps: f64,
    iord: usize,
    h: &[Vec<f64>],
    s: &[Vec<f64>],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let linalg =
        LinAlg::new(Backend::Auto).expect("lowdin_gendiag: failed to init linear algebra backend");

    if n == 0 {
        return (vec![], vec![]);
    }
    let h_a = match to_array2(h) {
        Ok(v) => v,
        Err(err) => panic!("lowdin_gendiag: {err}"),
    };
    let s_a = match to_array2(s) {
        Ok(v) => v,
        Err(err) => panic!("lowdin_gendiag: {err}"),
    };

    let x = match lowdin_s_inv_sqrt(&linalg, &s_a, eps) {
        Ok(v) => v,
        Err(err) => panic!("lowdin_gendiag: {err}"),
    };

    let hx = linalg.matmul(&h_a, &x);
    let mut hprime = linalg.matmul(&x, &hx);
    symmetrize_in_place_array2(&mut hprime);

    let (evals, u) = match linalg.eigh(&hprime) {
        Ok(v) => v,
        Err(err) => panic!("lowdin_gendiag: {err}"),
    };

    let mut evals_vec = evals.to_vec();
    let mut u_mat = u;
    if iord == 2 {
        evals_vec.reverse();
        u_mat = u_mat.slice_move(s![.., ..;-1]);
    }

    let c = linalg.matmul(&x, &u_mat);
    (evals_vec, to_vec2(&c))
}

#[cfg(test)]
#[path = "lowdin_gendiag_tests.rs"]
mod tests;
