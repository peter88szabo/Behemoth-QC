//! Matrix-free Davidson diagonalization for large symmetric eigenproblems.
//!
//! The solver is designed for quantum-chemistry Hamiltonian-like matrices:
//! large, symmetric, and usually diagonal-dominant enough that a diagonal
//! preconditioner is useful.  The implementation follows the layout of
//! DavidsonEigen, but keeps the API reusable and matrix-free.
//!
//! References used while shaping this implementation:
//! E. R. Davidson, J. Comput. Phys. 17, 87-94, 1975.
//! P. Pulay, Chem. Phys. Lett. 73, 393-398, 1980, for the broader subspace
//! iteration and residual acceleration context used in quantum chemistry.
//! DavidsonEigen by NLESC-JCER, used only as a clean block-Davidson API
//! reference. This Rust code fixes the dimension and locking issues noted
//! during inspection and routes dense linear algebra through this crate's
//! LinAlg backend selector.

use anyhow::{ensure, Result};
use ndarray::{s, Array1, Array2};

use crate::numeric::linalg::{Backend, LinAlg};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DavidsonCorrection {
    /// Standard diagonal-preconditioned residual correction.
    DiagonalPreconditionedResidual,
    /// Olsen correction, useful when a plain diagonal correction has a large
    /// component along the current Ritz vector.
    Olsen,
}

#[derive(Debug, Clone)]
pub struct DavidsonOptions {
    pub max_iter: usize,
    pub tolerance: f64,
    pub initial_subspace: usize,
    pub max_subspace: usize,
    pub min_denominator: f64,
    pub collapse_tolerance: f64,
    pub correction: DavidsonCorrection,
    pub backend: Backend,
    pub verbose: bool,
}

impl Default for DavidsonOptions {
    fn default() -> Self {
        Self {
            max_iter: 200,
            tolerance: 1.0e-8,
            initial_subspace: 0,
            max_subspace: 0,
            min_denominator: 1.0e-8,
            collapse_tolerance: 1.0e-12,
            correction: DavidsonCorrection::DiagonalPreconditionedResidual,
            backend: Backend::Auto,
            verbose: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DavidsonResult {
    pub eigenvalues: Array1<f64>,
    pub eigenvectors: Array2<f64>,
    pub residual_norms: Array1<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub subspace_size: usize,
}

pub trait DavidsonOperator {
    fn dimension(&self) -> usize;
    fn diagonal(&self) -> Result<Array1<f64>>;
    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>>;

    /// `(M - theta)^-1 x` for a better approximation `M` to the operator than
    /// its diagonal (e.g. an explicit block), used for the corrections.
    /// `None` (the default) keeps the diagonal preconditioner, so operators
    /// that do not override this behave exactly as before.
    fn precondition(&self, _x: &Array1<f64>, _theta: f64) -> Option<Array1<f64>> {
        None
    }

    fn apply_block(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let n = self.dimension();
        ensure!(
            x.nrows() == n,
            "operator block row mismatch: got {}, expected {}",
            x.nrows(),
            n
        );
        let mut out = Array2::<f64>::zeros((n, x.ncols()));
        for j in 0..x.ncols() {
            let y = self.apply(&x.column(j).to_owned())?;
            out.column_mut(j).assign(&y);
        }
        Ok(out)
    }
}

impl DavidsonOperator for Array2<f64> {
    fn dimension(&self) -> usize {
        self.nrows()
    }

    fn diagonal(&self) -> Result<Array1<f64>> {
        let (n, m) = self.dim();
        ensure!(n == m, "dense Davidson operator must be square");
        let mut d = Array1::<f64>::zeros(n);
        for i in 0..n {
            d[i] = self[(i, i)];
        }
        Ok(d)
    }

    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        let (n, m) = self.dim();
        ensure!(n == m, "dense Davidson operator must be square");
        ensure!(
            x.len() == n,
            "operator-vector dimension mismatch: got {}, expected {}",
            x.len(),
            n
        );
        Ok(self.dot(x))
    }

    fn apply_block(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let (n, m) = self.dim();
        ensure!(n == m, "dense Davidson operator must be square");
        ensure!(
            x.nrows() == n,
            "operator-block dimension mismatch: got {}, expected {}",
            x.nrows(),
            n
        );
        let linalg = LinAlg::new(Backend::Auto)?;
        Ok(linalg.matmul(self, x))
    }
}

pub fn davidson_lowest<O: DavidsonOperator>(
    op: &O,
    n_roots: usize,
    options: DavidsonOptions,
) -> Result<DavidsonResult> {
    davidson_lowest_from(op, n_roots, options, None)
}

/// As [`davidson_lowest`], started from `guess` (columns) instead of unit
/// vectors on the lowest diagonal elements.
///
/// For a sequence of closely related problems the previous
/// eigenvectors are far better than any diagonal guess. The guess columns are
/// orthonormalised; if fewer than `n_roots` survive, unit vectors from the
/// diagonal fill the rest. With `None` this is exactly `davidson_lowest`.
pub fn davidson_lowest_from<O: DavidsonOperator>(
    op: &O,
    n_roots: usize,
    options: DavidsonOptions,
    guess: Option<&Array2<f64>>,
) -> Result<DavidsonResult> {
    let n = op.dimension();
    ensure!(n > 0, "Davidson operator dimension must be positive");
    ensure!(n_roots > 0, "number of requested roots must be positive");
    ensure!(
        n_roots <= n,
        "requested {} roots for dimension {}",
        n_roots,
        n
    );

    let linalg = LinAlg::new(options.backend)?;
    let diag = op.diagonal()?;
    ensure!(
        diag.len() == n,
        "operator diagonal length mismatch: got {}, expected {}",
        diag.len(),
        n
    );

    let initial_dim = if options.initial_subspace == 0 {
        (2 * n_roots).max(8).min(n)
    } else {
        options.initial_subspace.max(n_roots).min(n)
    };
    let max_subspace = if options.max_subspace == 0 {
        (8 * n_roots).max(initial_dim + n_roots).min(n)
    } else {
        options.max_subspace.max(n_roots).min(n)
    };

    let mut v = match guess {
        None => initial_basis_from_diagonal(&diag, initial_dim),
        Some(guess) => {
            ensure!(
                guess.nrows() == n,
                "Davidson guess has {} rows, operator dimension is {n}",
                guess.nrows()
            );
            let empty = Array2::<f64>::zeros((n, 0));
            let mut kept = Vec::<Array1<f64>>::new();
            for column in guess.columns() {
                let mut candidate = column.to_owned();
                if orthonormalize_candidate(&mut candidate, &empty, &kept, options.collapse_tolerance) {
                    kept.push(candidate);
                }
            }
            if kept.len() < n_roots {
                let fill = initial_basis_from_diagonal(&diag, initial_dim);
                for column in fill.columns() {
                    if kept.len() >= n_roots {
                        break;
                    }
                    let mut candidate = column.to_owned();
                    if orthonormalize_candidate(&mut candidate, &empty, &kept, options.collapse_tolerance) {
                        kept.push(candidate);
                    }
                }
            }
            columns_to_matrix(n, &kept)?
        }
    };
    let mut av = op.apply_block(&v)?;
    let mut t = projected_matrix(&linalg, &v, &av);

    let mut eigenvalues = Array1::<f64>::zeros(n_roots);
    let mut eigenvectors = Array2::<f64>::zeros((n, n_roots));
    let mut residual_norms = Array1::<f64>::from_elem(n_roots, f64::INFINITY);
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 1..=options.max_iter {
        iterations = iter;
        symmetrize_small(&mut t);
        let (theta, subvecs) = linalg.eigh(&t)?;
        ensure!(
            theta.len() >= n_roots,
            "projected subspace smaller than requested root count"
        );

        let u = subvecs.slice(s![.., 0..n_roots]).to_owned();
        eigenvalues = theta.slice(s![0..n_roots]).to_owned();
        eigenvectors = linalg.matmul(&v, &u);
        let a_ritz = linalg.matmul(&av, &u);

        let mut residuals = Array2::<f64>::zeros((n, n_roots));
        for root in 0..n_roots {
            let lambda = eigenvalues[root];
            let q = eigenvectors.column(root);
            let aq = a_ritz.column(root);
            let mut r = residuals.column_mut(root);
            for i in 0..n {
                r[i] = aq[i] - lambda * q[i];
            }
            residual_norms[root] = vector_norm(r.as_slice().unwrap_or(&[]));
            if residuals.column(root).as_slice().is_none() {
                residual_norms[root] = residuals
                    .column(root)
                    .iter()
                    .map(|x| x * x)
                    .sum::<f64>()
                    .sqrt();
            }
        }

        if options.verbose {
            println!(
                "Davidson {:>4}: subspace {:>5}, max residual {:>12.4e}",
                iter,
                v.ncols(),
                residual_norms.iter().fold(0.0_f64, |a, &b| a.max(b))
            );
        }

        if residual_norms.iter().all(|&r| r <= options.tolerance) {
            converged = true;
            break;
        }

        let mut corrections = Vec::<Array1<f64>>::new();
        for root in 0..n_roots {
            if residual_norms[root] <= options.tolerance {
                continue;
            }
            let r = residuals.column(root).to_owned();
            let q = eigenvectors.column(root).to_owned();
            let custom = op.precondition(&r, eigenvalues[root]);
            let mut correction = match (options.correction, custom) {
                (DavidsonCorrection::DiagonalPreconditionedResidual, None) => {
                    diagonal_precondition(&r, &diag, eigenvalues[root], options.min_denominator)
                }
                (DavidsonCorrection::Olsen, None) => {
                    olsen_precondition(&r, &q, &diag, eigenvalues[root], options.min_denominator)
                }
                // The operator's own preconditioner (same sign convention as
                // `diagonal_precondition`: (M - theta)^-1 r), always in Olsen's
                // form t = M^-1 r - eps M^-1 q, eps = q.M^-1 r / q.M^-1 q.
                // The plain M^-1 r fails as M approaches the operator: with
                // M = A exactly, (A - theta)^-1 r is the Ritz vector itself,
                // is orthogonalised away, and Davidson stops unconverged
                // (a P space covering the whole CI space does exactly that).
                (_, Some(delta_r)) => {
                    match op.precondition(&q, eigenvalues[root]) {
                        Some(delta_x) if dot_array(&q, &delta_x).abs() >= options.min_denominator => {
                            let eps = dot_array(&q, &delta_r) / dot_array(&q, &delta_x);
                            delta_r - &(delta_x * eps)
                        }
                        _ => delta_r,
                    }
                }
            };
            if orthonormalize_candidate(
                &mut correction,
                &v,
                &corrections,
                options.collapse_tolerance,
            ) {
                corrections.push(correction);
            }
        }

        if corrections.is_empty() {
            break;
        }

        if v.ncols() + corrections.len() > max_subspace {
            v = eigenvectors.clone();
            av = a_ritz;
            t = projected_matrix(&linalg, &v, &av);
            let mut kept = Vec::<Array1<f64>>::new();
            for mut correction in corrections {
                if orthonormalize_candidate(&mut correction, &v, &kept, options.collapse_tolerance)
                {
                    kept.push(correction);
                }
            }
            append_columns(&mut v, &kept)?;
            if !kept.is_empty() {
                let new_block = columns_to_matrix(n, &kept)?;
                let a_new = op.apply_block(&new_block)?;
                append_matrix_columns(&mut av, &a_new)?;
            }
            t = projected_matrix(&linalg, &v, &av);
        } else {
            append_columns(&mut v, &corrections)?;
            let new_block = columns_to_matrix(n, &corrections)?;
            let a_new = op.apply_block(&new_block)?;
            append_matrix_columns(&mut av, &a_new)?;
            t = update_projected_matrix(&linalg, &v, &av, t)?;
        }
    }

    Ok(DavidsonResult {
        eigenvalues,
        eigenvectors,
        residual_norms,
        iterations,
        converged,
        subspace_size: v.ncols(),
    })
}

fn projected_matrix(linalg: &LinAlg, v: &Array2<f64>, av: &Array2<f64>) -> Array2<f64> {
    let vt = linalg.transpose(v);
    let mut t = linalg.matmul(&vt, av);
    symmetrize_small(&mut t);
    t
}

fn update_projected_matrix(
    linalg: &LinAlg,
    v: &Array2<f64>,
    av: &Array2<f64>,
    old_t: Array2<f64>,
) -> Result<Array2<f64>> {
    let old = old_t.ncols();
    let new = v.ncols();
    if new <= old {
        return Ok(projected_matrix(linalg, v, av));
    }
    let mut t = Array2::<f64>::zeros((new, new));
    for i in 0..old {
        for j in 0..old {
            t[(i, j)] = old_t[(i, j)];
        }
    }
    let v_new = v.slice(s![.., old..new]).to_owned();
    let av_new = av.slice(s![.., old..new]).to_owned();
    let cross = linalg.matmul(&linalg.transpose(v), &av_new);
    for i in 0..new {
        for j in old..new {
            t[(i, j)] = cross[(i, j - old)];
        }
    }
    let lower = linalg.matmul(
        &linalg.transpose(&v_new),
        &av.slice(s![.., 0..old]).to_owned(),
    );
    for i in old..new {
        for j in 0..old {
            t[(i, j)] = lower[(i - old, j)];
        }
    }
    symmetrize_small(&mut t);
    Ok(t)
}

fn initial_basis_from_diagonal(diag: &Array1<f64>, nvec: usize) -> Array2<f64> {
    let n = diag.len();
    let mut indices = (0..n).collect::<Vec<_>>();
    indices.sort_by(|&a, &b| {
        diag[a]
            .partial_cmp(&diag[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut v = Array2::<f64>::zeros((n, nvec));
    for col in 0..nvec {
        v[(indices[col], col)] = 1.0;
    }
    v
}

fn diagonal_precondition(
    residual: &Array1<f64>,
    diag: &Array1<f64>,
    lambda: f64,
    min_denominator: f64,
) -> Array1<f64> {
    let mut out = Array1::<f64>::zeros(residual.len());
    for i in 0..residual.len() {
        let denom = lambda - diag[i];
        out[i] = -residual[i] / guarded_denominator(denom, min_denominator);
    }
    out
}

fn olsen_precondition(
    residual: &Array1<f64>,
    ritz: &Array1<f64>,
    diag: &Array1<f64>,
    lambda: f64,
    min_denominator: f64,
) -> Array1<f64> {
    let delta_r = diagonal_precondition(residual, diag, lambda, min_denominator);
    let delta_x = diagonal_precondition(ritz, diag, lambda, min_denominator);
    let denom = dot_array(ritz, &delta_x);
    if denom.abs() < min_denominator {
        return delta_r;
    }
    let eps = -dot_array(ritz, &delta_r) / denom;
    delta_r + &(ritz * eps)
}

fn guarded_denominator(value: f64, floor: f64) -> f64 {
    let floor = floor.abs().max(1.0e-14);
    if value.abs() >= floor {
        value
    } else if value.is_sign_negative() {
        -floor
    } else {
        floor
    }
}

fn orthonormalize_candidate(
    candidate: &mut Array1<f64>,
    basis: &Array2<f64>,
    extra: &[Array1<f64>],
    collapse_tolerance: f64,
) -> bool {
    for _ in 0..2 {
        for j in 0..basis.ncols() {
            let bj = basis.column(j);
            let proj = bj.dot(candidate);
            for i in 0..candidate.len() {
                candidate[i] -= proj * bj[i];
            }
        }
        for b in extra {
            let proj = dot_array(b, candidate);
            for i in 0..candidate.len() {
                candidate[i] -= proj * b[i];
            }
        }
    }
    let norm = candidate.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm <= collapse_tolerance {
        return false;
    }
    for x in candidate {
        *x /= norm;
    }
    true
}

fn append_columns(target: &mut Array2<f64>, columns: &[Array1<f64>]) -> Result<()> {
    if columns.is_empty() {
        return Ok(());
    }
    let new_block = columns_to_matrix(target.nrows(), columns)?;
    append_matrix_columns(target, &new_block)
}

fn append_matrix_columns(target: &mut Array2<f64>, block: &Array2<f64>) -> Result<()> {
    ensure!(
        target.nrows() == block.nrows(),
        "append column row mismatch: {} vs {}",
        target.nrows(),
        block.nrows()
    );
    let old_cols = target.ncols();
    let new_cols = old_cols + block.ncols();
    let mut out = Array2::<f64>::zeros((target.nrows(), new_cols));
    for i in 0..target.nrows() {
        for j in 0..old_cols {
            out[(i, j)] = target[(i, j)];
        }
        for j in 0..block.ncols() {
            out[(i, old_cols + j)] = block[(i, j)];
        }
    }
    *target = out;
    Ok(())
}

fn columns_to_matrix(nrows: usize, columns: &[Array1<f64>]) -> Result<Array2<f64>> {
    let mut out = Array2::<f64>::zeros((nrows, columns.len()));
    for (j, col) in columns.iter().enumerate() {
        ensure!(
            col.len() == nrows,
            "column length mismatch: got {}, expected {}",
            col.len(),
            nrows
        );
        out.column_mut(j).assign(col);
    }
    Ok(out)
}

fn symmetrize_small(a: &mut Array2<f64>) {
    let n = a.nrows().min(a.ncols());
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
}

fn dot_array(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn vector_norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub fn davidson_lowest_dense(
    matrix: &Array2<f64>,
    n_roots: usize,
    options: DavidsonOptions,
) -> Result<DavidsonResult> {
    davidson_lowest(matrix, n_roots, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TridiagonalOperator {
        diag: Array1<f64>,
        offdiag: f64,
    }

    impl DavidsonOperator for TridiagonalOperator {
        fn dimension(&self) -> usize {
            self.diag.len()
        }

        fn diagonal(&self) -> Result<Array1<f64>> {
            Ok(self.diag.clone())
        }

        fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
            let n = self.diag.len();
            let mut y = Array1::<f64>::zeros(n);
            for i in 0..n {
                y[i] += self.diag[i] * x[i];
                if i > 0 {
                    y[i] += self.offdiag * x[i - 1];
                }
                if i + 1 < n {
                    y[i] += self.offdiag * x[i + 1];
                }
            }
            Ok(y)
        }
    }

    fn test_matrix(n: usize) -> Array2<f64> {
        let mut a = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            a[(i, i)] = 1.0 + i as f64;
            if i + 1 < n {
                a[(i, i + 1)] = 0.05;
                a[(i + 1, i)] = 0.05;
            }
            if i + 2 < n {
                a[(i, i + 2)] = 0.01;
                a[(i + 2, i)] = 0.01;
            }
        }
        a
    }

    #[test]
    fn dense_davidson_matches_full_eigh() -> Result<()> {
        let a = test_matrix(80);
        let options = DavidsonOptions {
            tolerance: 1.0e-9,
            max_iter: 100,
            backend: Backend::Pure,
            ..DavidsonOptions::default()
        };
        let result = davidson_lowest_dense(&a, 4, options)?;
        assert!(result.converged, "residuals: {:?}", result.residual_norms);

        let linalg = LinAlg::new(Backend::Pure)?;
        let (evals, _) = linalg.eigh(&a)?;
        for i in 0..4 {
            assert!(
                (result.eigenvalues[i] - evals[i]).abs() < 1.0e-7,
                "{} vs {}",
                result.eigenvalues[i],
                evals[i]
            );
        }
        Ok(())
    }

    #[test]
    fn matrix_free_davidson_converges() -> Result<()> {
        let n = 100;
        let diag = Array1::from_iter((0..n).map(|i| 1.0 + i as f64));
        let op = TridiagonalOperator {
            diag,
            offdiag: 0.03,
        };
        let options = DavidsonOptions {
            tolerance: 1.0e-9,
            max_iter: 100,
            backend: Backend::Pure,
            correction: DavidsonCorrection::Olsen,
            ..DavidsonOptions::default()
        };
        let result = davidson_lowest(&op, 3, options)?;
        assert!(result.converged, "residuals: {:?}", result.residual_norms);
        assert!(result.eigenvalues[0] < result.eigenvalues[1]);
        assert!(result.eigenvalues[1] < result.eigenvalues[2]);
        Ok(())
    }
}
