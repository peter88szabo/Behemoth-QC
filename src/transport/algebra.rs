//! Checked dense complex algebra for the non-Hermitian retarded pencil.

use anyhow::{ensure, Context, Result};
use ndarray::{Array2, Axis};
use ndarray_linalg::{Factorize, Inverse, Solve};

/// Complex double precision; energies in the transport API are hartree.
pub type Complex = ndarray_linalg::c64;
/// Dense AO matrix, with the same ordering as the Hamiltonian and overlap.
pub type Matrix = Array2<Complex>;

/// Conjugate transpose, preserving complex phases rather than transposing only.
pub(crate) fn adjoint(a: &Matrix) -> Matrix {
    a.t().mapv(|z| z.conj())
}

/// Frobenius norm used for dimensionless residual diagnostics.
pub(crate) fn norm(a: &Matrix) -> f64 {
    a.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// Ordinary matrix trace. Metric factors belong to the caller's observable.
pub(crate) fn trace(a: &Matrix) -> Complex {
    a.diag().iter().copied().sum()
}

/// Tr(A B) by a quadratic contraction, without allocating the full cubic-cost
/// matrix product. This is NOT a Hermitian inner product: no conjugation is
/// applied. Callers must supply compatible square matrices in one AO order.
pub(crate) fn trace_product(a: &Matrix, b: &Matrix) -> Complex {
    debug_assert_eq!(a.dim(), (b.ncols(), b.nrows()));
    a.indexed_iter().map(|((i, j), &v)| v * b[(j, i)]).sum()
}

/// Reject nonfinite or empty matrices before entering BLAS/LAPACK.
pub(crate) fn finite(a: &Matrix, name: &str) -> Result<()> {
    ensure!(a.nrows() > 0 && a.ncols() > 0, "{name} must be nonempty");
    ensure!(
        a.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
        "{name} contains nonfinite entries"
    );
    Ok(())
}

/// Require a square Hermitian matrix; do not silently repair an invalid input.
pub(crate) fn hermitian(a: &Matrix, name: &str) -> Result<()> {
    finite(a, name)?;
    ensure!(a.nrows() == a.ncols(), "{name} must be square");
    ensure!(
        norm(&(a - &adjoint(a))) <= 1e-11 * norm(a).max(1.0),
        "{name} must be Hermitian"
    );
    Ok(())
}

/// Hermitian eigensystem using Behemoth's complex convention. Force row-major
/// storage because its LAPACK conjugation correction assumes that layout.
pub(crate) fn eigh(a: &Matrix) -> Result<(ndarray::Array1<f64>, Matrix)> {
    hermitian(a, "Hermitian eigensystem input")?;
    let row_major = Matrix::from_shape_fn(a.dim(), |ij| a[ij]);
    crate::numeric::complex_linalg::hermitian_eigh(&row_major)
}

/// Positive metric power without rank truncation. A projected basis changes
/// physical contacts, so callers must project H, S, and every lead together.
pub(crate) fn metric_power(s: &Matrix, power: f64, floor: f64) -> Result<Matrix> {
    ensure!(
        floor.is_finite() && floor >= 0.0,
        "overlap floor must be finite and nonnegative"
    );
    let (values, vectors) = eigh(s)?;
    ensure!(values[0] > floor, "overlap is singular or indefinite: minimum {:.6e}, cutoff {floor:.6e}; project the whole junction consistently", values[0]);
    let mut scaled = vectors.clone();
    for (mut col, &v) in scaled.axis_iter_mut(Axis(1)).zip(values.iter()) {
        col.mapv_inplace(|x| x * v.powf(power));
    }
    Ok(scaled.dot(&adjoint(&vectors)))
}

/// Solve A X = B using one pivoted complex LU and all requested columns.
/// A retarded pencil is not Hermitian, even for real orbital matrices; neither
/// a Hermitian eigensolver nor Cholesky is appropriate here. No explicit A^-1
/// is formed unless B is the identity. LAPACK errors and nonfinite solutions
/// are propagated, rather than replaced by zero transmission.
pub(crate) fn solve_panel(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    finite(a, "linear-system matrix")?;
    ensure!(
        a.nrows() == a.ncols() && b.nrows() == a.nrows(),
        "incompatible linear-system dimensions"
    );
    ensure!(
        b.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
        "nonfinite right-hand side"
    );
    let lu = a
        .factorize()
        .context("retarded pencil LU factorization failed")?;
    let mut out = Matrix::zeros(b.dim());
    for j in 0..b.ncols() {
        let x = lu
            .solve(&b.column(j).to_owned())
            .context("retarded pencil solve failed")?;
        out.column_mut(j).assign(&x);
    }
    ensure!(
        out.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
        "linear solve produced nonfinite values"
    );
    Ok(out)
}

/// Full resolvent from pivoted LU, only where every Green-function entry is
/// required (density, small surface blocks, and regression diagnostics).
/// LAPACK GETRI uses blocked matrix operations on the factorization. Solving
/// one identity column at a time instead makes the thousands of thermal-pole
/// resolvents in a heavy-element calculation unnecessarily expensive. Selected
/// contact-column problems still use `solve_panel`, without forming an inverse.
/// The pencil is generally non-Hermitian; no symmetry or positive definiteness
/// is assumed, and singular/nonfinite results remain errors.
pub(crate) fn inverse(a: &Matrix) -> Result<Matrix> {
    finite(a, "resolvent pencil")?;
    ensure!(a.nrows() == a.ncols(), "resolvent pencil must be square");
    let inverse = a.inv().context("retarded pencil LU inversion failed")?;
    finite(&inverse, "retarded resolvent")?;
    Ok(inverse)
}

/// Positive-width factor Gamma = W W†. Negative eigenvalues beyond the
/// explicit absolute tolerance (hartree) reject an active/unphysical contact.
/// Small tolerated negative roundoff is clipped, but every positive width is
/// kept, including weak tunnelling channels. The minimum eigenvalue is reported.
pub(crate) fn width_factor(gamma: &Matrix, tolerance: f64) -> Result<(Matrix, f64)> {
    ensure!(
        tolerance.is_finite() && tolerance >= 0.0,
        "invalid broadening tolerance"
    );
    let (values, vectors) = eigh(gamma)?;
    ensure!(values[0] >= -tolerance, "lead is not passive: minimum broadening {:.6e} hartree (tolerance {tolerance:.6e}); check lead orientation and eta convergence", values[0]);
    let keep: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(_, x)| **x > 0.0)
        .map(|(i, _)| i)
        .collect();
    let w = Matrix::from_shape_fn((gamma.nrows(), keep.len()), |(i, j)| {
        vectors[(i, keep[j])] * values[keep[j]].sqrt()
    });
    Ok((w, values[0]))
}
