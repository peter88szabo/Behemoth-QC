//! Complex Hermitian linear algebra, for `k`-point sampling.
//!
//! Behemoth's real generalized eigenproblem goes through
//! [`crate::lowdin_gendiag`]. At a general `k` point the Bloch sums
//! `S(k) = sum_R exp(i k.R) S(0, R)` are complex Hermitian rather than real
//! symmetric, so the same construction is repeated here over `Complex<f64>`.
//!
//! The reduction is Loewdin's, not Cholesky's, for the same reason as in the
//! real case: `S(k)` can be near-singular when the basis is close to linearly
//! dependent in the cell, and an eigenvalue floor discards those combinations
//! cleanly, whereas a Cholesky factorization simply fails.

use anyhow::{bail, Result};
use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};

/// A complex scalar, matching `ndarray_linalg`'s `c64`.
pub type Complex = ndarray_linalg::c64;

/// Eigenvalues and eigenvectors of a complex Hermitian matrix.
///
/// Eigenvalues are real and ascending; eigenvectors are the columns, and they
/// satisfy `A = V diag(values) V^dagger`.
///
/// # The conjugate that has to be undone
///
/// LAPACK is column major and `ndarray` is row major, so the buffer handed to
/// LAPACK is the transpose of the logical matrix. For a Hermitian `A` the
/// transpose is `conj(A)`, whose eigenvectors are `conj(V)` -- with *identical*
/// eigenvalues, since both matrices are Hermitian with the same real spectrum.
///
/// That is what makes this dangerous. Nothing about the eigenvalues looks
/// wrong, and for a real symmetric matrix `conj(V) == V` so the whole issue is
/// invisible; it appears only at a genuinely complex `k`, as band energies that
/// are plausible and wrong by a few percent. Conjugating here fixes it once,
/// for every caller.
pub fn hermitian_eigh(matrix: &Array2<Complex>) -> Result<(Array1<f64>, Array2<Complex>)> {
    let (values, vectors) = matrix
        .eigh(UPLO::Upper)
        .map_err(|error| anyhow::anyhow!("complex Hermitian eigensolve failed: {error}"))?;
    Ok((values, vectors.mapv(|z| z.conj())))
}

/// `S^{-1/2}` for a complex Hermitian positive-definite overlap.
///
/// Combinations whose overlap eigenvalue falls below `floor` are dropped, so
/// the result may have fewer columns than rows. That is the intended
/// behaviour: a near-null direction of `S(k)` carries no independent orbital,
/// and keeping it would amplify noise by `1/sqrt(eigenvalue)`.
pub fn lowdin_inverse_sqrt(overlap: &Array2<Complex>, floor: f64) -> Result<Array2<Complex>> {
    let (values, vectors) = hermitian_eigh(overlap)?;
    let kept: Vec<usize> = values
        .iter()
        .enumerate()
        .filter(|(_, &value)| value > floor)
        .map(|(index, _)| index)
        .collect();
    if kept.is_empty() {
        bail!(
            "the overlap has no eigenvalue above {floor:.3e}; largest is {:.3e}",
            values.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        );
    }
    let rows = overlap.nrows();
    let mut transform = Array2::<Complex>::zeros((rows, kept.len()));
    for (column, &index) in kept.iter().enumerate() {
        let scale = 1.0 / values[index].sqrt();
        for row in 0..rows {
            transform[(row, column)] = vectors[(row, index)] * scale;
        }
    }
    Ok(transform)
}

/// Solve `H C = S C eps` for complex Hermitian `H` and `S`.
///
/// Returns ascending eigenvalues and the coefficients in the original basis.
pub fn solve_hermitian_generalized(
    hamiltonian: &Array2<Complex>,
    overlap: &Array2<Complex>,
    floor: f64,
) -> Result<(Array1<f64>, Array2<Complex>)> {
    let transform = lowdin_inverse_sqrt(overlap, floor)?;
    // H' = X^dagger H X, Hermitian by construction up to rounding.
    let transformed = transform.t().mapv(|z: Complex| z.conj()).dot(hamiltonian).dot(&transform);
    let (values, vectors) = hermitian_eigh(&transformed)?;
    Ok((values, transform.dot(&vectors)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn sample_overlap() -> Array2<Complex> {
        array![
            [
                Complex::new(0.99542104440294, 0.0),
                Complex::new(-0.07224517375667, -0.23556624070960)
            ],
            [
                Complex::new(-0.07224517375667, 0.23556624070960),
                Complex::new(0.99542104440294, 0.0)
            ]
        ]
    }

    /// `X` must orthonormalize `S`, or the reduction is to the wrong problem.
    ///
    /// For a real symmetric matrix the upper and lower triangles are equal, so
    /// a solver that reads the wrong one still gives the right answer. For a
    /// complex Hermitian matrix they are complex conjugates, and reading the
    /// wrong one silently returns the eigenvectors of `S*`. This check is the
    /// cheapest way to catch that: it fails immediately, rather than producing
    /// plausible band energies that are wrong by a few percent.
    /// The returned vectors must reconstruct the matrix: `A = V D V^dagger`.
    ///
    /// This pins the convention that [`hermitian_eigh`] corrects for. If a
    /// future `ndarray-linalg` stops conjugating, this fails loudly instead of
    /// letting a silent few-percent error into every band structure.
    #[test]
    fn eigenvectors_reconstruct_the_matrix() {
        let a = sample_overlap();
        let (values, vectors) = hermitian_eigh(&a).unwrap();
        let adjoint = vectors.t().mapv(|z: Complex| z.conj());
        let diagonal = ndarray::Array2::from_diag(&values.mapv(|v| Complex::new(v, 0.0)));
        let reconstructed = vectors.dot(&diagonal).dot(&adjoint);
        let mut worst = 0.0_f64;
        for ((row, column), value) in reconstructed.indexed_iter() {
            worst = worst.max((value - a[(row, column)]).norm());
        }
        println!("worst |V D V^dagger - A| = {worst:.3e}");
        assert!(worst < 1.0e-12, "eigenvectors do not reconstruct A: {worst:.3e}");
    }

    #[test]
    fn the_transform_orthonormalizes_the_overlap() {
        let overlap = sample_overlap();
        let x = lowdin_inverse_sqrt(&overlap, 1.0e-10).unwrap();
        let identity = x.t().mapv(|z: Complex| z.conj()).dot(&overlap).dot(&x);
        let mut worst = 0.0_f64;
        for ((row, column), value) in identity.indexed_iter() {
            let expected = if row == column { 1.0 } else { 0.0 };
            worst = worst.max((value - Complex::new(expected, 0.0)).norm());
        }
        println!("worst |X^dagger S X - I| = {worst:.3e}");
        assert!(worst < 1.0e-12, "X does not orthonormalize S: {worst:.3e}");
    }

    /// Checked against an independent solve of the same matrices.
    #[test]
    fn the_generalized_solve_matches_a_reference() {
        let overlap = sample_overlap();
        let hamiltonian = array![
            [
                Complex::new(-0.33986074316934, 0.0),
                Complex::new(0.00161791620794, 0.00503265644252)
            ],
            [
                Complex::new(0.00161791620794, -0.00503265644252),
                Complex::new(-0.33986074316934, 0.0)
            ]
        ];
        let (values, vectors) =
            solve_hermitian_generalized(&hamiltonian, &overlap, 1.0e-10).unwrap();
        // scipy.linalg.eigh(H, S) on the same numbers.
        let reference = [-0.44668034, -0.27793680];
        for (computed, expected) in values.iter().zip(reference) {
            assert!(
                (computed - expected).abs() < 1.0e-7,
                "eigenvalue {computed} != {expected}"
            );
        }
        // And the vectors must actually solve H C = S C eps.
        for band in 0..values.len() {
            let c = vectors.column(band).to_owned();
            let left = hamiltonian.dot(&c);
            let right = overlap.dot(&c).mapv(|z| z * values[band]);
            for (l, r) in left.iter().zip(right.iter()) {
                assert!((l - r).norm() < 1.0e-10, "H C != S C eps");
            }
        }
    }
}
