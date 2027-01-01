//! Natural orbitals in the physical AO overlap metric.
//!
//! For S positive definite and spin-summed AO density P, diagonalize
//! D = S^(1/2) P S^(1/2) = U n Uᵀ. Then C = S^(−1/2) U satisfies
//! Cᵀ S C = I and Σ n_i = Tr(P S). Both invariants require the same
//! metric as the calculation, even in a diffuse basis.

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use crate::numeric::linalg::{trace_matmul_array2, Backend, LinAlg};

/// Occupations in electrons, descending, and one S-normalized AO column
/// per occupation. Individual columns in a degenerate space are arbitrary.
#[derive(Debug, Clone)]
pub struct NaturalOrbitalResult {
    pub occupations: Array1<f64>,
    pub coefficients: Array2<f64>,
}

/// Add the two real spin densities on the same AO basis, then diagonalize
/// in the overlap metric. Validate the blocks before summing so that errors
/// of opposite sign cannot cancel.
pub fn natural_orbitals_from_density(
    density_alpha: &Array2<f64>,
    density_beta: &Array2<f64>,
    overlap: &Array2<f64>,
    backend: Backend,
) -> Result<NaturalOrbitalResult> {
    ensure!(
        density_alpha.dim() == density_beta.dim(),
        "spin density shape mismatch"
    );
    check_symmetric(density_alpha, "alpha density")?;
    check_symmetric(density_beta, "beta density")?;
    natural_orbitals_from_spin_summed_density(&(density_alpha + density_beta), overlap, backend)
}

/// Return the full set of natural orbitals without clipping occupations.
/// A relaxed response density (for example MP2) need not be a variational
/// one-body density. Its eigenvalues can fall outside [0,2]. The metric
/// and trace must nevertheless be reproduced in the original AO basis.
pub fn natural_orbitals_from_spin_summed_density(
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    backend: Backend,
) -> Result<NaturalOrbitalResult> {
    ensure!(
        density.dim() == overlap.dim(),
        "overlap and density shape mismatch"
    );
    check_symmetric(density, "spin-summed density")?;
    let linalg = LinAlg::new(backend)?;
    let (sqrt, inverse_sqrt) = symmetric_overlap_powers(overlap, &linalg)?;
    let d = linalg.matmul(&linalg.matmul(&sqrt, density), &sqrt);
    diagonalize_natural_density(density, overlap, &d, &inverse_sqrt, &linalg)
}

/// Check real matrix inputs before symmetric eigensolvers select a triangle.
/// Allow roundoff between independently accumulated matrix elements.
pub(crate) fn check_symmetric(matrix: &Array2<f64>, name: &str) -> Result<()> {
    ensure!(
        matrix.nrows() > 0 && matrix.nrows() == matrix.ncols(),
        "{name} must be a non-empty square matrix"
    );
    for ((i, j), &x) in matrix.indexed_iter() {
        let y = matrix[(j, i)];
        ensure!(
            x.is_finite() && (x - y).abs() <= 1e-10 * x.abs().max(y.abs()).max(1.0),
            "{name} must be finite and symmetric, check ({i},{j})"
        );
    }
    Ok(())
}

/// Construct the symmetric Löwdin factors once for both the standalone
/// routine and population analysis. A full-rank orbital set cannot be
/// recovered from a numerically singular S. The conservative roundoff
/// bound 4 n ε λ_max scales with the basis and the overlap units. Above it
/// use the actual eigenvalues. The final CᵀSC and trace checks below can
/// still reject an inaccurate inverse in an ill-conditioned subspace.
pub(crate) fn symmetric_overlap_powers(
    overlap: &Array2<f64>,
    linalg: &LinAlg,
) -> Result<(Array2<f64>, Array2<f64>)> {
    check_symmetric(overlap, "AO overlap")?;
    let (values, vectors) = linalg.eigh(&symmetrized(overlap))?;
    let largest = values.iter().copied().fold(0.0, f64::max);
    let resolution = 4.0 * values.len() as f64 * f64::EPSILON * largest;
    let mut scaled = vectors.clone();
    for (i, &value) in values.iter().enumerate() {
        ensure!(value.is_finite() && value > resolution,
            "AO overlap eigenvalue {i} = {value:.4e} is not positive and resolved above {resolution:.4e}. A full set of natural orbitals requires a linearly independent basis");
        scaled.column_mut(i).mapv_inplace(|x| x * value.sqrt());
    }
    let transpose = vectors.t().to_owned();
    let sqrt = linalg.matmul(&scaled, &transpose);
    for (i, &value) in values.iter().enumerate() {
        scaled.column_mut(i).mapv_inplace(|x| x / value);
    }
    Ok((sqrt, linalg.matmul(&scaled, &transpose)))
}

/// Reuse D and the inverse square root already needed by population
/// analysis. Verify the sorted orbitals in S, independent of the metric
/// factors used to construct them. The 1e-7 thresholds are absolute per
/// metric element and in electrons, with a small size term for the trace.
pub(crate) fn diagonalize_natural_density(
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    d: &Array2<f64>,
    inverse_sqrt: &Array2<f64>,
    linalg: &LinAlg,
) -> Result<NaturalOrbitalResult> {
    ensure!(
        d.iter().all(|x| x.is_finite()),
        "non-finite orthogonal density"
    );
    let (values, vectors) = linalg.eigh(&symmetrized(d))?;
    let c = linalg.matmul(inverse_sqrt, &vectors);
    let (occupations, coefficients) = sort_natural_orbitals_descending(values, c);
    let electrons = trace_matmul_array2(density, overlap)?;
    let sum = occupations.sum();
    ensure!(
        electrons.is_finite()
            && sum.is_finite()
            && (sum - electrons).abs() <= 1e-7 + 1e-10 * electrons.abs(),
        "natural occupations sum to {sum:.10}, expected Tr(P S) = {electrons:.10} electrons"
    );
    let sc = linalg.matmul(overlap, &coefficients);
    let gram = linalg.matmul(&coefficients.t().to_owned(), &sc);
    for ((i, j), &entry) in gram.indexed_iter() {
        let expected = if i == j { 1.0 } else { 0.0 };
        ensure!(
            (entry - expected).abs() <= 1e-7,
            "natural orbitals are not S-orthonormal, (Cᵀ S C)[{i},{j}] = {entry:.10}"
        );
    }
    Ok(NaturalOrbitalResult {
        occupations,
        coefficients,
    })
}

/// Remove roundoff skew before diagonalization. Halve first so that
/// finite matrix elements near the largest binary64 value stay finite.
fn symmetrized(matrix: &Array2<f64>) -> Array2<f64> {
    let mut result = matrix.clone();
    for row in 0..result.nrows() {
        for column in row + 1..result.ncols() {
            let value = 0.5 * result[(row, column)] + 0.5 * result[(column, row)];
            result[(row, column)] = value;
            result[(column, row)] = value;
        }
    }
    result
}

/// Reorder each eigenvalue together with its entire AO coefficient column.
fn sort_natural_orbitals_descending(
    occupations: Array1<f64>,
    coefficients: Array2<f64>,
) -> (Array1<f64>, Array2<f64>) {
    let mut order: Vec<usize> = (0..occupations.len()).collect();
    order.sort_by(|&left, &right| {
        occupations[right]
            .partial_cmp(&occupations[left])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut sorted_occupations = Array1::<f64>::zeros(occupations.len());
    let mut sorted_coefficients = Array2::<f64>::zeros(coefficients.dim());
    for (new_index, &old_index) in order.iter().enumerate() {
        sorted_occupations[new_index] = occupations[old_index];
        sorted_coefficients
            .column_mut(new_index)
            .assign(&coefficients.column(old_index));
    }
    (sorted_occupations, sorted_coefficients)
}
