//! Coulomb and exchange contractions of shared pair-by-rank RI/CD factors.
//! The factor source determines approximation error; the contractions do not
//! distinguish auxiliary fitting from a threshold-controlled decomposition.
use super::cholesky_eri::{ao_pair_index, CholeskyFactors};
use anyhow::{ensure, Result};
use ndarray::{linalg::general_mat_mul, Array1, Array2};
use rayon::prelude::*;

/// J=B(B^T d), with a factor of two for each off-diagonal symmetric density
/// pair. The factors must describe the full Coulomb interaction for Hartree,
/// even if a separate factor set describes screened exact exchange.
pub fn coulomb(factors: &CholeskyFactors, density: &Array2<f64>) -> Result<Array2<f64>> {
    validate(factors, density)?;
    let n = factors.number_of_aos;
    let mut pairs = Array1::zeros(factors.number_of_pairs());
    for i in 0..n {
        for j in 0..=i {
            pairs[ao_pair_index(i, j)] = density[(i, j)] * if i == j { 1.0 } else { 2.0 };
        }
    }
    let contracted = factors.vectors.dot(&factors.vectors.t().dot(&pairs));
    Ok(Array2::from_shape_fn((n, n), |(i, j)| {
        contracted[ao_pair_index(i, j)]
    }))
}

/// K=sum_Q B_Q D B_Q. When D=occupation*C_occ*C_occ^T, use the smaller
/// Gram product occupation*(B_Q C_occ)*(B_Q C_occ)^T. The optional occupied
/// representation is checked against D. A dense contraction is used for an
/// initial non-idempotent or damped guess that the supplied orbitals do not
/// reproduce, so a convergence accelerator cannot silently change exchange.
///
/// Parallelism is over a bounded number of rank panels. A worker reuses
/// one B_Q, one B_Q*C_occ or B_Q*D buffer and one K accumulator. A GEMM
/// with beta=1 adds each term in Q order. The scratch bound also allows
/// for BLAS copies. `scratch_bytes` excludes live factor and SCF storage.
pub fn exchange(
    factors: &CholeskyFactors,
    density: &Array2<f64>,
    occupied: Option<(&Array2<f64>, usize, f64)>,
    scratch_bytes: usize,
) -> Result<Array2<f64>> {
    validate(factors, density)?;
    let n = factors.number_of_aos;
    if let Some((c, count, occupation)) = occupied {
        ensure!(
            c.nrows() == n && count <= c.ncols() && occupation.is_finite() && occupation > 0.0,
            "invalid factorized exchange occupied space"
        );
    }
    let occupied = occupied.filter(|(c, count, occupation)| {
        if *count > n {
            return false;
        }
        let columns = c.slice(ndarray::s![.., ..*count]);
        let reconstructed = columns.dot(&columns.t()) * *occupation;
        (&reconstructed - density).iter().all(|v| v.abs() < 1e-10)
    });
    let bytes_per_worker = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(8 * 6))
        .ok_or_else(|| anyhow::anyhow!("factorized exchange scratch overflow"))?;
    ensure!(
        scratch_bytes >= bytes_per_worker,
        "factorized exchange exceeds its scratch budget"
    );
    let rank = factors.rank();
    if rank == 0 {
        return Ok(Array2::zeros((n, n)));
    }
    let workers = rayon::current_num_threads()
        .min(rank)
        .min(scratch_bytes / bytes_per_worker)
        .max(1);
    let panel = rank.div_ceil(workers);
    let starts: Vec<_> = (0..rank).step_by(panel).collect();
    let _blas = crate::numeric::blas_threads::SingleThreadedBlas::acquire();
    let partials: Vec<Array2<f64>> = starts
        .par_iter()
        .map(|&start| {
            let mut out = Array2::zeros((n, n));
            let mut b = Array2::zeros((n, n));
            let mut transformed = Array2::zeros((n, occupied.map_or(n, |(_, count, _)| count)));
            for q in start..(start + panel).min(rank) {
                // The lower triangle is consecutive in an RI column.
                // Each packed entry supplies both B_ij and B_ji. A CD
                // matrix or strided input may have a different layout.
                let column = factors.vectors.column(q);
                let expanded = b.as_slice_mut().expect("row-major exchange scratch");
                for i in 0..n {
                    let first = ao_pair_index(i, 0);
                    let row = &mut expanded[i * n..=i * n + i];
                    if let Some(packed) = column.as_slice() {
                        row.copy_from_slice(&packed[first..=first + i]);
                    } else {
                        for (j, x) in row.iter_mut().enumerate() {
                            *x = column[first + j];
                        }
                    }
                    for j in 0..i {
                        expanded[j * n + i] = expanded[i * n + j];
                    }
                }
                if let Some((c, count, occupation)) = occupied {
                    if count == 0 {
                        break;
                    }
                    general_mat_mul(
                        1.,
                        &b,
                        &c.slice(ndarray::s![.., ..count]),
                        0.,
                        &mut transformed,
                    );
                    general_mat_mul(occupation, &transformed, &transformed.t(), 1., &mut out);
                } else {
                    general_mat_mul(1., &b, density, 0., &mut transformed);
                    general_mat_mul(1., &transformed, &b, 1., &mut out);
                }
            }
            out
        })
        .collect();
    // Fixed panel order makes reduction independent of Rayon task scheduling.
    let mut result = Array2::zeros((n, n));
    for partial in partials {
        result += &partial;
    }
    Ok(result)
}

/// Symmetric real densities and finite pair factors are the contract of these
/// ground-state builds. Transition densities require a separate nonsymmetric
/// response contraction, rather than silently symmetrizing here.
fn validate(factors: &CholeskyFactors, density: &Array2<f64>) -> Result<()> {
    let n = factors.number_of_aos;
    ensure!(
        density.dim() == (n, n) && factors.vectors.nrows() == factors.number_of_pairs(),
        "factorized JK dimensions disagree"
    );
    ensure!(
        density
            .indexed_iter()
            .all(|((i, j), v)| v.is_finite() && (*v - density[(j, i)]).abs() < 1e-9)
            && match factors.vectors.as_slice_memory_order() {
                Some(values) => values.iter().all(|v| v.is_finite()),
                None => factors.vectors.iter().all(|v| v.is_finite()),
            },
        "factorized JK requires finite factors and a symmetric density"
    );
    Ok(())
}
