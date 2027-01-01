//! Pivoted Cholesky of the full ERI supermatrix with LAPACK `dpstrf`.
//!
//! The pair-pair matrix `M[P, Q] = (P|Q)` (P, Q canonical AO pairs) is
//! symmetric positive semidefinite, and LAPACK's `dpstrf` factors it as
//! `M = Pi L L^T Pi^T` with complete (diagonal) pivoting, stopping once the
//! largest remaining diagonal is below the given tolerance. `B = Pi L`
//! restricted to the computed rank are the Cholesky vectors.
//!
//! This holds the whole `N_pair^2` matrix: 0.2 GB at 100 basis functions,
//! 3.2 GB at 200, 51 GB at 400. It is the validation path and the right one
//! for small systems -- blocked, BLAS-3, and with the tolerance semantics the
//! error bound needs. Large systems need the two-step algorithm, which only
//! ever computes the columns it pivots on.

use anyhow::{bail, ensure, Result};
use ndarray::Array2;
use std::os::raw::c_int;

use super::factors::CholeskyFactors;
use crate::molecule_integrals::PackedAoEri;

extern "C" {
    fn dpstrf_(
        uplo: *const u8,
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        piv: *mut c_int,
        rank: *mut c_int,
        tol: *const f64,
        work: *mut f64,
        info: *mut c_int,
    );
}

/// Largest supermatrix this path accepts, in MB.
pub const DEFAULT_MEMORY_LIMIT_MB: usize = 8192;

/// Pivoted Cholesky vectors of `eris` to `threshold`.
pub fn cholesky_from_packed(
    eris: &PackedAoEri,
    threshold: f64,
    memory_limit_mb: usize,
) -> Result<CholeskyFactors> {
    ensure!(threshold > 0.0, "Cholesky threshold must be positive");
    let n_ao = eris.number_of_aos();
    let n_pair = n_ao * (n_ao + 1) / 2;
    let needed_mb = n_pair * n_pair * 8 / (1024 * 1024);
    ensure!(
        needed_mb <= memory_limit_mb,
        "full-supermatrix Cholesky needs {needed_mb} MB for {n_ao} basis functions \
         (limit {memory_limit_mb} MB); use the two-step decomposition"
    );

    // Column-major lower triangle; the matrix is symmetric, so this is also
    // the row-major upper one.
    let mut matrix = vec![0.0_f64; n_pair * n_pair];
    for p in 0..n_pair {
        let row = eris.pair_row(p);
        for (q, &value) in row.iter().enumerate() {
            matrix[p + q * n_pair] = value;
            matrix[q + p * n_pair] = value;
        }
    }

    let n = n_pair as c_int;
    let mut piv = vec![0 as c_int; n_pair];
    let mut rank: c_int = 0;
    let mut work = vec![0.0_f64; 2 * n_pair];
    let mut info: c_int = 0;
    unsafe {
        dpstrf_(
            &b'L',
            &n,
            matrix.as_mut_ptr(),
            &n,
            piv.as_mut_ptr(),
            &mut rank,
            &threshold,
            work.as_mut_ptr(),
            &mut info,
        );
    }
    // INFO = 1 means the matrix is (numerically) rank deficient at the
    // tolerance, which is the expected outcome here.
    if info < 0 {
        bail!("DPSTRF: argument {} was invalid", -info);
    }
    let rank = rank as usize;

    // B = Pi L: row piv[i]-1 of B is row i of L, first `rank` columns.
    let mut vectors = Array2::<f64>::zeros((n_pair, rank));
    for column in 0..rank {
        for i in column..n_pair {
            let target = piv[i] as usize - 1;
            vectors[(target, column)] = matrix[i + column * n_pair];
        }
    }
    let pivots = piv[..rank].iter().map(|&p| p as usize - 1).collect();
    Ok(CholeskyFactors {
        number_of_aos: n_ao,
        vectors,
        threshold,
        pivots,
        auxiliary_basis: None,
    })
}
