//! The active-active alpha = 0 ERPA block for any reference state, ground or
//! excited, with GammCor's treatment of "negative excitations".
//!
//! # Why a general solver
//!
//! For the ground state `K_+ = A+B` and `K_- = A-B` of the active-active
//! block are positive definite and the symmetric RPA reduction applies. For
//! a reference that is an excited state the block also describes transitions
//! **down** to the lower roots: modes with `omega > 0` but negative metric
//! norm (Pernal, JCP 149, 204101 (2018), eq 42), and possibly `omega^2 < 0` or
//! complex roots. Neither matrix need be definite then.
//!
//! # GammCor's convention, followed here (`ERPAVECYX`, interpa.f)
//!
//! `K_- K_+ u = omega^2 u` is solved as a general eigenproblem; `u = X+Y`,
//! `v = X-Y = K_+ u / omega`, norm `u^T v = +-1`. Kept: real `omega^2 >`
//! [`SMALL_SQUARE`] with positive norm. Discarded: complex roots, `omega^2 <=`
//! [`SMALL_SQUARE`], and negative-norm modes ("negative excitations"; GammCor,
//! 2026: keeping them "may lead to kinks in PES (e.g. LiF, S1), it is safer to
//! remove them"). Discarded modes stay as zero columns of `U`, `V`, so AC0,
//! ACn and ffAC0 work in the subspace of kept modes without any change; the
//! block's actual `K^(0)` matrices are returned for `K^(1) = K - K^(0)`.
//!
//! # Degenerate modes
//!
//! A general eigensolver returns an arbitrary, non-biorthogonal basis inside
//! a degenerate cluster. Modes of different `omega^2` are biorthogonal
//! automatically (`u_k^T K_+ u_l = 0`); inside a cluster the symmetric metric
//! `N = U_c^T K_+ U_c / omega` is diagonalised and the cluster re-expanded in
//! its eigenvectors (GammCor's `ORTHO_DEGVEC` plays the same role). The norm
//! signs are those eigenvalues' signs.

use anyhow::{bail, ensure, Result};
use ndarray::{s, Array2};

use crate::numeric::linalg::{Backend, LinAlg};

#[cfg(all(test, any(feature = "openblas", feature = "intel-mkl")))]
#[path = "active_response_tests.rs"]
mod tests;

/// The positive small-frequency screen in Eh² (GammCor `Small`).
pub const SMALL_SQUARE: f64 = 1.0e-6;
/// Absolute threshold on the dimensionless response metric uᵀv.
pub const NULL_NORM: f64 = 1.0e-12;
/// Imaginary part above which an eigenvalue counts as complex.
const COMPLEX_TOLERANCE: f64 = 1.0e-10;
/// Relative tolerance on `omega^2` that defines a degenerate cluster.
const DEGENERACY: f64 = 1.0e-8;

/// Kept modes of the block (zero columns for discarded ones) and counts.
#[derive(Debug, Clone)]
pub struct ActiveModes {
    /// `omega` of kept modes; discarded modes carry 1.0 (their columns are zero).
    pub omega: Vec<f64>,
    pub u: Array2<f64>,
    pub v: Array2<f64>,
    pub discarded: DiscardedModes,
}

/// Discard reasons in solver order. A complex pair contributes two
/// eigenvalues. `zero_square` details part of `non_positive_square`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiscardedModes {
    /// Resolved real frequency with negative norm, a de-excitation.
    pub negative_norm: usize,
    /// Real ω² ≤ 0. Negative values correspond to imaginary frequencies.
    pub non_positive_square: usize,
    /// Exactly zero eigenvalues within `non_positive_square`.
    pub zero_square: usize,
    /// 0 < ω² ≤ `SMALL_SQUARE` (Eh²), screened before normalization.
    pub small_positive_square: usize,
    /// Positive resolved frequency but |uᵀv| ≤ `NULL_NORM`.
    pub null_norm: usize,
    /// Complex ω² beyond the imaginary-part tolerance.
    pub complex: usize,
}

impl DiscardedModes {
    /// Each eigenvalue contributes to exactly one summand.
    pub fn total(&self) -> usize {
        self.negative_norm
            + self.non_positive_square
            + self.small_positive_square
            + self.null_norm
            + self.complex
    }
}

impl std::fmt::Display for DiscardedModes {
    /// Both the single-state and excitation reports use these six
    /// mutually exclusive bins in the same order.
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "negative norm {}, negative ω² {}, zero ω² {}, small positive ω² {}, near-null norm {}, complex ω² {}",
            self.negative_norm, self.non_positive_square.saturating_sub(self.zero_square),
            self.zero_square, self.small_positive_square, self.null_norm, self.complex)
    }
}

/// General eigen-decomposition of a real square matrix: `(re, im)` eigenvalues
/// and the real parts of the right eigenvectors (columns).
#[cfg(any(feature = "openblas", feature = "intel-mkl"))]
fn general_eigen(matrix: &Array2<f64>) -> Result<(Vec<f64>, Vec<f64>, Array2<f64>)> {
    use ndarray_linalg::Eig;
    let (values, vectors) = matrix.eig()?;
    let re = values.iter().map(|z| z.re).collect();
    let im = values.iter().map(|z| z.im).collect();
    let vec_re = vectors.mapv(|z| z.re);
    Ok((re, im, vec_re))
}

#[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
fn general_eigen(_matrix: &Array2<f64>) -> Result<(Vec<f64>, Vec<f64>, Array2<f64>)> {
    bail!("the active-active ERPA block of a general reference needs a LAPACK build (openblas or intel-mkl)")
}

/// Kept modes of the normalised active-active block (`plus = K_+`,
/// `minus = K_-`, both symmetric).
pub fn solve_active_block(plus: &Array2<f64>, minus: &Array2<f64>) -> Result<ActiveModes> {
    let n = plus.nrows();
    ensure!(plus.dim() == (n, n) && minus.dim() == (n, n), "active block shapes differ");
    ensure!(plus.iter().chain(minus).all(|v| v.is_finite()), "non-finite active response matrix");
    let product = minus.dot(plus); // K_- K_+ u = omega^2 u
    ensure!(
        product.iter().all(|v| v.is_finite()),
        "non-finite active response product"
    );
    let (re, im, vectors) = general_eigen(&product)?;

    let mut discarded = DiscardedModes::default();
    // candidates: real omega^2 > SMALL_SQUARE, residual-checked
    let mut candidates: Vec<(f64, usize)> = Vec::new();
    for k in 0..n {
        ensure!(
            re[k].is_finite() && im[k].is_finite(),
            "non-finite active response eigenvalue"
        );
        if im[k].abs() > COMPLEX_TOLERANCE * re[k].abs().max(1.0) {
            discarded.complex += 1;
            continue;
        }
        if re[k] <= 0.0 {
            discarded.non_positive_square += 1;
            discarded.zero_square += usize::from(re[k] == 0.0);
            continue;
        }
        if re[k] <= SMALL_SQUARE {
            discarded.small_positive_square += 1;
            continue;
        }
        let u = vectors.column(k);
        let residual = (&product.dot(&u) - &u.mapv(|x| x * re[k])).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let scale = u.iter().fold(0.0_f64, |m, x| m.max(x.abs())) * re[k].abs().max(1.0);
        ensure!(
            residual <= 1.0e-8 * scale.max(1e-300),
            "general eigensolver returned an inaccurate eigenvector (residual {residual:.2e}) in the active-active block"
        );
        candidates.push((re[k], k));
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

    let linalg = LinAlg::new(Backend::Auto)?;
    let mut omega_out = vec![1.0; n];
    let mut u_out = Array2::<f64>::zeros((n, n));
    let mut v_out = Array2::<f64>::zeros((n, n));
    let mut column = 0;
    let mut i = 0;
    while i < candidates.len() {
        // cluster of (nearly) equal omega^2
        let mut j = i + 1;
        while j < candidates.len() && (candidates[j].0 - candidates[i].0).abs() <= DEGENERACY * candidates[i].0.max(1.0) {
            j += 1;
        }
        let cluster: Vec<usize> = candidates[i..j].iter().map(|c| c.1).collect();
        let square: f64 = candidates[i..j].iter().map(|c| c.0).sum::<f64>() / (j - i) as f64;
        let omega = square.sqrt();
        // orthonormalise the cluster first (geev vectors may be nearly parallel)
        let raw = Array2::from_shape_fn((n, cluster.len()), |(r, c)| vectors[(r, cluster[c])]);
        let gram = raw.t().dot(&raw);
        let (gram_values, gram_vectors) = linalg.eigh(&gram)?;
        let largest = gram_values.iter().copied().fold(0.0, f64::max);
        let mut basis_cols = Vec::new();
        for (c, &value) in gram_values.iter().enumerate() {
            if value > 1.0e-10 * largest {
                basis_cols.push(raw.dot(&gram_vectors.column(c)).mapv(|x| x / value.sqrt()));
            }
        }
        let basis = Array2::from_shape_fn((n, basis_cols.len()), |(r, c)| basis_cols[c][r]);
        // metric N = U^T K_+ U / omega, diagonalised
        let metric = basis.t().dot(&plus.dot(&basis)).mapv(|x| x / omega);
        let metric = 0.5 * (&metric + &metric.t());
        let (norms, rotation) = linalg.eigh(&metric)?;
        for (c, &norm) in norms.iter().enumerate() {
            ensure!(norm.is_finite(), "non-finite active response metric norm");
            if norm.abs() <= NULL_NORM {
                discarded.null_norm += 1;
                continue;
            }
            if norm < 0.0 {
                discarded.negative_norm += 1;
                continue;
            }
            let u = basis.dot(&rotation.column(c)).mapv(|x| x / norm.sqrt());
            let v = plus.dot(&u).mapv(|x| x / omega);
            ensure!(column < n, "more kept modes than the block dimension");
            u_out.slice_mut(s![.., column]).assign(&u);
            v_out.slice_mut(s![.., column]).assign(&v);
            omega_out[column] = omega;
            column += 1;
        }
        // nearly parallel geev vectors would lose physical modes: refuse
        ensure!(
            basis.ncols() == cluster.len(),
            "active-active block: a degenerate cluster at omega^2 = {square:.6e} spans only {} of {} dimensions",
            basis.ncols(),
            cluster.len()
        );
        i = j;
    }
    if column + discarded.total() != n {
        bail!("active-active block: {column} kept + {} discarded modes for a block of {n}", discarded.total());
    }
    Ok(ActiveModes { omega: omega_out, u: u_out, v: v_out, discarded })
}
