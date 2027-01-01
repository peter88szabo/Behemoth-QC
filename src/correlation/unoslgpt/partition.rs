//! From an M_S = 0 UHF determinant to geminal subspaces (theory note, Sec. 3).
//!
//! The occupied alpha and beta orbitals are rotated into corresponding
//! (Lowdin-paired) orbitals, `<a_mu|b_nu> = lambda_mu delta_mu_nu`, from the
//! symmetric eigenproblem of `M^T M` with `M = A^T S B`. Each pair gives the
//! two UHF natural orbitals
//!
//! ```text
//! i = (a + b) / sqrt(2 + 2 lambda),   occupation 1 + lambda
//! j = (a - b) / sqrt(2 - 2 lambda),   occupation 1 - lambda
//! ```
//!
//! Building the pairs this way, instead of matching density eigenvalues n and
//! 2 - n, stays unambiguous for degenerate pairs (O2's two pi pairs). A pair is
//! split -- a two-orbital subspace {i, j} -- when `1 - lambda` exceeds the
//! threshold; otherwise it is the one-orbital subspace {i}. The virtual space
//! is the orthogonal complement of all subspace orbitals; the theory is
//! invariant to rotations inside it, so any orthonormal basis will do.

use anyhow::{bail, ensure, Result};
use ndarray::{s, Array1, Array2};

use crate::hamiltonian::hartree_fock::UhfResult;
use crate::numeric::linalg::LinAlg;

/// Weak-partner occupations below this are never split: the partner orbital
/// would be numerical noise.
const MIN_SPLIT: f64 = 1.0e-8;

/// Geminal subspaces and the virtual space in the UNO basis.
#[derive(Clone, Debug)]
pub(crate) struct GeminalPartition {
    /// AO x MO coefficients: the subspace orbitals first, subspace by
    /// subspace (for a split pair the strong UNO `i`, then its partner `j`),
    /// then the virtual orbitals.
    pub coefficients: Array2<f64>,
    /// MO indices of each geminal subspace, one or two.
    pub subspaces: Vec<Vec<usize>>,
    /// Corresponding-orbital overlap `lambda_mu` of each subspace's UHF pair.
    pub overlaps: Vec<f64>,
    /// Number of subspace (geminal) orbitals; MO indices `0..n_geminal`.
    pub n_geminal: usize,
}

impl GeminalPartition {
    pub fn n_mo(&self) -> usize {
        self.coefficients.ncols()
    }

    pub fn n_virtual(&self) -> usize {
        self.n_mo() - self.n_geminal
    }

    /// The subspace that holds MO `p`, or `None` for a virtual orbital.
    pub fn owner(&self) -> Vec<Option<usize>> {
        let mut owner = vec![None; self.n_mo()];
        for (mu, orbitals) in self.subspaces.iter().enumerate() {
            for &p in orbitals {
                owner[p] = Some(mu);
            }
        }
        owner
    }

    /// Indices of the split (two-orbital) subspaces.
    pub fn split_subspaces(&self) -> Vec<usize> {
        (0..self.subspaces.len()).filter(|&mu| self.subspaces[mu].len() == 2).collect()
    }
}

/// UNO subspaces of a converged M_S = 0 UHF determinant.
pub(crate) fn partition_from_uhf(
    uhf: &UhfResult,
    split_threshold: f64,
    linalg: &LinAlg,
) -> Result<GeminalPartition> {
    let pairs = uhf.alpha_electrons;
    if uhf.beta_electrons != pairs {
        bail!(
            "UNOSLGPT2 needs an M_S = 0 UHF determinant (equal alpha and beta electrons); got {} and {}",
            uhf.alpha_electrons,
            uhf.beta_electrons
        );
    }
    let s_ao = &uhf.overlap;
    let ca = &uhf.alpha_molecular_orbitals;
    let cb = &uhf.beta_molecular_orbitals;
    let n_mo = ca.ncols();
    ensure!(cb.ncols() == n_mo, "alpha and beta orbital counts differ");
    ensure!(pairs > 0 && pairs <= n_mo, "no occupied pairs");

    let a = ca.slice(s![.., ..pairs]).to_owned();
    let b = cb.slice(s![.., ..pairs]).to_owned();
    let m = linalg.matmul(&linalg.matmul(&a.t().to_owned(), s_ao), &b);

    // Right singular vectors from M^T M, in descending singular value order.
    let (w, v) = linalg.eigh(&linalg.matmul(&m.t().to_owned(), &m))?;
    let mut order: Vec<usize> = (0..pairs).collect();
    order.sort_by(|&x, &y| w[y].partial_cmp(&w[x]).unwrap_or(std::cmp::Ordering::Equal));
    let v = Array2::from_shape_fn((pairs, pairs), |(r, c)| v[(r, order[c])]);
    let sigma: Vec<f64> = order.iter().map(|&k| w[k].max(0.0).sqrt()).collect();

    // Left singular vectors u = M v / sigma; the null part is completed by
    // the complement of the vectors found (any pairing is valid there).
    let mut u = Array2::<f64>::zeros((pairs, pairs));
    let mut found = 0;
    for k in 0..pairs {
        if sigma[k] > 1.0e-7 {
            let column = m.dot(&v.column(k)) / sigma[k];
            u.column_mut(k).assign(&column);
            found += 1;
        }
    }
    if found < pairs {
        let projector = Array2::<f64>::eye(pairs)
            - linalg.matmul(
                &u.slice(s![.., ..found]).to_owned(),
                &u.slice(s![.., ..found]).t().to_owned(),
            );
        let (pw, pv) = linalg.eigh(&projector)?;
        let mut idx: Vec<usize> = (0..pairs).collect();
        idx.sort_by(|&x, &y| pw[y].partial_cmp(&pw[x]).unwrap_or(std::cmp::Ordering::Equal));
        for (slot, k) in (found..pairs).enumerate() {
            u.column_mut(k).assign(&pv.column(idx[slot]));
        }
    }

    let a_paired = linalg.matmul(&a, &u);
    let b_paired = linalg.matmul(&b, &v);

    let n_ao = ca.nrows();
    let mut geminal_columns: Vec<Array1<f64>> = Vec::new();
    let mut subspaces = Vec::with_capacity(pairs);
    let mut overlaps = Vec::with_capacity(pairs);
    for k in 0..pairs {
        let lambda = sigma[k].min(1.0);
        let ak = a_paired.column(k);
        let bk = b_paired.column(k);
        let strong = (&ak + &bk) / (2.0 + 2.0 * lambda).sqrt();
        let first = geminal_columns.len();
        geminal_columns.push(strong);
        // Below 1e-8 the weak partner (a - b)/sqrt(2 - 2 lambda) is round-off.
        if 1.0 - lambda > split_threshold.max(MIN_SPLIT) {
            let weak = (&ak - &bk) / (2.0 - 2.0 * lambda).sqrt();
            geminal_columns.push(weak);
            subspaces.push(vec![first, first + 1]);
        } else {
            subspaces.push(vec![first]);
        }
        overlaps.push(lambda);
    }
    let n_geminal = geminal_columns.len();
    ensure!(n_geminal <= n_mo, "more geminal orbitals than molecular orbitals");

    // Virtual space: the complement of the geminal orbitals within the span
    // of the (complete, S-orthonormal) alpha orbitals.
    let mut c_g = Array2::<f64>::zeros((n_ao, n_geminal));
    for (p, column) in geminal_columns.iter().enumerate() {
        c_g.column_mut(p).assign(column);
    }
    let g = linalg.matmul(&linalg.matmul(&ca.t().to_owned(), s_ao), &c_g);
    let projector = Array2::<f64>::eye(n_mo) - linalg.matmul(&g, &g.t().to_owned());
    let (pw, pv) = linalg.eigh(&projector)?;
    let mut idx: Vec<usize> = (0..n_mo).collect();
    idx.sort_by(|&x, &y| pw[y].partial_cmp(&pw[x]).unwrap_or(std::cmp::Ordering::Equal));
    let n_virtual = n_mo - n_geminal;
    for &k in idx.iter().take(n_virtual) {
        ensure!(
            (pw[k] - 1.0).abs() < 1.0e-6,
            "the geminal orbitals are not orthonormal (complement eigenvalue {:.3e})",
            pw[k]
        );
    }
    let mut coefficients = Array2::<f64>::zeros((n_ao, n_mo));
    coefficients.slice_mut(s![.., ..n_geminal]).assign(&c_g);
    for (slot, &k) in idx.iter().take(n_virtual).enumerate() {
        let column = ca.dot(&pv.column(k));
        coefficients.column_mut(n_geminal + slot).assign(&column);
    }

    // Orthonormality check of the whole basis.
    let metric = linalg.matmul(&linalg.matmul(&coefficients.t().to_owned(), s_ao), &coefficients);
    let error = (&metric - &Array2::<f64>::eye(n_mo))
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    ensure!(error < 1.0e-8, "UNO basis is not orthonormal (largest error {error:.3e})");

    Ok(GeminalPartition {
        coefficients,
        subspaces,
        overlaps,
        n_geminal,
    })
}
