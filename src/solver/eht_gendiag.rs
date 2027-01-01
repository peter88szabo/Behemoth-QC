use anyhow::{anyhow, bail, Result};
use ndarray::Array2;

use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::numeric::linalg::{Backend, LinAlg};

/// Solve the generalized symmetric eigenproblem `H C = S C diag(e)` using Löwdin orthogonalization.
/// Returns `(eigenvalues, eigenvectors C)` where columns of `C` are molecular orbitals.
pub fn gendiag_lowdin(
    h: &Array2<f64>,
    s: &Array2<f64>,
    tol: f64,
) -> Result<(Vec<f64>, Array2<f64>)> {
    let (n, m) = h.dim();
    if n == 0 {
        return Ok((vec![], Array2::<f64>::zeros((0, 0))));
    }
    if n != m || s.dim() != (n, n) {
        bail!("gendiag_lowdin: H and S must be same-size square matrices");
    }

    // 1) X = S^{-1/2}
    let x = lowdin_orthogonalizer(s, tol)?;

    // 2) Solve in orthonormal basis.
    let linalg = LinAlg::new(Backend::Auto)?;
    let (evals, c) = diag_in_orthonormal_basis_with_linalg(&linalg, h, &x, 1)?;
    Ok((evals.to_vec(), c))
}

pub fn print_mo_summary(
    mo_energies: &[f64],
    mo_occ: &[u8],
    mo_coeffs: &Array2<f64>,
    ao_labels: &[String],
    top_n: usize,
) {
    let nao = ao_labels.len();
    println!();
    println!("Molecular orbitals (columns of C):");
    println!("  idx    occ        energy        top contributions");
    for (i, &e) in mo_energies.iter().enumerate() {
        let occ = mo_occ.get(i).copied().unwrap_or(0);
        let coeffs = mo_coeffs.column(i).to_vec();

        let mut contrib = (0..nao)
            .map(|mu| {
                let c = coeffs[mu];
                (c.abs(), c, &ao_labels[mu])
            })
            .collect::<Vec<_>>();
        contrib.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

        print!("  {:>3}   {:>3}   {:>12.6}   ", i + 1, occ, e);
        for (k, (_abs, c, label)) in contrib.into_iter().take(top_n).enumerate() {
            if k > 0 {
                print!(", ");
            }
            print!("{}:{:+.3}", label, c);
        }
        println!();
    }
}
