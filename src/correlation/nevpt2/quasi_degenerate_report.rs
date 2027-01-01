//! State-specific and mixed energies use independent indices. In a
//! near-degenerate manifold there may be no unique map between them.

use super::HARTREE_TO_EV;
use ndarray::Array2;
use std::fmt::Write;

#[cfg(test)]
#[path = "quasi_degenerate_report_tests.rs"]
mod tests;

/// Project the diagonal part of the effective Hamiltonian onto a
/// normalized eigenvector. The energy in Eh is Σₙ |Uₙₖ|² Eₙ(SS).
/// In the same basis Eₖ(QD) minus this value is the expectation of the
/// off-diagonal coupling. This definition is continuous under changes
/// of the weights and insensitive to the sign of a real eigenvector.
fn weights_and_diagonal(
    roots: &[(usize, f64)],
    vectors: &Array2<f64>,
    k: usize,
) -> (Vec<f64>, f64) {
    let weights: Vec<_> = vectors.column(k).iter().map(|u| u * u).collect();
    let diagonal = roots.iter().zip(&weights).map(|((_, e), w)| w * e).sum();
    (weights, diagonal)
}

/// Format the eigensolver output. Each root ID and energy is listed
/// once. The full squared-weight vector is given for every mixed state.
/// Ties within 1e-10 in probability count together for the diagnostic
/// only. No largest-weight assignment enters any energy or gap.
/// At an exact degeneracy the individual eigenvectors can rotate, so
/// only the full span is unique. Both gap columns use their own minima.
pub(super) fn tables(roots: &[(usize, f64)], values: &[f64], vectors: &Array2<f64>) -> String {
    let mut out = String::new();
    let lowest_ss = roots.iter().map(|&(_, e)| e).fold(f64::INFINITY, f64::min);
    let lowest_qd = values.iter().copied().fold(f64::INFINITY, f64::min);
    writeln!(out, "  State-specific SC-NEVPT2").unwrap();
    writeln!(out, "  CAS root        E(SS)/Eh       dE(SS)/eV").unwrap();
    for &(id, e) in roots {
        writeln!(
            out,
            "  {id:>8}  {e:17.10}    {:11.4}",
            (e - lowest_ss) * HARTREE_TO_EV
        )
        .unwrap();
    }
    writeln!(out, "  Mixed QD-NEVPT2 states").unwrap();
    write!(
        out,
        "  QD state        E(QD)/Eh       dE(QD)/eV      <Hdiag>/Eh     <Hoff>/Eh"
    )
    .unwrap();
    for &(id, _) in roots {
        write!(out, "   w(root {id})").unwrap();
    }
    writeln!(out).unwrap();
    let mut maxima = vec![Vec::<usize>::new(); roots.len()];
    for (k, &e) in values.iter().enumerate() {
        let (weights, diagonal) = weights_and_diagonal(roots, vectors, k);
        let largest = weights.iter().copied().fold(0., f64::max);
        write!(
            out,
            "  {k:>8}  {e:17.10}    {:11.4}  {diagonal:17.10}  {:12.5e}",
            (e - lowest_qd) * HARTREE_TO_EV,
            e - diagonal
        )
        .unwrap();
        for (i, &w) in weights.iter().enumerate() {
            write!(out, "   {w:10.8}").unwrap();
            if largest - w <= 1e-10 {
                maxima[i].push(k);
            }
        }
        writeln!(out).unwrap();
    }
    writeln!(
        out,
        "  Weights are squared CASSCF coefficients. <Hdiag> is their weighted mean of SS energies."
    )
    .unwrap();
    writeln!(out,"  <Hoff> is the off-diagonal contribution in this basis. Each gap uses its own lowest energy.").unwrap();
    for ((id, _), states) in roots.iter().zip(&maxima) {
        if states.len() > 1 {
            writeln!(
                out,
                "  CAS root {id} has a largest or tied weight in QD states {states:?}."
            )
            .unwrap();
        }
    }
    out
}
