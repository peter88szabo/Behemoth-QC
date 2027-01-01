//! A reproducible basis inside sets of degenerate canonical orbitals.
//!
//! Diagonalising the inactive or virtual Fock block fixes each orbital only up
//! to a rotation among orbitals of equal energy (the two components of a `pi`
//! pair, say), and which rotation the eigensolver returns depends on rounding
//! -- in practice on the thread count. CASSCF does not care; SC-NEVPT2 does:
//! its `S_rs` (and `S_ij`) perturbers are contracted per orbital pair, so
//! N2 CAS(10,10)/cc-pVDZ gave E(2) values 7.8e-6 Eh apart on 4 and 8 threads
//! (PySCF moves by the same amount when such a pair is rotated by hand).
//!
//! Each set of orbitals within `tolerance` of each other in energy is rotated
//! to the eigenvectors of a fixed tie-breaker, the AO-weighted overlap
//!
//! ```text
//! M = (S C)^T W (S C),   W = diag(1 + mu / n_ao)
//! ```
//!
//! which is non-degenerate for any set the Fock matrix leaves degenerate
//! unless the set's AO weights coincide exactly. For a linear molecule on a
//! Cartesian axis, `x`- and `y`-type functions do not mix in `S C`, so the
//! `pi` pairs come out aligned with the axes. Each orbital's largest
//! coefficient is then made positive. This fixes the numbers, not the method:
//! SC-NEVPT2 stays non-invariant to these rotations, and PySCF or ORCA may sit
//! on another member of the family.

use anyhow::Result;
use ndarray::Array2;

use super::orbital_subspace::small_eigh;

/// Orbitals closer than this in energy (Eh) count as degenerate.
pub const DEGENERACY_TOLERANCE: f64 = 1.0e-6;

/// `block` lists orbitals in ascending order of `energies` (as
/// `diagonalise_block` leaves them); returns how many orbitals were rotated.
pub fn fix_degenerate_sets(
    orbitals: &mut Array2<f64>,
    overlap: &Array2<f64>,
    block: &[usize],
    energies: &[f64],
    tolerance: f64,
) -> Result<usize> {
    let n_ao = orbitals.nrows();
    let weights: Vec<f64> = (0..n_ao).map(|mu| 1.0 + mu as f64 / n_ao as f64).collect();
    let mut rotated = 0;
    let mut first = 0;
    while first < block.len() {
        let mut last = first;
        while last + 1 < block.len() && (energies[last + 1] - energies[last]).abs() < tolerance {
            last += 1;
        }
        let set = &block[first..=last];
        first = last + 1;
        if set.len() < 2 {
            continue;
        }
        let columns = Array2::from_shape_fn((n_ao, set.len()), |(mu, a)| orbitals[(mu, set[a])]);
        let projected = overlap.dot(&columns);
        let weighted = Array2::from_shape_fn(projected.dim(), |(mu, a)| weights[mu] * projected[(mu, a)]);
        let tie_breaker = projected.t().dot(&weighted);
        let (_, vectors) = small_eigh(&((&tie_breaker + &tie_breaker.t()) * 0.5))?;
        let new = columns.dot(&vectors);
        for (a, &orbital) in set.iter().enumerate() {
            let column = new.column(a);
            let largest = column.iter().copied().fold(0.0_f64, |best, x| if x.abs() > best.abs() + 1.0e-12 { x } else { best });
            let sign = if largest < 0.0 { -1.0 } else { 1.0 };
            orbitals.column_mut(orbital).assign(&column.mapv(|x| sign * x));
        }
        rotated += set.len();
    }
    Ok(rotated)
}
