//! Reproducible starting occupations for degenerate open shells.

use anyhow::{ensure, Result};
use ndarray::{s, Array1, Array2};

/// Choose a basis in the first spin KS eigenspace straddling the occupation
/// boundary, only when that space is unresolved to roundoff. Energies are in
/// Eh in ascending order. The columns C are orthonormal in the AO metric S.
///
/// A cold start for a linear radical can give a degenerate pair of π orbitals
/// with a single electron. Any rotation of the pair diagonalizes this first
/// matrix. The arbitrary eigenvectors returned by a solver can otherwise turn
/// tiny changes in the Fock summation into order-one changes of the initial
/// density. A finite angular quadrature can resolve those different starting
/// orientations into slightly different stationary points.
///
/// For the unresolved block B project each AO into it. Its coordinates are
/// the corresponding row of S B. Orthogonalize the projections in descending
/// order of remaining norm, breaking numerical ties by AO index. Replacing
/// B by B Q rotates the projection rows by Q and the rotation matrix by Qᵀ,
/// so the oriented orbitals are independent of the original eigensolver
/// gauge. This is a choice within a degeneracy, with no energy or level shift.
/// It depends on the AO order. Never apply it to a supplied state, or after
/// the first update. All later convergence and occupation tests still apply.
pub(super) fn orient_initial_frontier(
    energies: &Array1<f64>,
    orbitals: &mut Array2<f64>,
    overlap: &Array2<f64>,
    occupied: usize,
) -> Result<()> {
    let n = energies.len();
    if occupied == 0 || occupied == n {
        return Ok(());
    }
    // Same physical energy scale as the occupied-projector verification.
    // Always refer to the central gap, so small adjacent gaps cannot chain.
    let scale = energies[0].abs().max(energies[n - 1].abs()).max(1.0);
    let tiny = 32.0 * f64::EPSILON * scale;
    let frontier = 0.5 * (energies[occupied - 1] + energies[occupied]);
    let mut lo = occupied;
    while lo > 0 && (energies[lo - 1] - frontier).abs() <= tiny {
        lo -= 1;
    }
    let mut hi = occupied;
    while hi < n && (energies[hi] - frontier).abs() <= tiny {
        hi += 1;
    }
    if lo == occupied || hi == occupied {
        return Ok(());
    }

    let block = orbitals.slice(s![.., lo..hi]);
    let mut projected = overlap.dot(&block);
    let width = hi - lo;
    let mut rotation = Array2::<f64>::zeros((width, width));
    for k in 0..width {
        let norms: Vec<_> = projected
            .rows()
            .into_iter()
            .map(|row| row.dot(&row))
            .collect();
        let best = norms.iter().copied().fold(0.0, f64::max);
        ensure!(
            best.is_finite() && best > 0.0,
            "UKS initial frontier lost rank"
        );
        // Equivalent directions can differ in their last few bits. A
        // relative √ε tie band retains at least half the significant digits.
        let pivot = norms
            .iter()
            .position(|&x| x >= best * (1.0 - f64::EPSILON.sqrt()))
            .unwrap();
        let mut axis = projected.row(pivot).to_owned();
        // Reorthogonalize the pivot to protect the spin metric when the AO
        // projections differ in size in a diffuse basis.
        for previous in rotation.columns().into_iter().take(k) {
            axis.scaled_add(-previous.dot(&axis), &previous);
        }
        let norm = axis.dot(&axis).sqrt();
        ensure!(
            norm.is_finite() && norm > 0.0,
            "singular initial UKS frontier"
        );
        axis /= norm;
        rotation.column_mut(k).assign(&axis);
        for mut row in projected.rows_mut() {
            row.scaled_add(-row.dot(&axis), &axis);
        }
    }
    let oriented = block.dot(&rotation);
    orbitals.slice_mut(s![.., lo..hi]).assign(&oriented);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// A signed rotation of an unresolved pair must leave the chosen
    /// direction unchanged even in a nonorthogonal-coordinate metric.
    #[test]
    fn cold_start_uses_the_same_occupied_axis_for_rotated_degenerate_pairs() {
        let s = array![[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let initial = array![[0.5, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, 0.8, -0.6]];
        let mut c = initial.clone();
        orient_initial_frontier(&array![-1.0, 0.1, 0.1 + f64::EPSILON], &mut c, &s, 2).unwrap();
        let target = array![[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!((&c - &target).iter().all(|v| v.abs() < 1e-14));
        assert!((c.t().dot(&s).dot(&c) - Array2::<f64>::eye(3))
            .iter()
            .all(|v| v.abs() < 1e-14));
        for occupied in [0, 1, 2, 3] {
            let mut c = initial.clone();
            orient_initial_frontier(&array![-1.0, 0.1, 0.1 + 1e-11], &mut c, &s, occupied).unwrap();
            assert_eq!(c, initial);
        }
    }
}
