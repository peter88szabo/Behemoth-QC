//! Joint character matching for a two-surface intersection search.
//!
//! A penalty depending on the mean energy and the absolute splitting
//! is invariant to exchange of the two states. At a degeneracy one can
//! identify their span even if neither individual eigenvector has a
//! unique label. No gradient of an arbitrarily mixed eigenvector is used.
use super::{overlap_matrix, select_score, ResponseWavefunction};
use anyhow::{ensure, Result};
use ndarray::Array2;

/// Area spanned by two unit response densities. Coupled X+Y densities
/// need not be mutually orthogonal under the positive inner product.
fn area(a: &[Array2<f64>], b: &[Array2<f64>]) -> f64 {
    let overlap: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(u, v)| u * v).sum::<f64>())
        .sum();
    (1. - overlap * overlap).max(0.).sqrt()
}

/// Check independence before accepting or saving the initial pair.
pub(super) fn validate_pair(anchor: &ResponseWavefunction) -> Result<()> {
    ensure!(
        anchor.roots.len() == 2 && area(&anchor.roots[0], &anchor.roots[1]) > 1e-6,
        "MECI transition densities do not span two independent states"
    );
    Ok(())
}

/// Match two distinct members of the solved window jointly. For overlap
/// matrix M the oriented area |det M| / sqrt(det G_old det G_new) equals
/// the product of the two principal cosines. This is invariant to rotations
/// or sign changes inside either span. Exclude linearly dependent pairs,
/// and insist that the best span is unique relative to all competing pairs.
pub(super) fn select_pair(
    anchor: &ResponseWavefunction,
    current: &ResponseWavefunction,
    minimum: f64,
    margin: f64,
    track_labels: bool,
) -> Result<([usize; 2], f64)> {
    ensure!(
        anchor.roots.len() == 2 && current.roots.len() >= 2,
        "MECI following needs two distinct roots"
    );
    let overlaps = overlap_matrix(anchor, current)?;
    let norm = area(&anchor.roots[0], &anchor.roots[1]);
    ensure!(
        norm > 1e-6,
        "the initial MECI transition densities do not span two independent states"
    );
    let mut candidates = Vec::new();
    let mut scores = Vec::new();
    for i in 0..current.roots.len() {
        for j in i + 1..current.roots.len() {
            let denom = area(&current.roots[i], &current.roots[j]);
            if denom <= 1e-6 {
                continue;
            }
            let det = overlaps[(0, i)] * overlaps[(1, j)] - overlaps[(0, j)] * overlaps[(1, i)];
            candidates.push([i, j]);
            scores.push(det.abs() / (norm * denom));
        }
    }
    let choice = select_score(&scores, minimum, margin)?;
    let [i, j] = candidates[choice];
    let direct = overlaps[(0, i)].abs() + overlaps[(1, j)].abs();
    let exchange = overlaps[(0, j)].abs() + overlaps[(1, i)].abs();
    // In a rotated subspace the permutation may be undefined. In this
    // case choose both adiabatic eigenstates in energy order. Using the
    // same state twice would falsely give zero gap and zero gap force.
    let pair = if track_labels && exchange > direct + margin {
        [j, i]
    } else {
        [i, j]
    };
    if (exchange - direct).abs() <= margin {
        println!("  MECI pair retained as a subspace, individual labels are ambiguous");
    }
    Ok((pair, scores[choice]))
}

/// A unique-state derivative is ill-defined if an external root is
/// degenerate within response accuracy. Within an identified MECI pair
/// the objective is symmetric in the two labels and this check is applied
/// to the pair boundary only. Energies and resolution are in Hartree.
pub(super) fn isolated(energies: &[f64], chosen: &[usize], resolution: f64) -> Result<()> {
    ensure!(
        resolution.is_finite() && resolution > 0.0 && energies.iter().all(|e| e.is_finite()),
        "invalid response resolution or excitation energy in state tracking"
    );
    for &i in chosen {
        for (j, &energy) in energies.iter().enumerate() {
            if !chosen.contains(&j) {
                let gap = (energies[i] - energy).abs();
                ensure!(gap>resolution,
                    "state {} is unresolved from outside state {} (gap {gap:.3e} Eh, resolution {resolution:.3e} Eh). An individual gradient cannot identify this state",i+1,j+1);
            }
        }
    }
    Ok(())
}
