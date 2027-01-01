//! Following CI roots by overlap between macro-iterations.
//!
//! The CI solver returns roots in energy order. When two states cross during
//! the orbital optimisation -- common in state-specific excited-state CASSCF
//! and whenever the weights are unequal -- "root 1" at one set of orbitals is
//! "root 2" at the next, the weighted energy jumps between two surfaces, and
//! the optimisation oscillates. Following each state by the overlap of its CI
//! vector with the previous iteration's keeps the weights attached to
//! states rather than to energy ranks (PySCF `follow_state`, OpenMolcas
//! root selection by overlap).
//!
//! A few more roots than the weighted ones are solved, so a state can still be
//! followed after another has dropped below it.

use ndarray::Array2;

use super::transform::ActiveSpaceAtOrbitals;

/// Roots solved beyond the weighted ones, so a crossing state stays in reach.
pub const EXTRA_ROOTS: usize = 2;

/// A permutation of the current roots: for each of the first `tracked`
/// previous states, the current root it overlaps most (each current root used
/// once, largest overlaps assigned first), then the unassigned roots in
/// energy order.
pub fn follow(previous: &Array2<f64>, current: &Array2<f64>, tracked: usize) -> Vec<usize> {
    let n_current = current.ncols();
    let tracked = tracked.min(previous.ncols()).min(n_current);
    let mut overlaps = Vec::with_capacity(tracked * n_current);
    for k in 0..tracked {
        for j in 0..n_current {
            let value = previous.column(k).dot(&current.column(j)).abs();
            overlaps.push((value, k, j));
        }
    }
    overlaps.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut assigned: Vec<Option<usize>> = vec![None; tracked];
    let mut used = vec![false; n_current];
    for (_, k, j) in overlaps {
        if assigned[k].is_none() && !used[j] {
            assigned[k] = Some(j);
            used[j] = true;
        }
    }
    let mut order: Vec<usize> = assigned.into_iter().flatten().collect();
    order.extend((0..n_current).filter(|j| !used[*j]));
    order
}

/// Reorder the roots of a CI solution in place.
pub fn reorder(solved: &mut ActiveSpaceAtOrbitals, order: &[usize]) {
    let vectors = solved.ci_vectors.clone();
    for (target, &source) in order.iter().enumerate() {
        solved.ci_vectors.column_mut(target).assign(&vectors.column(source));
    }
    let energies = solved.state_energies.clone();
    solved.state_energies = order.iter().map(|&j| energies[j]).collect();
    if solved.spin_squared.len() == energies.len() {
        let spins = solved.spin_squared.clone();
        solved.spin_squared = order.iter().map(|&j| spins[j]).collect();
    }
    solved.energy = solved.state_energies[0];
}
