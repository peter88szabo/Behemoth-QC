use anyhow::{ensure, Result};
use ndarray::Array2;

use super::types::CasciState;

pub fn root_overlap_matrix(
    old_states: &[CasciState],
    new_states: &[CasciState],
) -> Result<Array2<f64>> {
    ensure!(!old_states.is_empty(), "old CASCI state list is empty");
    ensure!(!new_states.is_empty(), "new CASCI state list is empty");
    let dim = old_states[0].ci_vector.len();
    for state in old_states {
        ensure!(
            state.ci_vector.len() == dim,
            "old CI vector dimension mismatch"
        );
    }
    for state in new_states {
        ensure!(
            state.ci_vector.len() == dim,
            "new CI vector dimension mismatch"
        );
    }

    let mut overlaps = Array2::<f64>::zeros((old_states.len(), new_states.len()));
    for (i, old) in old_states.iter().enumerate() {
        for (j, new) in new_states.iter().enumerate() {
            overlaps[(i, j)] = old.ci_vector.dot(&new.ci_vector);
        }
    }
    Ok(overlaps)
}

pub fn state_averaged_energy(states: &[CasciState], weights: &[f64]) -> Result<f64> {
    ensure!(!states.is_empty(), "CASCI state list is empty");
    ensure!(states.len() == weights.len(), "state weight count mismatch");
    let weight_sum: f64 = weights.iter().sum();
    ensure!(
        (weight_sum - 1.0).abs() < 1.0e-10,
        "state-average weights must sum to one"
    );
    Ok(states
        .iter()
        .zip(weights.iter())
        .map(|(state, weight)| state.energy * weight)
        .sum())
}
