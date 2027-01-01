use anyhow::Result;
use ndarray::Array2;

use super::pair_hamiltonian::{solve_all_subspaces, solve_subspace};
use super::types::{
    OrbitalPool, RassolovMigrationEvent, RassolovSsgOptions, SolvedSubspace, WorkingSubspace,
};

/// Optimize Arai subspaces by direct energy-tested orbital-pair migration.
///
/// This deliberately uses the robust migration criterion described in the
/// implementation notes rather than the closed-form Rassolov screen. For each
/// non-parent orbital pair, the code tries moving it from its current geminal
/// to another geminal, rediagonalizes only the two affected local pair
/// Hamiltonians, and accepts the move only if the total reference-subtracted
/// SSG correction decreases by more than the migration threshold.
pub(crate) fn optimize_subspaces_by_migration(
    pool: &OrbitalPool,
    subspaces: &mut Vec<WorkingSubspace>,
    transition_charges: &[Array2<f64>],
    gamma_atom: &Array2<f64>,
    options: &RassolovSsgOptions,
) -> Result<(Vec<SolvedSubspace>, Vec<RassolovMigrationEvent>, usize)> {
    let mut solved = solve_all_subspaces(pool, subspaces, transition_charges, gamma_atom)?;
    let mut events = Vec::new();
    let mut completed_sweeps = 0usize;

    for sweep in 0..options.max_migration_sweeps {
        completed_sweeps = sweep + 1;
        let mut accepted_this_sweep = 0usize;

        let owner_map = orbital_owners(pool.coefficients.ncols(), subspaces);
        for orbital in 0..pool.coefficients.ncols() {
            if pool.is_parent[orbital] {
                continue;
            }
            let Some(from) = owner_map[orbital] else {
                continue;
            };

            let mut best_move = None;
            for to in 0..subspaces.len() {
                if to == from || subspaces[to].orbitals.len() >= options.max_subspace_size {
                    continue;
                }
                let trial = trial_migration_energy_change(
                    pool,
                    subspaces,
                    &solved,
                    transition_charges,
                    gamma_atom,
                    orbital,
                    from,
                    to,
                )?;
                if trial.energy_change < -options.migration_threshold
                    && best_move.as_ref().map_or(true, |best: &TrialMove| {
                        trial.energy_change < best.energy_change
                    })
                {
                    best_move = Some(trial);
                }
            }

            let Some(best) = best_move else {
                continue;
            };

            let energy_before = total_correction(&solved);
            apply_migration(subspaces, orbital, from, best.to_geminal);
            solved[from] = best.solved_from;
            solved[best.to_geminal] = best.solved_to;
            let energy_after = total_correction(&solved);

            events.push(RassolovMigrationEvent {
                sweep,
                orbital_pool_index: orbital,
                orbital_label: pool.labels[orbital].clone(),
                from_geminal: from,
                to_geminal: best.to_geminal,
                energy_before,
                energy_after,
                energy_change: energy_after - energy_before,
            });
            accepted_this_sweep += 1;
        }

        if accepted_this_sweep == 0 {
            break;
        }
    }

    Ok((solved, events, completed_sweeps))
}

struct TrialMove {
    to_geminal: usize,
    energy_change: f64,
    solved_from: SolvedSubspace,
    solved_to: SolvedSubspace,
}

fn trial_migration_energy_change(
    pool: &OrbitalPool,
    subspaces: &[WorkingSubspace],
    solved: &[SolvedSubspace],
    transition_charges: &[Array2<f64>],
    gamma_atom: &Array2<f64>,
    orbital: usize,
    from: usize,
    to: usize,
) -> Result<TrialMove> {
    let mut trial_from = subspaces[from].clone();
    let mut trial_to = subspaces[to].clone();
    trial_from.orbitals.retain(|&idx| idx != orbital);
    trial_to.orbitals.push(orbital);
    trial_to.orbitals.sort_unstable();

    let solved_from = solve_subspace(pool, &trial_from, transition_charges, gamma_atom)?;
    let solved_to = solve_subspace(pool, &trial_to, transition_charges, gamma_atom)?;
    let old = solved[from].correction + solved[to].correction;
    let new = solved_from.correction + solved_to.correction;

    Ok(TrialMove {
        to_geminal: to,
        energy_change: new - old,
        solved_from,
        solved_to,
    })
}

fn apply_migration(subspaces: &mut [WorkingSubspace], orbital: usize, from: usize, to: usize) {
    subspaces[from].orbitals.retain(|&idx| idx != orbital);
    subspaces[to].orbitals.push(orbital);
    subspaces[to].orbitals.sort_unstable();
}

fn orbital_owners(n_orbitals: usize, subspaces: &[WorkingSubspace]) -> Vec<Option<usize>> {
    let mut owner = vec![None; n_orbitals];
    for (geminal, subspace) in subspaces.iter().enumerate() {
        for &orbital in &subspace.orbitals {
            if orbital < n_orbitals {
                owner[orbital] = Some(geminal);
            }
        }
    }
    owner
}

fn total_correction(solved: &[SolvedSubspace]) -> f64 {
    solved.iter().map(|subspace| subspace.correction).sum()
}
