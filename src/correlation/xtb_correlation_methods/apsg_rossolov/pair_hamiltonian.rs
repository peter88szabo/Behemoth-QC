use anyhow::{bail, Result};
use ndarray::Array2;

use super::super::transition_charges::{
    density_density_integral, pair_transfer_integral, transition_charge_norm,
};
use crate::numeric::linalg::{Backend, LinAlg};

use super::types::{OrbitalPool, SolvedSubspace, WorkingSubspace};

/// Solve every local SSG geminal eigenproblem for the current subspace layout.
///
/// For fixed orbital shapes and fixed Arai subspaces, each geminal is an
/// independent small symmetric eigenproblem. This is the variational geminal
/// coefficient step of the Rassolov model.
pub(crate) fn solve_all_subspaces(
    pool: &OrbitalPool,
    subspaces: &[WorkingSubspace],
    transition_charges: &[Array2<f64>],
    gamma_atom: &Array2<f64>,
) -> Result<Vec<SolvedSubspace>> {
    subspaces
        .iter()
        .map(|subspace| solve_subspace(pool, subspace, transition_charges, gamma_atom))
        .collect()
}

/// Solve one local SSG pair Hamiltonian and return optimized geminal data.
///
/// Diagonal elements use density-density Coulomb terms. Off-diagonal elements
/// use transition-density pair-transfer terms. This is the key distinction from
/// a plain density-density approximation.
pub(crate) fn solve_subspace(
    pool: &OrbitalPool,
    subspace: &WorkingSubspace,
    transition_charges: &[Array2<f64>],
    gamma_atom: &Array2<f64>,
) -> Result<SolvedSubspace> {
    let hamiltonian = build_pair_hamiltonian(pool, subspace, transition_charges, gamma_atom)?;
    let parent_position = subspace
        .orbitals
        .iter()
        .position(|&idx| idx == subspace.parent_pool_index)
        .ok_or_else(|| anyhow::anyhow!("subspace does not contain its parent orbital"))?;

    let la = LinAlg::new(Backend::Auto)?;
    let (evals, evecs) = la.eigh(&hamiltonian)?;
    if evals.is_empty() {
        bail!("empty local geminal eigenproblem");
    }

    let mut coefficients = evecs.column(0).to_owned().to_vec();

    // The geminal phase is arbitrary. Make the parent coefficient positive so
    // printed diagnostics and migration comparisons are deterministic.
    if coefficients[parent_position] < 0.0 {
        for coeff in &mut coefficients {
            *coeff = -*coeff;
        }
    }

    let energy = evals[0];
    let reference_energy = hamiltonian[(parent_position, parent_position)];
    let correction = energy - reference_energy;
    let largest_transition_norm = largest_offdiagonal_transition_norm(subspace, transition_charges);

    Ok(SolvedSubspace {
        hamiltonian,
        coefficients,
        energy,
        reference_energy,
        correction,
        largest_transition_norm,
    })
}

/// Build the local pair Hamiltonian for one Arai subspace.
///
/// Parent orbitals are localized occupied pairs. Non-parent orbitals are
/// canonical virtual partners unless migration has moved them into a different
/// subspace. Parent orbitals are never migrated, so every subspace keeps a
/// clear one-determinant reference state for the reference subtraction.
fn build_pair_hamiltonian(
    pool: &OrbitalPool,
    subspace: &WorkingSubspace,
    transition_charges: &[Array2<f64>],
    gamma_atom: &Array2<f64>,
) -> Result<Array2<f64>> {
    if subspace.orbitals.is_empty() {
        bail!("SSG subspace cannot be empty");
    }
    if !subspace.orbitals.contains(&subspace.parent_pool_index) {
        bail!("SSG subspace must contain its parent orbital");
    }

    let n = subspace.orbitals.len();
    let mut h = Array2::<f64>::zeros((n, n));
    for p_pos in 0..n {
        let p = subspace.orbitals[p_pos];
        let j_pp = density_density_integral(&pool.populations[p], &pool.populations[p], gamma_atom);

        // This first implementation uses the converged xTB orbital energy as
        // the environment one-electron proxy. The explicit intra-pair Coulomb
        // contribution is then added or subtracted in the same spirit as the
        // frozen APSG implementation. The off-diagonal term below is the
        // corrected transition-charge pair-transfer term.
        h[(p_pos, p_pos)] = if pool.is_parent[p] {
            2.0 * pool.energies[p] - j_pp
        } else {
            2.0 * pool.energies[p] + j_pp
        };

        for q_pos in (p_pos + 1)..n {
            let q = subspace.orbitals[q_pos];
            let transfer = pair_transfer_integral(transition_charges, p, q, gamma_atom);
            h[(p_pos, q_pos)] = transfer;
            h[(q_pos, p_pos)] = transfer;
        }
    }
    Ok(h)
}

pub(crate) fn largest_secondary_weight(
    subspace: &WorkingSubspace,
    solved: &SolvedSubspace,
) -> Result<f64> {
    let parent_position = subspace
        .orbitals
        .iter()
        .position(|&idx| idx == subspace.parent_pool_index)
        .ok_or_else(|| anyhow::anyhow!("subspace does not contain its parent orbital"))?;
    let mut largest = 0.0;
    for (i, coeff) in solved.coefficients.iter().enumerate() {
        if i != parent_position {
            let weight = coeff * coeff;
            if weight > largest {
                largest = weight;
            }
        }
    }
    Ok(largest)
}

fn largest_offdiagonal_transition_norm(
    subspace: &WorkingSubspace,
    transition_charges: &[Array2<f64>],
) -> f64 {
    let mut largest = 0.0;
    for i in 0..subspace.orbitals.len() {
        for j in (i + 1)..subspace.orbitals.len() {
            let p = subspace.orbitals[i];
            let q = subspace.orbitals[j];
            let norm = transition_charge_norm(transition_charges, p, q);
            if norm > largest {
                largest = norm;
            }
        }
    }
    largest
}
