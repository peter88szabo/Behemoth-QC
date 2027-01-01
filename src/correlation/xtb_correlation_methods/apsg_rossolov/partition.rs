use anyhow::{bail, Result};
use ndarray::Array2;

use super::types::{OrbitalPool, RassolovSsgInput, WorkingSubspace};

#[derive(Debug, Clone)]
pub(crate) struct VirtualAssignment {
    pub(crate) virtual_local_index: usize,
    pub(crate) score: f64,
}

pub(crate) fn paired_orbitals(occupations: &[f64], threshold: f64) -> Vec<usize> {
    let tol = threshold.max(1.0e-8);
    occupations
        .iter()
        .enumerate()
        .filter_map(|(i, &occ)| (occ >= 2.0 - tol).then_some(i))
        .collect()
}

pub(crate) fn singly_occupied_orbitals(occupations: &[f64], threshold: f64) -> Vec<usize> {
    let tol = threshold.max(1.0e-8);
    occupations
        .iter()
        .enumerate()
        .filter_map(|(i, &occ)| ((occ - 1.0).abs() <= tol).then_some(i))
        .collect()
}

pub(crate) fn virtual_orbitals(occupations: &[f64], threshold: f64) -> Vec<usize> {
    occupations
        .iter()
        .enumerate()
        .filter_map(|(i, &occ)| (occ <= threshold.max(1.0e-12)).then_some(i))
        .collect()
}

pub(crate) fn coefficient_block(coefficients: &Array2<f64>, columns: &[usize]) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((coefficients.nrows(), columns.len()));
    for (new_col, &old_col) in columns.iter().enumerate() {
        for mu in 0..coefficients.nrows() {
            out[(mu, new_col)] = coefficients[(mu, old_col)];
        }
    }
    out
}

pub(crate) fn mulliken_orbital_populations(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
) -> Result<Vec<Vec<f64>>> {
    let (nbf, norb) = coefficients.dim();
    if overlap.dim() != (nbf, nbf) {
        bail!("overlap dimension mismatch in orbital population analysis");
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short");
    }
    let sc = overlap.dot(coefficients);
    let mut populations = vec![vec![0.0; natoms]; norb];
    for mu in 0..nbf {
        let at = ao_to_atom[mu];
        if at >= natoms {
            bail!("ao_to_atom index exceeds atom count");
        }
        for i in 0..norb {
            populations[i][at] += coefficients[(mu, i)] * sc[(mu, i)];
        }
    }
    Ok(populations)
}

pub(crate) fn localized_occupied_energies(
    rotation: &Array2<f64>,
    canonical_energies: &[f64],
) -> Result<Vec<f64>> {
    let (n, m) = rotation.dim();
    if n != m || canonical_energies.len() != n {
        bail!("occupied localization rotation and energy dimensions are inconsistent");
    }
    let mut out = vec![0.0; n];
    for i in 0..n {
        for k in 0..n {
            out[i] += canonical_energies[k] * rotation[(k, i)] * rotation[(k, i)];
        }
    }
    Ok(out)
}

pub(crate) fn assign_virtuals_by_population_similarity(
    occ_pop: &[Vec<f64>],
    virt_pop: &[Vec<f64>],
) -> Result<Vec<VirtualAssignment>> {
    if virt_pop.len() < occ_pop.len() {
        bail!("not enough virtual orbitals for population-similarity assignment");
    }
    let mut used = vec![false; virt_pop.len()];
    let mut assignments = Vec::with_capacity(occ_pop.len());
    for pop_i in occ_pop {
        let mut best = None;
        for (a, pop_a) in virt_pop.iter().enumerate() {
            if used[a] {
                continue;
            }
            let score = population_similarity(pop_i, pop_a);
            if best.map_or(true, |(_, best_score)| score > best_score) {
                best = Some((a, score));
            }
        }
        let (a, score) = best.ok_or_else(|| anyhow::anyhow!("virtual assignment failed"))?;
        used[a] = true;
        assignments.push(VirtualAssignment {
            virtual_local_index: a,
            score,
        });
    }
    Ok(assignments)
}

pub(crate) fn orbital_label(
    prefix: &str,
    mo_index: usize,
    atom_labels: &[String],
    populations: &[f64],
) -> String {
    let mut sorted = populations
        .iter()
        .enumerate()
        .map(|(a, &q)| (a, q))
        .collect::<Vec<_>>();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let atoms = sorted
        .iter()
        .take(2)
        .filter_map(|&(a, q)| {
            if q > 0.15 {
                Some(format!(
                    "{}{}",
                    atom_labels
                        .get(a)
                        .cloned()
                        .unwrap_or_else(|| format!("A{}", a + 1)),
                    a + 1
                ))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    if atoms.is_empty() {
        format!("{prefix}{}", mo_index + 1)
    } else {
        format!("{prefix}{}:{}", mo_index + 1, atoms.join("-"))
    }
}

pub(crate) fn build_initial_subspaces(
    pool: &OrbitalPool,
    n_parents: usize,
    assignments: &[VirtualAssignment],
) -> Result<Vec<WorkingSubspace>> {
    if assignments.len() != n_parents {
        bail!("virtual assignment count does not match parent geminal count");
    }
    let mut subspaces = Vec::with_capacity(n_parents);
    for (i, assignment) in assignments.iter().enumerate() {
        let virtual_pool_index = n_parents + assignment.virtual_local_index;
        if virtual_pool_index >= pool.coefficients.ncols() {
            bail!("assigned virtual index outside orbital pool");
        }
        subspaces.push(WorkingSubspace {
            parent_pool_index: i,
            orbitals: vec![i, virtual_pool_index],
        });
    }
    Ok(subspaces)
}

pub(crate) fn validate_input(input: &RassolovSsgInput<'_>) -> Result<()> {
    let (nbf, nbf2) = input.overlap.dim();
    if nbf != nbf2 {
        bail!("overlap must be square");
    }
    if input.h0.dim() != (nbf, nbf) || input.fock.dim() != (nbf, nbf) {
        bail!("H0 and Fock matrices must match overlap dimensions");
    }
    if input.coefficients.nrows() != nbf {
        bail!("coefficient row count must match AO dimension");
    }
    let norb = input.coefficients.ncols();
    if input.occupations.len() != norb || input.mo_energies.len() != norb {
        bail!("occupation and MO energy counts must match coefficient columns");
    }
    if input.ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short");
    }
    if input.gamma_atom.dim() != (input.atom_labels.len(), input.atom_labels.len()) {
        bail!("atom gamma matrix must be natoms x natoms");
    }
    Ok(())
}

fn population_similarity(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
