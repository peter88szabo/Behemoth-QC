use anyhow::Result;
use ndarray::Array2;

use crate::properties::boys_approx::boys_approx_localize;
use crate::properties::localization::pipek_mezey_localize;

use super::partition::{
    assign_virtuals_by_population_similarity, coefficient_block, localized_occupied_energies,
    mulliken_orbital_populations, orbital_label, VirtualAssignment,
};
use super::types::{LocalizationSummary, OrbitalPool, RassolovSsgInput, RassolovSsgLocalization};

/// Build the fixed orbital pool used by the first Rassolov SSG stage.
///
/// The pool contains localized paired occupied orbitals followed by canonical
/// virtual orbitals. Only the subspace ownership of pool entries changes during
/// migration. The AO shapes are kept fixed in this implementation stage.
pub(crate) fn build_localized_orbital_pool(
    input: &RassolovSsgInput<'_>,
    paired: &[usize],
    virtuals: &[usize],
    localization: RassolovSsgLocalization,
) -> Result<(OrbitalPool, LocalizationSummary, Vec<VirtualAssignment>)> {
    let natoms = input.atom_labels.len();
    let c_occ_can = coefficient_block(input.coefficients, paired);
    let eps_occ_can = paired
        .iter()
        .map(|&i| input.mo_energies[i])
        .collect::<Vec<_>>();
    let c_virt = coefficient_block(input.coefficients, virtuals);
    let eps_virt = virtuals
        .iter()
        .map(|&i| input.mo_energies[i])
        .collect::<Vec<_>>();

    let (method_name, c_occ_loc, rotation, objective_initial, objective_final, sweeps, converged) =
        match localization {
            RassolovSsgLocalization::PipekMezey(pm) => {
                let loc =
                    pipek_mezey_localize(input.overlap, &c_occ_can, input.ao_to_atom, natoms, pm)?;
                (
                    "Pipek-Mezey".to_string(),
                    loc.coefficients,
                    loc.rotation,
                    loc.objective_initial,
                    loc.objective_final,
                    loc.sweeps,
                    loc.converged,
                )
            }
            RassolovSsgLocalization::BoysApprox(boys) => {
                let coords = input.atom_coords_bohr.ok_or_else(|| {
                    anyhow::anyhow!("BoysApprox localization requires atom coordinates in bohr")
                })?;
                let loc = boys_approx_localize(
                    input.overlap,
                    &c_occ_can,
                    input.ao_to_atom,
                    coords,
                    boys,
                )?;
                (
                    "BoysApprox".to_string(),
                    loc.coefficients,
                    loc.rotation,
                    loc.objective_initial,
                    loc.objective_final,
                    loc.sweeps,
                    loc.converged,
                )
            }
        };

    let occ_pop =
        mulliken_orbital_populations(input.overlap, &c_occ_loc, input.ao_to_atom, natoms)?;
    let virt_pop = mulliken_orbital_populations(input.overlap, &c_virt, input.ao_to_atom, natoms)?;
    let assignments = assign_virtuals_by_population_similarity(&occ_pop, &virt_pop)?;
    let eps_occ_loc = localized_occupied_energies(&rotation, &eps_occ_can)?;

    let nbf = input.coefficients.nrows();
    let n_pool = paired.len() + virtuals.len();
    let mut coefficients = Array2::<f64>::zeros((nbf, n_pool));
    for j in 0..paired.len() {
        for mu in 0..nbf {
            coefficients[(mu, j)] = c_occ_loc[(mu, j)];
        }
    }
    for j in 0..virtuals.len() {
        for mu in 0..nbf {
            coefficients[(mu, paired.len() + j)] = c_virt[(mu, j)];
        }
    }

    let mut original_indices = Vec::with_capacity(n_pool);
    original_indices.extend_from_slice(paired);
    original_indices.extend_from_slice(virtuals);

    let mut populations = Vec::with_capacity(n_pool);
    populations.extend(occ_pop.iter().cloned());
    populations.extend(virt_pop.iter().cloned());

    let mut energies = Vec::with_capacity(n_pool);
    energies.extend(eps_occ_loc);
    energies.extend(eps_virt);

    let mut labels = Vec::with_capacity(n_pool);
    for (i, pop) in occ_pop.iter().enumerate() {
        labels.push(orbital_label("occ", paired[i], input.atom_labels, pop));
    }
    for (i, pop) in virt_pop.iter().enumerate() {
        labels.push(orbital_label("virt", virtuals[i], input.atom_labels, pop));
    }

    let mut is_parent = vec![false; n_pool];
    for parent in is_parent.iter_mut().take(paired.len()) {
        *parent = true;
    }

    Ok((
        OrbitalPool {
            coefficients,
            original_indices,
            labels,
            populations,
            energies,
            is_parent,
        },
        LocalizationSummary {
            method_name,
            objective_initial,
            objective_final,
            sweeps,
            converged,
        },
        assignments,
    ))
}
