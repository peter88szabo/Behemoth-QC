use anyhow::{bail, Result};
use ndarray::Array2;

use super::super::transition_charges::{mulliken_transition_charges, pair_transfer_integral};
use super::geminal_solver::{bilinear, coulomb_from_populations, solve_geminal_2x2};
use super::localization_backend::localize_occupied_block;
use super::orbital_partition::{
    assign_virtuals_by_population_similarity, coefficient_block, localized_occupied_energies,
    mulliken_orbital_populations, orbital_label, paired_orbitals, singly_occupied_orbitals,
    virtual_orbitals,
};
use super::types::{FrozenApsgGeminal, FrozenApsgInput, FrozenApsgOptions, FrozenApsgResult};

pub fn frozen_apsg_correction(
    input: FrozenApsgInput<'_>,
    options: FrozenApsgOptions,
) -> Result<FrozenApsgResult> {
    validate_input(&input)?;
    let natoms = input.atom_labels.len();
    let paired = paired_orbitals(input.occupations, options.occ_threshold);
    let singly_occupied = singly_occupied_orbitals(input.occupations, options.occ_threshold);
    let virtuals = virtual_orbitals(input.occupations, options.virtual_threshold);
    if paired.is_empty() {
        bail!("Frozen APSG requires at least one doubly occupied paired orbital");
    }
    if virtuals.len() < paired.len() {
        bail!(
            "not enough virtual orbitals for one-to-one frozen APSG assignment: {} virtuals for {} paired geminals ({} singly occupied orbitals excluded)",
            virtuals.len(),
            paired.len(),
            singly_occupied.len()
        );
    }

    let c_occ_can = coefficient_block(input.coefficients, &paired);
    let eps_occ_can = paired
        .iter()
        .map(|&i| input.mo_energies[i])
        .collect::<Vec<_>>();
    let c_virt = coefficient_block(input.coefficients, &virtuals);
    let eps_virt = virtuals
        .iter()
        .map(|&i| input.mo_energies[i])
        .collect::<Vec<_>>();

    let localization = localize_occupied_block(&input, &c_occ_can, natoms, options.localization)?;

    let c_occ_loc = &localization.coefficients;
    let occ_pop = mulliken_orbital_populations(input.overlap, c_occ_loc, input.ao_to_atom, natoms)?;
    let virt_pop = mulliken_orbital_populations(input.overlap, &c_virt, input.ao_to_atom, natoms)?;
    let assignments = assign_virtuals_by_population_similarity(&occ_pop, &virt_pop)?;

    let eps_occ_loc = localized_occupied_energies(&localization.rotation, &eps_occ_can)?;
    let interaction = input.fock - input.h0;
    let pool_coefficients = occupied_virtual_pool(c_occ_loc, &c_virt);
    let transition_charges =
        mulliken_transition_charges(input.overlap, &pool_coefficients, input.ao_to_atom, natoms)?;
    let mut geminals = Vec::with_capacity(paired.len());
    let mut correlation_energy = 0.0;

    for (i_loc, assignment) in assignments.iter().enumerate() {
        let a_local = assignment.virtual_local_index;
        let occ_vec = c_occ_loc.column(i_loc).to_owned();
        let virt_vec = c_virt.column(a_local).to_owned();
        let j_ii = coulomb_from_populations(&occ_pop[i_loc], &occ_pop[i_loc], input.gamma_atom);
        let j_aa =
            coulomb_from_populations(&virt_pop[a_local], &virt_pop[a_local], input.gamma_atom);
        let h11 = 2.0 * eps_occ_loc[i_loc] - j_ii;

        let mut exchange_to_other_occ = 0.0;
        for j_loc in 0..paired.len() {
            if j_loc == i_loc {
                continue;
            }
            let other_occ = c_occ_loc.column(j_loc).to_owned();
            exchange_to_other_occ += bilinear(&virt_vec, &interaction, &other_occ);
        }
        let h22 = 2.0 * eps_virt[a_local] + j_aa - exchange_to_other_occ;
        let virtual_pool_index = paired.len() + a_local;
        let h12 = pair_transfer_integral(
            &transition_charges,
            i_loc,
            virtual_pool_index,
            input.gamma_atom,
        );
        let solved = solve_geminal_2x2(h11, h22, h12, options.strong_angle_degrees);
        correlation_energy += solved.correlation_energy;

        geminals.push(FrozenApsgGeminal {
            index: i_loc,
            occupied_orbital: paired[i_loc],
            virtual_orbital: virtuals[a_local],
            occupied_label: orbital_label("occ", paired[i_loc], input.atom_labels, &occ_pop[i_loc]),
            virtual_label: orbital_label(
                "virt",
                virtuals[a_local],
                input.atom_labels,
                &virt_pop[a_local],
            ),
            assignment_score: assignment.score,
            h11,
            h22,
            h12,
            delta: solved.delta,
            coupling: solved.coupling,
            theta_radians: solved.theta_radians,
            theta_degrees: solved.theta_degrees,
            d1: solved.d1,
            d2: solved.d2,
            natural_occupation_occupied: solved.natural_occupation_occupied,
            natural_occupation_virtual: solved.natural_occupation_virtual,
            geminal_energy: solved.geminal_energy,
            reference_geminal_energy: solved.reference_geminal_energy,
            correlation_energy: solved.correlation_energy,
            strong_static_correlation: solved.strong_static_correlation,
        });
    }

    Ok(FrozenApsgResult {
        reference_energy: input.reference_energy,
        corrected_energy: input.reference_energy + correlation_energy,
        correlation_energy,
        localization,
        geminals,
        n_paired_orbitals: paired.len(),
        n_singly_occupied_orbitals: singly_occupied.len(),
        n_virtual_orbitals: virtuals.len(),
    })
}

fn occupied_virtual_pool(c_occ_loc: &Array2<f64>, c_virt: &Array2<f64>) -> Array2<f64> {
    let nbf = c_occ_loc.nrows();
    let nocc = c_occ_loc.ncols();
    let nvirt = c_virt.ncols();
    let mut pool = Array2::<f64>::zeros((nbf, nocc + nvirt));
    for i in 0..nocc {
        for mu in 0..nbf {
            pool[(mu, i)] = c_occ_loc[(mu, i)];
        }
    }
    for a in 0..nvirt {
        for mu in 0..nbf {
            pool[(mu, nocc + a)] = c_virt[(mu, a)];
        }
    }
    pool
}

fn validate_input(input: &FrozenApsgInput<'_>) -> Result<()> {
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
