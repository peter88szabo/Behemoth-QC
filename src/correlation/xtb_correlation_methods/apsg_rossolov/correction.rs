use anyhow::{bail, Result};

use super::super::transition_charges::mulliken_transition_charges;

use super::localization::build_localized_orbital_pool;
use super::migration::optimize_subspaces_by_migration;
use super::pair_hamiltonian::{largest_secondary_weight, solve_all_subspaces};
use super::partition::{
    build_initial_subspaces, paired_orbitals, singly_occupied_orbitals, validate_input,
    virtual_orbitals,
};
use super::types::{
    RassolovSsgGeminal, RassolovSsgInput, RassolovSsgOptions, RassolovSsgResult,
    RassolovSsgSubspace, SolvedSubspace, WorkingSubspace,
};

/// Compute a full APSG (Rassolov-type SSG) correction from a converged xTB reference.
///
/// This implementation is the fixed-orbital subspace-optimized stage. It starts
/// from localized occupied parent geminals, assigns one virtual partner to each
/// parent, solves local SSG eigenproblems, then allows non-parent orbital pairs
/// to migrate between Arai subspaces by direct energy testing.
pub fn rassolov_ssg_correction(
    input: RassolovSsgInput<'_>,
    options: RassolovSsgOptions,
) -> Result<RassolovSsgResult> {
    validate_input(&input)?;
    validate_options(&options)?;

    let paired = paired_orbitals(input.occupations, options.occ_threshold);
    let singly_occupied = singly_occupied_orbitals(input.occupations, options.occ_threshold);
    let virtuals = virtual_orbitals(input.occupations, options.virtual_threshold);
    if paired.is_empty() {
        bail!("Rassolov SSG requires at least one doubly occupied parent orbital");
    }
    if virtuals.len() < paired.len() {
        bail!(
            "not enough virtual orbitals for initial one-to-one SSG subspaces: {} virtuals for {} paired geminals",
            virtuals.len(),
            paired.len()
        );
    }

    let (pool, localization, assignments) =
        build_localized_orbital_pool(&input, &paired, &virtuals, options.localization)?;
    let transition_charges = mulliken_transition_charges(
        input.overlap,
        &pool.coefficients,
        input.ao_to_atom,
        input.atom_labels.len(),
    )?;
    let mut subspaces = build_initial_subspaces(&pool, paired.len(), &assignments)?;

    let (solved, migrations, migration_sweeps) = if options.max_migration_sweeps == 0 {
        (
            solve_all_subspaces(&pool, &subspaces, &transition_charges, input.gamma_atom)?,
            Vec::new(),
            0,
        )
    } else {
        optimize_subspaces_by_migration(
            &pool,
            &mut subspaces,
            &transition_charges,
            input.gamma_atom,
            &options,
        )?
    };

    let geminals = build_report_geminals(&pool, &subspaces, &solved, &options)?;
    let correlation_energy = solved.iter().map(|s| s.correction).sum::<f64>();

    Ok(RassolovSsgResult {
        reference_energy: input.reference_energy,
        corrected_energy: input.reference_energy + correlation_energy,
        correlation_energy,
        localization_method: localization.method_name,
        localization_objective_initial: localization.objective_initial,
        localization_objective_final: localization.objective_final,
        localization_sweeps: localization.sweeps,
        localization_converged: localization.converged,
        migration_sweeps,
        migrations,
        geminals,
        n_paired_orbitals: paired.len(),
        n_singly_occupied_orbitals: singly_occupied.len(),
        n_virtual_orbitals: virtuals.len(),
        self_consistent_density: false,
        orbital_optimized: false,
    })
}

fn validate_options(options: &RassolovSsgOptions) -> Result<()> {
    if options.enable_self_consistency {
        bail!(
            "self-consistent SSG density feedback is not implemented yet because xTB does not expose a general Fock rebuild from an arbitrary SSG density"
        );
    }
    if options.enable_orbital_optimization {
        bail!(
            "SSG orbital optimization is not implemented yet; this stage keeps localized orbital shapes fixed"
        );
    }
    if options.max_subspace_size < 2 {
        bail!("max_subspace_size must be at least 2 for migration-enabled SSG");
    }
    Ok(())
}

fn build_report_geminals(
    pool: &super::types::OrbitalPool,
    subspaces: &[WorkingSubspace],
    solved: &[SolvedSubspace],
    options: &RassolovSsgOptions,
) -> Result<Vec<RassolovSsgGeminal>> {
    let mut out = Vec::with_capacity(subspaces.len());
    for (index, (subspace, solution)) in subspaces.iter().zip(solved.iter()).enumerate() {
        let labels = subspace
            .orbitals
            .iter()
            .map(|&orb| pool.labels[orb].clone())
            .collect::<Vec<_>>();
        let largest_secondary = largest_secondary_weight(subspace, solution)?;
        out.push(RassolovSsgGeminal {
            index,
            parent_pool_index: subspace.parent_pool_index,
            parent_label: pool.labels[subspace.parent_pool_index].clone(),
            subspace: RassolovSsgSubspace {
                orbital_indices: subspace
                    .orbitals
                    .iter()
                    .map(|&pool_idx| pool.original_indices[pool_idx])
                    .collect(),
                orbital_labels: labels,
            },
            hamiltonian: solution.hamiltonian.clone(),
            coefficients: solution.coefficients.clone(),
            pair_energy: solution.energy,
            reference_pair_energy: solution.reference_energy,
            correction_energy: solution.correction,
            largest_secondary_weight: largest_secondary,
            largest_transition_charge_norm: solution.largest_transition_norm,
            strong_static_correlation: largest_secondary > options.strong_secondary_coefficient,
        });
    }
    Ok(out)
}
