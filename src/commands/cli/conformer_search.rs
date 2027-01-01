use anyhow::{bail, ensure, Result};

use behemoth::input_file::BehemothInput;
use behemoth::optimizer::SelectionMode;

use super::Cli;

const EV_TO_HARTREE: f64 = 1.0 / 27.211_386_245_988;
const KCAL_MOL_TO_HARTREE: f64 = 1.0 / 627.509_474_063_1;

fn parse_bool(value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        _ => bail!("expected true/false for conformer-search setting, got `{value}`"),
    }
}

fn parse_probability(value: &str, name: &str) -> Result<f64> {
    let probability = value.parse::<f64>()?;
    ensure!(
        (0.0..=1.0).contains(&probability),
        "`@conformer_search {name}` must be between 0 and 1"
    );
    Ok(probability)
}

fn parse_one_based_dihedrals(value: &str, natoms: usize, name: &str) -> Result<Vec<[usize; 4]>> {
    let body = value
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    ensure!(
        !body.is_empty(),
        "`@conformer_search {name}` cannot be empty"
    );
    body.split(';')
        .map(|entry| {
            let entry = entry.trim().trim_start_matches('[').trim_end_matches(']');
            let atoms = entry
                .split(|character: char| character == ',' || character.is_whitespace())
                .filter(|field| !field.is_empty())
                .map(str::parse::<usize>)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            ensure!(
                atoms.len() == 4,
                "each `@conformer_search {name}` entry requires four atom numbers; got `{entry}`"
            );
            ensure!(
                atoms.iter().all(|&atom| atom > 0),
                "`@conformer_search {name}` uses 1-based atom numbering; atom 0 is invalid"
            );
            ensure!(
                atoms.iter().all(|&atom| atom <= natoms),
                "`@conformer_search {name}` contains an atom number larger than the {natoms}-atom geometry"
            );
            Ok([atoms[0] - 1, atoms[1] - 1, atoms[2] - 1, atoms[3] - 1])
        })
        .collect()
}

pub(super) fn apply_conformer_search_section(input: &BehemothInput, cli: &mut Cli) -> Result<()> {
    let Some(section) = input.section("conformer_search") else {
        return Ok(());
    };
    cli.conformer_search = true;
    const KNOWN: &[&str] = &[
        "population_size",
        "popsize",
        "parallel_workers",
        "workers",
        "max_generations",
        "max_iter",
        "stagnation_generations",
        "iter_limit_conv",
        "energy_convergence_ev",
        "energy_diff_conv_ev",
        "target_energy_hartree",
        "energy_variance_ev",
        "selection",
        "fitness_sum_limit",
        "crossover_probability",
        "prob_for_crossing",
        "crossover_attempts",
        "cross_trial",
        "torsion_mutation_probability",
        "prob_for_mut_rot",
        "cis_trans_mutation_probability",
        "prob_for_mut_cistrans",
        "max_torsion_mutations",
        "max_mutations_torsions",
        "max_cis_trans_mutations",
        "max_mutations_cistrans",
        "mutation_attempts",
        "mut_trial",
        "max_initial_attempts",
        "minimum_nonbonded_distance",
        "distance_cutoff_1",
        "maximum_bonded_distance",
        "distance_cutoff_2",
        "rmsd_cutoff",
        "rmsd_cutoff_uniq",
        "chiral",
        "unique_initial_population",
        "exclude_methyl_rotors",
        "torsions",
        "rotatable_dihedrals",
        "cis_trans",
        "cis_trans_dihedrals",
        "random_seed",
        "seed",
        "output_energy_window_kcal_mol",
        "local_max_cycles",
        "local_energy_tolerance",
        "local_max_gradient",
        "local_rms_gradient",
        "local_max_step",
        "local_rms_step",
        "local_verbosity",
        "verbosity",
    ];
    for key in section.entries.keys() {
        ensure!(
            KNOWN.contains(&key.as_str()),
            "unknown `@conformer_search` keyword `{key}`"
        );
    }
    let options = &mut cli.conformer_search_options;
    let value = |names: &[&str]| {
        names
            .iter()
            .find_map(|name| section.entries.get(*name))
            .map(String::as_str)
    };
    if let Some(text) = value(&["population_size", "popsize"]) {
        options.population_size = text.parse()?;
    }
    if let Some(text) = value(&["parallel_workers", "workers"]) {
        let workers = text.parse()?;
        ensure!(
            workers > 0,
            "`@conformer_search parallel_workers` must be at least 1"
        );
        options.parallel_workers = Some(workers);
    }
    if let Some(text) = value(&["max_generations", "max_iter"]) {
        options.max_generations = text.parse()?;
    }
    if let Some(text) = value(&["stagnation_generations", "iter_limit_conv"]) {
        options.stagnation_generations = text.parse()?;
    }
    if let Some(text) = value(&["energy_convergence_ev", "energy_diff_conv_ev"]) {
        options.energy_convergence_hartree = text.parse::<f64>()? * EV_TO_HARTREE;
    }
    if let Some(text) = value(&["target_energy_hartree"]) {
        options.target_energy_hartree = Some(text.parse()?);
    }
    if let Some(text) = value(&["energy_variance_ev"]) {
        options.energy_variance_hartree = text.parse::<f64>()? * EV_TO_HARTREE;
    }
    if let Some(text) = value(&["selection"]) {
        options.selection = match text.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
            "roulette" | "roulettewheel" => SelectionMode::Roulette,
            "reverseroulette" | "reverseroulettewheel" => SelectionMode::ReverseRoulette,
            "random" => SelectionMode::Random,
            _ => {
                bail!("`@conformer_search selection` must be roulette, reverse_roulette, or random")
            }
        };
    }
    if let Some(text) = value(&["fitness_sum_limit"]) {
        options.fitness_sum_limit = text.parse()?;
    }
    if let Some(text) = value(&["crossover_probability", "prob_for_crossing"]) {
        options.crossover_probability = parse_probability(text, "crossover_probability")?;
    }
    if let Some(text) = value(&["crossover_attempts", "cross_trial"]) {
        options.crossover_attempts = text.parse()?;
    }
    if let Some(text) = value(&["torsion_mutation_probability", "prob_for_mut_rot"]) {
        options.torsion_mutation_probability =
            parse_probability(text, "torsion_mutation_probability")?;
    }
    if let Some(text) = value(&["cis_trans_mutation_probability", "prob_for_mut_cistrans"]) {
        options.cis_trans_mutation_probability =
            parse_probability(text, "cis_trans_mutation_probability")?;
    }
    if let Some(text) = value(&["max_torsion_mutations", "max_mutations_torsions"]) {
        options.max_torsion_mutations = text.parse()?;
    }
    if let Some(text) = value(&["max_cis_trans_mutations", "max_mutations_cistrans"]) {
        options.max_cis_trans_mutations = text.parse()?;
    }
    if let Some(text) = value(&["mutation_attempts", "mut_trial"]) {
        options.mutation_attempts = text.parse()?;
    }
    if let Some(text) = value(&["max_initial_attempts"]) {
        options.max_initial_attempts = text.parse()?;
    }
    if let Some(text) = value(&["minimum_nonbonded_distance", "distance_cutoff_1"]) {
        options.minimum_nonbonded_distance_angstrom = text.parse()?;
    }
    if let Some(text) = value(&["maximum_bonded_distance", "distance_cutoff_2"]) {
        options.maximum_bonded_distance_angstrom = text.parse()?;
    }
    if let Some(text) = value(&["rmsd_cutoff", "rmsd_cutoff_uniq"]) {
        options.rmsd_cutoff_angstrom = text.parse()?;
    }
    if let Some(text) = value(&["chiral"]) {
        options.chiral = parse_bool(text)?;
    }
    if let Some(text) = value(&["unique_initial_population"]) {
        options.unique_initial_population = parse_bool(text)?;
    }
    if let Some(text) = value(&["exclude_methyl_rotors"]) {
        options.exclude_methyl_rotors = parse_bool(text)?;
    }
    if let Some(text) = value(&["torsions", "rotatable_dihedrals"]) {
        options.rotatable_dihedrals =
            parse_one_based_dihedrals(text, input.geometry.elements.len(), "torsions")?;
    }
    if let Some(text) = value(&["cis_trans", "cis_trans_dihedrals"]) {
        options.cis_trans_dihedrals =
            parse_one_based_dihedrals(text, input.geometry.elements.len(), "cis_trans")?;
    }
    if let Some(text) = value(&["random_seed", "seed"]) {
        options.random_seed = Some(text.parse()?);
    }
    if let Some(text) = value(&["output_energy_window_kcal_mol"]) {
        options.output_energy_window_hartree = text.parse::<f64>()? * KCAL_MOL_TO_HARTREE;
    }
    if let Some(text) = value(&["local_max_cycles"]) {
        options.local_optimization.max_cycles = text.parse()?;
    }
    if let Some(text) = value(&["local_energy_tolerance"]) {
        options.local_optimization.energy_tol = text.parse()?;
    }
    if let Some(text) = value(&["local_max_gradient"]) {
        options.local_optimization.max_gradient = text.parse()?;
    }
    if let Some(text) = value(&["local_rms_gradient"]) {
        options.local_optimization.g_rms_tol = text.parse()?;
    }
    if let Some(text) = value(&["local_max_step"]) {
        options.local_optimization.max_step = text.parse()?;
    }
    if let Some(text) = value(&["local_rms_step"]) {
        options.local_optimization.rms_step = text.parse()?;
    }
    if let Some(text) = value(&["local_verbosity"]) {
        options.local_optimization.verbosity = text.parse()?;
    }
    if let Some(text) = value(&["verbosity"]) {
        options.verbosity = text.parse()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_torsions_are_strictly_one_based() {
        assert_eq!(
            parse_one_based_dihedrals("[1,2,3,4; 2,3,4,5]", 5, "torsions").unwrap(),
            vec![[0, 1, 2, 3], [1, 2, 3, 4]]
        );
        assert!(parse_one_based_dihedrals("[0,1,2,3]", 4, "torsions").is_err());
    }
}
