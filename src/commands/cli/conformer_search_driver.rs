use anyhow::Result;

use behemoth::hamiltonian::xtb_hamiltonian::SpinPol;
use behemoth::molecule::Molecule;
use behemoth::optimizer::{
    genetic_conformer_search_parallel, print_conformer_search_result, write_conformer_search_files,
    Objective, TasiEhtObjective, XtbGfn1Objective,
};

use super::{build_ao_optimizer_objective, Cli, MethodChoice};

fn run_with_factory<O, F>(
    method_label: &str,
    coordinates: Vec<f64>,
    elements: Vec<String>,
    connectivity: behemoth::optimizer::internal_coords::ConnectivityModel,
    objective_factory: F,
    cli: &Cli,
) -> Result<()>
where
    O: Objective + Send,
    F: Fn() -> Result<O> + Sync,
{
    println!("{method_label} first-principles conformer search");
    let workers = cli.conformer_search_options.effective_parallel_workers();
    if let Some(total_memory) = cli.max_memory_mb {
        println!(
            "Conformer-search memory: {total_memory} MB total, {} MB per concurrent job",
            (total_memory / workers).max(1)
        );
    }
    let result = genetic_conformer_search_parallel(
        coordinates,
        &elements,
        connectivity,
        objective_factory,
        cli.conformer_search_options.clone(),
    )?;
    print_conformer_search_result(&result);
    let written = write_conformer_search_files(
        &result,
        &elements,
        "conformer_search_ensemble.xyz",
        "lowest_conformer.xyz",
        "conformer_search_energies.csv",
    )?;
    println!("Low-energy ensemble:    conformer_search_ensemble.xyz ({written} conformers)");
    println!("Lowest conformer:       lowest_conformer.xyz");
    println!("Complete energy table:  conformer_search_energies.csv");
    Ok(())
}

pub(crate) fn run_conformer_search_cli(molecule: &Molecule, cli: &Cli) -> Result<()> {
    match cli.method {
        MethodChoice::Xtb => {
            let params = crate::advanced::load_xtb_params(cli)?;
            let objective_factory = || {
                let mut objective = match cli.spin {
                    SpinPol::Uhf => XtbGfn1Objective::new_uhf(molecule.clone(), params.clone()),
                    SpinPol::TotalChargeUhf => {
                        XtbGfn1Objective::new_total_charge_uhf(molecule.clone(), params.clone())
                    }
                    SpinPol::Rhf | SpinPol::Rohf => {
                        XtbGfn1Objective::new(molecule.clone(), params.clone())
                    }
                };
                crate::advanced::apply_scf_cli_options_to_objective(&mut objective, cli);
                Ok(objective)
            };
            let objective = objective_factory()?;
            run_with_factory(
                "GFN1-xTB",
                objective.x0(),
                objective.element_labels(),
                objective.connectivity_model()?,
                objective_factory,
                cli,
            )
        }
        MethodChoice::Tasi => {
            let params = crate::advanced::load_tasi_params(cli)?;
            let objective_factory =
                || TasiEhtObjective::new(molecule.clone().basis("sto-3g"), params.clone());
            let objective = objective_factory()?;
            run_with_factory(
                "TASI SEOEM",
                objective.x0(),
                objective.element_labels(),
                objective.connectivity_model()?,
                objective_factory,
                cli,
            )
        }
        _ => {
            crate::advanced::print_two_electron_model(cli);
            let workers = cli.conformer_search_options.effective_parallel_workers();
            let mut worker_cli = cli.clone();
            if let Some(total_memory) = cli.max_memory_mb {
                worker_cli.max_memory_mb = Some((total_memory / workers).max(1));
            }
            let objective_factory = || {
                build_ao_optimizer_objective(molecule.clone(), &worker_cli)
                    .map(|(_label, objective)| objective)
            };
            let (label, objective) = build_ao_optimizer_objective(molecule.clone(), &worker_cli)?;
            run_with_factory(
                &label,
                objective.x0(),
                objective.element_labels(),
                objective.connectivity_model(),
                objective_factory,
                cli,
            )
        }
    }
}
