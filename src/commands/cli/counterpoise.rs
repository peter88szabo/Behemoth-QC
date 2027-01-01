//! `todo = counterpoise`: the input side of the counterpoise workflow
//! (`behemoth::workflows::counterpoise`, which plans the calculations and
//! combines the energies).
//!
//! ```text
//! todo = counterpoise
//! @counterpoise
//!   fragments = [1-3] [4-6]      # 1-based atom indices, every atom in exactly one fragment
//!   charges = 0 0                # optional; required when the complex is charged
//!   multiplicities = 1 1         # optional; required when the complex is open-shell
//! end
//! ```
//!
//! CLI: `--counterpoise "[1-3] [4-6]"`, `--counterpoise-charges "0 0"`,
//! `--counterpoise-multiplicities "1 1"`.
//!
//! Each calculation of the plan runs through the ordinary single-point path
//! with its own geometry, charge and multiplicity; the runners' total energies
//! reach the workflow through `super::energy_ledger`.
//!
//! `todo = scan, counterpoise` with `@scan mode = rigid` runs this whole job
//! at every scan point (`super::scan_driver::run_single_point_scan`). Each job
//! records, per method label, the complex energy (`label`), the uncorrected
//! interaction energy (`label dE`) and the counterpoise-corrected one
//! (`label dE(CP)`) for the scan to collect.

use anyhow::{bail, Context, Result};

use behemoth::workflows::counterpoise::{self, CounterpoiseCalculation};

use super::{energy_ledger, Cli};

/// The jobs that are not single-point energies, by name.
pub(crate) fn non_single_point_jobs(cli: &Cli) -> Vec<&'static str> {
    [
        (cli.gradient, "gradient"),
        (cli.engrad, "engrad"),
        (cli.opt, "opt"),
        (cli.opt_ts, "TS-opt"),
        (cli.opt_ts_with_rda, "TS-opt-with-RDA"),
        (cli.opt_irc, "IRC"),
        (cli.opt_spincrossing, "spin crossing"),
        (cli.opt_meci, "MECI"),
        (cli.opt_poormans_neb, "NEB"),
        (cli.rda, "RDA"),
        (cli.scan, "scan"),
        (cli.hessian, "hessian"),
        (cli.freq, "freq"),
        (cli.moldyn.is_some(), "md"),
        (cli.conformer_search, "conformer search"),
        (cli.emission, "emission"),
        (cli.qmmm.task.is_some(), "QM/MM"),
    ]
    .into_iter()
    .filter_map(|(requested, name)| requested.then_some(name))
    .collect()
}

/// Runs the counterpoise job: `calculate` is the ordinary single-point path,
/// called once per calculation with that calculation's geometry, charge and
/// multiplicity.
pub(crate) fn run(cli: &Cli, xyz: &str, calculate: impl Fn(Cli) -> Result<()>) -> Result<()> {
    let request = cli.counterpoise.as_ref().context("no counterpoise fragments")?;
    if cli.scan {
        // A rigid scan whose every point is this counterpoise job.
        return super::scan_driver::run_single_point_scan(cli, xyz, &calculate);
    }
    let jobs = non_single_point_jobs(cli);
    if !jobs.is_empty() {
        bail!(
            "the counterpoise correction is a single-point job; it cannot be combined with `{}`",
            jobs.join(", ")
        );
    }
    let plan = counterpoise::plan(request, xyz, cli.charge, cli.multiplicity)?;
    let result = counterpoise::run(&plan, |calculation| {
        let sub = sub_calculation(cli, calculation)?;
        energy_ledger::take();
        calculate(sub)?;
        let recorded = energy_ledger::take();
        if recorded.is_empty() {
            bail!(
                "the method reported no total energy the counterpoise job can use; it supports SCF, MP2, RI-MP2, \
                 UMP2, CCSD(T) and its variants, pCCD, and dRPA"
            );
        }
        Ok(recorded)
    })?;
    // The ledger is empty here (each calculation took its own energies).
    let interactions = result.interaction_energies();
    crate::advanced::records::workflow("counterpoise", || {
        let mut totals = serde_json::Map::new();
        for row in &interactions {
            totals.insert(row.label.clone(), serde_json::json!({
                "complex_hartree": row.complex,
                "uncorrected_hartree": row.uncorrected,
                "corrected_hartree": row.corrected,
                "bsse_hartree": row.bsse(),
            }));
        }
        serde_json::Value::Object(totals)
    });
    for interaction in interactions {
        energy_ledger::record(interaction.label.clone(), interaction.complex);
        energy_ledger::record(format!("{} dE", interaction.label), interaction.uncorrected);
        energy_ledger::record(format!("{} dE(CP)", interaction.label), interaction.corrected);
    }
    Ok(())
}

/// The CLI of one calculation: its geometry (ghosts included), charge and
/// multiplicity, and the per-atom basis lists cut to its atoms.
fn sub_calculation(cli: &Cli, calculation: &CounterpoiseCalculation) -> Result<Cli> {
    let mut sub = cli.clone();
    sub.counterpoise = None;
    sub.charge = calculation.charge;
    sub.multiplicity = calculation.multiplicity;
    sub.xyz_inline = Some(calculation.xyz.clone());
    if calculation.own_basis {
        if let Some(basis) = &cli.basis_by_atom {
            sub.basis_by_atom = Some(calculation.atoms.iter().map(|&index| basis[index].clone()).collect());
        }
        sub.ri_mp2_auxiliary_basis = cli.ri_mp2_auxiliary_basis.as_deref().map(|names| cut_atomwise(names, &calculation.atoms)).transpose()?;
        sub.ccsd.auxiliary_basis = cli.ccsd.auxiliary_basis.as_deref().map(|names| cut_atomwise(names, &calculation.atoms)).transpose()?;
    }
    Ok(sub)
}

/// An `atomwise:a|b|c` basis list cut to `atoms`; a uniform name stays.
fn cut_atomwise(names: &str, atoms: &[usize]) -> Result<String> {
    let Some(list) = names.strip_prefix("atomwise:") else {
        return Ok(names.to_string());
    };
    let names: Vec<&str> = list.split('|').collect();
    let cut = atoms
        .iter()
        .map(|&index| names.get(index).copied().context("per-atom basis list shorter than the geometry"))
        .collect::<Result<Vec<_>>>()?;
    Ok(format!("atomwise:{}", cut.join("|")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomwise_lists_are_cut_to_the_fragment() {
        assert_eq!(cut_atomwise("atomwise:a|b|c|d", &[1, 3]).unwrap(), "atomwise:b|d");
        assert_eq!(cut_atomwise("cc-pvdz-rifit", &[1, 3]).unwrap(), "cc-pvdz-rifit");
    }
}
