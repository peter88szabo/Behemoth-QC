//! `direct_scf = true` in `@scf` or `--direct-scf on` requests integral-direct Fock builds.
//! `direct_scf = true` with `ri_aux = false` omits the RI-JK iterations that otherwise replace most
//! of the direct builds; both converge to the same exact four-centre solution.
//! UHF and ROHF use RI-JK for the initial density only.
//!
//! For an exact HF or DFT calculation the normal path stores packed integrals. The direct
//! route recomputes the screened integrals in every iteration and needs only
//! matrix-sized memory. HF and DFT also choose it by themselves when the
//! integrals exceed `memory`; for DFT only if nothing after the SCF needs them.
use super::{Cli, MethodChoice, TwoElectronChoice};
use anyhow::{bail, Result};
use behemoth::correlation::dft::RksOptions;
use behemoth::correlation::double_hybrid::DoubleHybridMethod;
use behemoth::driver::CalculationTask;

/// Names the first part of the request a direct SCF cannot serve, or `None`.
/// Everything listed either transforms stored integrals after the SCF or runs
/// an SCF driver without a direct build.
fn conflict(cli: &Cli) -> Option<&'static str> {
    let supported_task = |task: &CalculationTask| {
        matches!(
            task,
            CalculationTask::Energy
                | CalculationTask::Gradient
                | CalculationTask::Hessian
                | CalculationTask::Frequencies
                | CalculationTask::MinimumOptimization
                | CalculationTask::PopulationAnalysis
                | CalculationTask::Localization
                | CalculationTask::WriteMolden
        )
    };
    [
        (
            !matches!(
                cli.method,
                MethodChoice::Hf
                    | MethodChoice::Uhf
                    | MethodChoice::Rohf
                    | MethodChoice::Rks
                    | MethodChoice::Uks
                    | MethodChoice::Roks
                    | MethodChoice::RiEomCcsd
            ),
            "a method other than HF, UHF, ROHF, RKS, UKS, ROKS or RI-EOM-CCSD",
        ),
        (cli.two_electron != TwoElectronChoice::Exact, "RI-JK"),
        (cli.dft_cholesky_threshold.is_some(), "Cholesky integrals"),
        (cli.eri_engine.is_some(), "eri_engine"),
        (cli.nao.species_dir.is_some(), "numerical atomic orbitals"),
        (cli.exact_response.enabled || cli.stda || cli.stddft, "excited states"),
        (cli.gw.any_requested(), "GW/BSE"),
        (cli.casci || cli.casscf.enabled || cli.apsg, "active-space methods"),
        (cli.rpa || cli.tda, "RPA/TDA"),
        (cli.negf.is_some(), "NEGF transport"),
        (
            cli.dft_hf_density || cli.dft_tuning.active() || cli.dft_temperature.is_some()
                || cli.cdft.is_some(),
            "HF-density, tuned, thermal or constrained DFT",
        ),
        (
            cli.functional.as_deref().and_then(DoubleHybridMethod::resolve).is_some(),
            "double hybrids",
        ),
        (cli.solvation.enabled || cli.qmmm.task.is_some(), "solvation or QM/MM"),
        (
            !cli.calculation_request().tasks.iter().all(supported_task),
            "this task (energies, gradients, optimizations and Hessians are supported)",
        ),
    ]
    .into_iter()
    .find_map(|(present, name)| present.then_some(name))
}

/// Rejects an explicit request that would otherwise be ignored or fail only
/// after the expensive SCF.
pub(super) fn validate(cli: &Cli) -> Result<()> {
    if let (true, Some(reason)) = (cli.direct_scf, conflict(cli)) {
        bail!("direct_scf stores no four-centre integrals and cannot be combined with {reason}");
    }
    Ok(())
}

/// Copies the request into DFT options, including the automatic choice.
pub(crate) fn apply(cli: &Cli, options: &mut RksOptions) {
    options.use_integral_direct_fock = cli.direct_scf;
    // A user opt-out applies even if the driver selects direct integrals
    // automatically because the stored conventional tensor would not fit.
    options.rijk_start_for_direct = !cli.direct_scf_plain
        && !(cli.explicit_two_electron && cli.two_electron == TwoElectronChoice::Exact);
    options.direct_fock_when_memory_is_short = conflict(cli).is_none();
}
