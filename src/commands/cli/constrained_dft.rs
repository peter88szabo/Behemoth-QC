//! Structured @cdft fragment constraints and fixed-geometry dispatch.
use super::{Cli, MethodChoice, TwoElectronChoice};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use behemoth::correlation::dft::constrained::{
    ConstrainedOptions, ConstraintKind, FragmentConstraint,
};

/// A clear repeated-key family supports several independent constraints:
/// `charge_1_atoms = [1,2]`, `charge_1_target = 0.3`; likewise `spin_1_*`.
/// Indices in the input are one-based; targets are charge or N_alpha-N_beta.
pub(crate) fn parse(section: &behemoth::input_file::InputSection) -> Result<ConstrainedOptions> {
    let mut options = ConstrainedOptions::default();
    let mut groups: BTreeMap<(String, usize), (Option<Vec<usize>>, Option<f64>)> = BTreeMap::new();
    for (key, value) in &section.entries {
        match key.as_str() {
            "tolerance" => options.population_tolerance = value.parse()?,
            "max_iter" => options.max_iterations = value.parse()?,
            "response_step" => options.response_step = value.parse()?,
            "max_step" => options.maximum_multiplier_step = value.parse()?,
            _ => {
                let parts: Vec<_> = key.split('_').collect();
                ensure!(parts.len()==3 && matches!(parts[0],"charge"|"spin") && matches!(parts[2],"atoms"|"target"),
                    "unknown @cdft key `{key}`; use charge_1_atoms/charge_1_target or spin_1_atoms/spin_1_target");
                let index: usize = parts[1]
                    .parse()
                    .context("constraint number must be positive")?;
                ensure!(index > 0, "constraint numbers start at one");
                let pair = groups.entry((parts[0].to_string(), index)).or_default();
                if parts[2] == "atoms" {
                    let atoms = value
                        .trim()
                        .trim_matches(|c| c == '[' || c == ']')
                        .split(|c: char| c == ',' || c.is_whitespace())
                        .filter(|s| !s.is_empty())
                        .map(|s| {
                            s.parse::<usize>()?
                                .checked_sub(1)
                                .context("@cdft atom indices start at one")
                        })
                        .collect::<Result<Vec<_>>>()?;
                    pair.0 = Some(atoms);
                } else {
                    pair.1 = Some(value.parse()?);
                }
            }
        }
    }
    for ((kind, index), (atoms, target)) in groups {
        options.constraints.push(FragmentConstraint {
            atoms: atoms.with_context(|| format!("missing {kind}_{index}_atoms"))?,
            target: target.with_context(|| format!("missing {kind}_{index}_target"))?,
            kind: if kind == "charge" {
                ConstraintKind::Charge
            } else {
                ConstraintKind::Spin
            },
        });
    }
    ensure!(
        !options.constraints.is_empty(),
        "@cdft requires a charge or spin constraint"
    );
    Ok(options)
}

/// Reject workflows whose energy, forces or response would otherwise bypass
/// the constrained variational solution. Population values in this first
/// interface are always the explicitly defined Löwdin fragment observables.
pub(crate) fn validate(cli: &Cli) -> Result<()> {
    if cli.cdft.is_none() {
        return Ok(());
    }
    ensure!(
        matches!(cli.method, MethodChoice::Rks | MethodChoice::Uks),
        "@cdft requires RKS or UKS"
    );
    ensure!(
        cli.two_electron == TwoElectronChoice::Exact
            && cli.eri_engine.is_none()
            && cli.nao.species_dir.is_none(),
        "@cdft currently requires exact Gaussian integrals"
    );
    ensure!(
        !cli.dft_hf_density && !cli.dft_tuning.active() && cli.dft_temperature.is_none(),
        "@cdft cannot be combined with HF-density, tuning or thermal KS in this interface"
    );
    ensure!(!cli.gradient && !cli.hessian && !cli.freq && !cli.opt && !cli.scan && !cli.conformer_search
        && !cli.has_new_optimizer_task() && cli.moldyn.is_none(),"@cdft currently supports fixed-geometry energies; constrained gradients need weight derivatives");
    ensure!(
        !cli.exact_response.enabled
            && !cli.stda
            && !cli.stddft
            && !cli.gw.any_requested()

            && !cli.casci
            && !cli.casscf.enabled
            && !cli.rpa
            && !cli.tda
            && !cli.apsg
            && cli.negf.is_none()

            && cli.lattice.is_none()
            && cli.counterpoise.is_none(),
        "@cdft is not connected to response, correlation, transport or composite workflows"
    );
    ensure!(
        !cli.solvation.enabled
            && !cli.embedding_requested
            && cli.qmmm.task.is_none()
            && cli.point_charge_file.is_none(),
        "@cdft currently requires an isolated molecule"
    );
    ensure!(
        cli.dispersion.is_none()
            && cli.gcp.is_none()
            && !cli.d3_atm
            && cli.double_hybrid_frozen_core.is_none(),
        "@cdft molecular corrections and double hybrids are not connected"
    );
    ensure!(!cli.electric_properties && cli.localize.is_none() && !cli.population && !cli.natural_orbitals && !cli.wf2molden,
        "@cdft currently reports constrained energies/populations; other properties are not connected");
    #[cfg(feature = "libxc")]
    behemoth::correlation::dft::hf_density::validate_functional(
        super::dft_extensions::specification(
            cli.functional
                .as_deref()
                .context("constrained DFT requires a functional")?,
        ),
    )?;
    Ok(())
}

/// Store the physical constrained energy separately from multiplier terms;
/// the trace includes achieved populations, residuals and every accepted step.
#[cfg(feature = "libxc")]
pub(crate) fn run(
    m: &mut behemoth::molecule::Molecule,
    cli: &Cli,
    unrestricted: bool,
) -> Result<()> {
    validate(cli)?;
    let settings = cli.cdft.as_ref().expect("requested constrained DFT");
    let options = super::optimization::dft_options_for_cli(cli);
    let spec = super::dft_extensions::specification(
        cli.functional
            .as_deref()
            .context("constrained DFT requires a functional")?,
    );
    let r =
        behemoth::correlation::dft::constrained::run(m, &options, &spec, settings, !unrestricted)?;
    println!("Constrained DFT physical energy: {:.12} Hartree", r.energy);
    for (index, (c, actual)) in settings.constraints.iter().zip(&r.achieved).enumerate() {
        println!("  Constraint {} {:?}: target {:.8}, achieved {:.8}, electron-potential multiplier {:.8} Hartree",
            index+1,c.kind,c.target,actual,r.multipliers[index]);
    }
    let stem = cli
        .input_source
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("behemoth");
    let path = std::env::current_dir()?.join(format!("{stem}_constrained_dft.json"));
    let trace = serde_json::json!({"population_definition":"Lowdin","constraint_atom_indices":"zero_based",
        "constraints":settings.constraints,"energy":r.energy,"achieved":r.achieved,
        "multipliers":r.multipliers,"history":r.history});
    std::fs::write(&path, serde_json::to_string_pretty(&trace)?)?;
    crate::advanced::records::collect(|out| {
        out.insert("constrained_dft".into(), trace);
    });
    println!("Constraint trace: {}", path.display());
    super::energy_ledger::record("Constrained DFT physical energy", r.energy);
    Ok(())
}

#[cfg(not(feature = "libxc"))]
pub(crate) fn run(
    _m: &mut behemoth::molecule::Molecule,
    _cli: &Cli,
    _unrestricted: bool,
) -> Result<()> {
    anyhow::bail!("constrained DFT requires the libxc feature")
}
