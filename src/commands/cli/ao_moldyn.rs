//! Molecular dynamics for HF/MP2/RI-MP2/RKS/UKS and closed-shell TASI, reusing the same per-method
//! energy/gradient evaluators geometry optimization already uses.
//!
//! xTB's own molecular dynamics (`Molecule::run_moldyn`, gated on
//! `MethodModel::XtbGfn1`) stays untouched -- this is a second, independent
//! frontend for Gaussian methods (including gradient-capable RI-JK) and TASI.
use anyhow::Result;

use super::optimization::build_ao_evaluator;
use super::Cli;
use behemoth::moldyn::scf_guess::{Scheme, ScfGuessHistory};
use behemoth::moldyn::{run_nve, run_nvt, MdConfig, MdEnsemble, MdForceResult, MdResult};
use behemoth::molecule::Molecule;

/// Runs the requested ensemble for an AO method, returning its human-readable
/// method label alongside the MD result. Bails with the same "no analytic
/// nuclear gradient yet" message `--opt`/`--scan` use for lowspin-ROKS/
/// lowspin-ROHF, since none of them can supply the per-step gradient this
/// needs.
pub(crate) fn run_ao_moldyn(
    mol: &mut Molecule,
    cli: &Cli,
    config: MdConfig,
) -> Result<(String, MdResult)> {
    let (label, mut evaluator) = build_ao_evaluator(cli, "molecular dynamics")?;

    // Seed each step's SCF from the ones before it. The history rides on the
    // molecule rather than being held here because the evaluator captures its
    // options once and is then called with new geometries; the SCF is also
    // the only place that knows the new overlap, which the prediction needs.
    if cli.md_scf_guess != Scheme::None {
        let history = ScfGuessHistory::new(cli.md_scf_guess, cli.md_scf_guess_target)?;
        println!("  SCF guess         : {}", history.describe());
        mol.method.scf_guess_history = Some(history);
    }

    // Excited-state MD: the transition densities of the previous steps ride
    // on the molecule like the SCF history; the excited-state driver predicts
    // the start vectors from them and records each converged step.
    if cli.exact_response.enabled {
        use behemoth::hamiltonian::tddft::guess_extrapolation::TransitionGuessHistory;
        println!(
            "  TDDFT guess       : {}",
            if cli.md_tddft_guess {
                "transition densities extrapolated (QTR, q = 4, Coulomb-matrix descriptor; Nottoli et al. 2026)"
            } else {
                "gap unit vectors (tddft_guess = none); roots still tracked"
            }
        );
        mol.method.tddft_guess_history = Some(TransitionGuessHistory::new(4, 1.0e-4, cli.md_tddft_guess).shared());
    }

    let mut grad_fn = move |molecule: &mut Molecule| -> Result<MdForceResult> {
        let (energy, gradient) = evaluator(molecule)?;
        let flattened = gradient.into_iter().flatten().collect::<Vec<f64>>();
        Ok(MdForceResult::new(energy, flattened))
    };
    let result = match config.ensemble {
        MdEnsemble::Nve => run_nve(mol, &config, &mut grad_fn),
        MdEnsemble::Nvt => run_nvt(mol, &config, &mut grad_fn),
    };
    // A history left in place would make any later single point silently
    // start from the last trajectory step, which is not what the user asked
    // for -- and would be wrong outright at a different geometry.
    mol.method.scf_guess_history = None;
    mol.method.tddft_guess_history = None;
    Ok((label, result?))
}
