//! What a geometry with ghost atoms (`Gh(O)`, `@O`) may be used for.
//!
//! A ghost is the basis of an element without its nucleus or electrons. The
//! SCF, MP2, coupled-cluster, and ACFD energies handle it through
//! `nproton = 0` and the element-keyed basis and grid. Everything below would
//! either fail obscurely or give a wrong number on a ghost (dispersion and gCP
//! have no ghost terms, a cavity would be built around it, geometry jobs would
//! move a centre without a nucleus), so it is refused up front.

use anyhow::{bail, Result};

use behemoth::utils::ghost_atoms::xyz_has_ghosts;

use super::Cli;
use behemoth::hamiltonian::hartree_fock::RhfInitialGuess;

/// Refuses the jobs and options ghost atoms do not support, when `xyz` has any.
pub(crate) fn refuse_unsupported(cli: &Cli, xyz: &str) -> Result<()> {
    if !xyz_has_ghosts(xyz) {
        return Ok(());
    }
    let jobs = super::counterpoise::non_single_point_jobs(cli);
    if !jobs.is_empty() {
        bail!("ghost atoms (`Gh(..)`) are supported in single-point energies only, not with `{}`", jobs.join(", "));
    }
    if !cli.method.requires_ao_basis() {
        bail!("ghost atoms need a method with an AO basis (HF, DFT, MP2, CC, ...), not {}", cli.method.name());
    }
    let composite = cli.hf3c || cli.functional.as_deref().is_some_and(|name| name.to_ascii_lowercase().ends_with("3c"));
    if cli.dispersion.is_some() || cli.gcp.is_some() || composite {
        bail!(
            "ghost atoms cannot be combined with D3/D4 dispersion, gCP or a -3c composite method: those corrections \
             have no ghost-atom terms"
        );
    }
    if cli.solvation.enabled {
        bail!("ghost atoms cannot be combined with implicit solvation: the cavity would be built around them");
    }
    let guess = cli.ab_initio_scf.initial_guess;
    if guess == Some(RhfInitialGuess::Gfn1Xtb) {
        bail!("the GFN1-xTB initial guess does not know ghost atoms; use the default SAD guess");
    }
    Ok(())
}
