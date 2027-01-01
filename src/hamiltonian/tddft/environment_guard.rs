//! What a response calculation can and cannot inherit from its environment.
//!
//! Every exact-response path prepares integrals, so this is checked there, in
//! one place, rather than at each of the seven entry points.
//!
//! # The distinction
//!
//! | environment | moves when the solute is excited? | response term needed |
//! |---|---|---|
//! | static point charges (QM/MM, embedded spectra) | no | none -- the ordinary kernel is correct |
//! | polarizable continuum (C-PCM, COSMO) | **yes** | the induced-charge response, which does not exist yet |
//!
//! A static field polarizes the ground-state orbitals and then stays put, so a
//! response calculation built on those orbitals is right. A continuum is
//! polarized by the *transition* density as well, and the induced charges act
//! back on it. Leaving that term out does not fail: it returns a frozen-solvent
//! answer, with solvent-relaxed orbitals and a vacuum kernel, which is
//! plausible and wrong.
//!
//! It is worth being blunt about why this guard exists rather than a `TODO`.
//! Of the four codes surveyed before it was written, two ship exactly this
//! silent failure -- FHI-aims runs `solvent mpe` with `neutral_excitation
//! tddft` and never checks, and Psi4's `gradient("td-b3lyp")` returns the
//! ground-state gradient. A third, PySCF, applies water's optical dielectric
//! to every solvent. The refusal is cheap; the silent wrong answer is not.

use anyhow::{bail, Result};

use crate::molecule::Molecule;

/// Refuses a response calculation whose environment would need a term that is
/// not implemented.
pub(crate) fn ensure_response_supports_environment(
    molecule: &Molecule,
    solvent_response: Option<crate::solvation::SolventResponse>,
) -> Result<()> {
    if solvent_response.is_some() {
        // The caller has asked for a solvent response and undertakes to attach
        // it. Nothing here can verify that, which is why the production driver
        // sets the option and the action in one place.
        return Ok(());
    }
    if let Some(continuum) = &molecule.method.polarizable_continuum {
        bail!(
            "this molecule carries a {} reaction field (eps = {:.4}), and a response \
             calculation in a polarizable continuum needs a solvent term in the response \
             kernel that Behemoth does not have yet. Running anyway would give \
             solvent-relaxed orbitals with a vacuum kernel -- a frozen-solvent answer that \
             looks plausible and is wrong. Use a gas-phase reference, or static point \
             charges, which need no such term. To run in the continuum, set \
             `ExactResponseOptions::solvent_response`.",
            continuum.model, continuum.epsilon
        );
    }
    Ok(())
}
