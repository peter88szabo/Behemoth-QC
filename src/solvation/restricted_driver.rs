//! Running a closed-shell reference self-consistently in a continuum.
//!
//! The restricted counterpart of [`super::unrestricted_driver`]. The solvation
//! loop in [`ContinuumSolvation::solve`] is already general -- it takes any
//! closure turning a molecule plus an optional point-charge environment into
//! an energy and a density -- so what this adds is the same two things that
//! are easy to get wrong when wiring the pieces by hand:
//!
//! 1. **The density handed back to the loop must be the electron total.** The
//!    surface charges are set by the electrostatic potential of the whole
//!    electron density. For a restricted reference `RksResult::density` is
//!    already that total, which is the one place the restricted path is
//!    simpler than the unrestricted one rather than merely smaller.
//! 2. **The reaction field must be installed with its marker.** Bare charges
//!    are indistinguishable from a QM/MM environment, and a later response
//!    calculation would accept them and quietly return a frozen-solvent
//!    answer. See [`super::reaction_field`].

use anyhow::{Context, Result};

use super::conductor::Scaling;
use super::cpcm::{ContinuumResult, ContinuumSolvation};
use super::reaction_field::{install, PolarizableContinuum};
use super::unrestricted_driver::model_name;
use crate::correlation::dft::RksResult;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

/// A converged closed-shell reference and the continuum it converged in.
pub struct SolvatedRestrictedResult {
    /// The reference, converged in the field of the final surface charges.
    pub reference: RksResult,
    /// The solvation terms, including the free energy in solution.
    pub continuum: ContinuumResult,
}

impl SolvatedRestrictedResult {
    /// `G = E_scf - 1/2 V.q`, the free energy in solution.
    ///
    /// Not the same as the reference's `total_energy`, which is the SCF energy
    /// *in the field* and still contains the whole `V.q`. Reporting that one
    /// as a solvation free energy double-counts the polarization work.
    pub fn free_energy(&self) -> f64 {
        self.continuum.free_energy
    }
}

/// Converges a closed-shell reference and a continuum against each other.
///
/// `run` is called once per outer iteration with the current surface charges
/// installed, and must return the converged reference for the molecule it was
/// given.
///
/// On return the molecule still carries the final reaction field and its
/// marker, so a gradient can be taken straight away against the same
/// wavefunction the energy was reported for.
pub fn restricted_in_continuum<F>(
    molecule: &mut Molecule,
    solvation: &ContinuumSolvation,
    representation: RhfBasisRepresentation,
    epsilon: f64,
    scaling: Scaling,
    mut run: F,
) -> Result<SolvatedRestrictedResult>
where
    F: FnMut(&mut Molecule) -> Result<RksResult>,
{
    solvation.check_model(epsilon, scaling)?;
    let continuum_marker = PolarizableContinuum {
        model: model_name(scaling),
        epsilon,
    };
    let mut converged: Option<RksResult> = None;

    let continuum = solvation.solve(molecule, representation, |mol, environment| {
        install(mol, environment, continuum_marker.clone());
        let reference = run(mol)?;
        anyhow::ensure!(
            reference.converged,
            "the restricted reference did not converge inside the continuum loop"
        );
        let density = reference.density.clone();
        let energy = reference.total_energy;
        converged = Some(reference);
        Ok((energy, density))
    })?;

    continuum.ensure_converged()?;
    // Leave the final field in place, installed with its marker, so a
    // gradient uses exactly the charges the energy was reported for.
    let environment = solvation
        .environment(&continuum.charges)
        .context("failed to rebuild the converged reaction field")?;
    install(molecule, Some(&environment), continuum_marker);

    let reference = converged.context("the continuum loop never ran the reference")?;
    Ok(SolvatedRestrictedResult {
        reference,
        continuum,
    })
}
