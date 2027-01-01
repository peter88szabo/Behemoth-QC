//! Running an unrestricted reference self-consistently in a continuum.
//!
//! The solvation loop itself is already general: [`ContinuumSolvation::solve`]
//! takes any closure that turns a molecule plus an optional point-charge
//! environment into an energy and a density. Unrestricted Kohn-Sham and
//! unrestricted Hartree-Fock both honour that environment in their SCF and in
//! their gradient, so nothing new is needed there either.
//!
//! What this file adds is the two things that are easy to get wrong when
//! wiring those pieces together by hand:
//!
//! 1. **The density handed back to the loop must be the spin *total*.** The
//!    surface charges are determined by the electrostatic potential of the
//!    whole electron density; feeding an alpha block would silently halve the
//!    reaction field.
//! 2. **The reaction field must be installed with its marker.** Charges alone
//!    are indistinguishable from a QM/MM environment, and a later response
//!    calculation would accept them and return a frozen-solvent answer. See
//!    [`super::reaction_field`].
//!
//! Both are handled here so that no caller has to remember them.

use anyhow::{Context, Result};

use super::conductor::Scaling;
use super::cpcm::{ContinuumResult, ContinuumSolvation};
use super::reaction_field::{install, PolarizableContinuum};
use crate::correlation::dft::UksResult;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

/// A converged unrestricted reference and the continuum it converged in.
pub struct SolvatedUnrestrictedResult {
    /// The reference, converged in the field of the final surface charges.
    pub reference: UksResult,
    /// The solvation terms, including the free energy in solution.
    pub continuum: ContinuumResult,
}

impl SolvatedUnrestrictedResult {
    /// `G = E_scf - 1/2 V.q`, the free energy in solution.
    ///
    /// Not the same as the reference's `total_energy`, which is the SCF energy
    /// *in the field* and still contains the whole `V.q`. Reporting that one
    /// as a solvation free energy double-counts the polarization work.
    pub fn free_energy(&self) -> f64 {
        self.continuum.free_energy
    }
}

/// The model name a marker should carry, from the scaling in use.
pub(crate) fn model_name(scaling: Scaling) -> &'static str {
    match scaling {
        Scaling::CPcm => "C-PCM",
        Scaling::Cosmo => "COSMO",
    }
}

/// Converges an unrestricted reference and a continuum against each other.
///
/// `run` is called once without an environment, to get the gas-phase starting
/// density, and then once per outer iteration with the current surface
/// charges installed. It must return the converged reference for the molecule
/// it was given.
///
/// On return the molecule still carries the final reaction field and its
/// marker, so a gradient can be taken straight away against the same
/// wavefunction the energy was reported for.
pub fn unrestricted_in_continuum<F>(
    molecule: &mut Molecule,
    solvation: &ContinuumSolvation,
    representation: RhfBasisRepresentation,
    epsilon: f64,
    scaling: Scaling,
    mut run: F,
) -> Result<SolvatedUnrestrictedResult>
where
    F: FnMut(&mut Molecule) -> Result<UksResult>,
{
    solvation.check_model(epsilon, scaling)?;
    let continuum_marker = PolarizableContinuum {
        model: model_name(scaling),
        epsilon,
    };
    let mut converged: Option<UksResult> = None;

    let continuum = solvation.solve(molecule, representation, |mol, environment| {
        install(mol, environment, continuum_marker.clone());
        // The next reference replaces this one. Release any retained
        // four-center integrals before constructing its successor.
        drop(converged.take());
        let reference = run(mol)?;
        anyhow::ensure!(
            reference.converged,
            "the unrestricted reference did not converge inside the continuum loop"
        );
        // The spin total, not a single block: the surface charges see the
        // whole electron density.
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
    Ok(SolvatedUnrestrictedResult {
        reference,
        continuum,
    })
}

/// A converged solvated unrestricted reference and its nuclear gradient.
pub struct SolvatedUnrestrictedGradient {
    /// The free energy in solution, `G = E_scf - 1/2 V.q`.
    pub free_energy: f64,
    /// `dG/dR`, in hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    /// The ordinary SCF gradient with the surface charges held fixed. Kept
    /// separately because the split is what makes the total checkable.
    pub reference_gradient: Vec<[f64; 3]>,
    /// The solvation-specific terms: the force on each tessera handed back to
    /// the atom carrying it, and the deformation of the conductor matrix.
    pub solvation_gradient: Vec<[f64; 3]>,
    pub continuum: ContinuumResult,
}

/// The nuclear gradient of an unrestricted reference in a continuum.
///
/// Two pieces, added:
///
/// 1. the ordinary SCF gradient evaluated with the converged surface charges
///    in place, which already carries the Pulay terms and the force the
///    charges exert on the nuclei; and
/// 2. the solvation-specific terms from [`ContinuumSolvation::gradient`].
///
/// Neither `drho/dR` nor `dq/dR` appears, because the ground-state free energy
/// is stationary in both. That is a property of the **ground state** and does
/// not carry over to an excitation energy, which is why an excited-state
/// solvation gradient is a separate and harder problem rather than a reuse of
/// this one.
///
/// `run_gradient` is called once, on the molecule with the converged field
/// already installed, and must return the reference gradient together with the
/// density it was evaluated at.
pub fn unrestricted_gradient_in_continuum<F, G>(
    molecule: &mut Molecule,
    solvation: &ContinuumSolvation,
    representation: RhfBasisRepresentation,
    epsilon: f64,
    scaling: Scaling,
    run: F,
    run_gradient: G,
) -> Result<SolvatedUnrestrictedGradient>
where
    F: FnMut(&mut Molecule) -> Result<UksResult>,
    G: FnOnce(&mut Molecule) -> Result<(Vec<[f64; 3]>, ndarray::Array2<f64>)>,
{
    let converged = unrestricted_in_continuum(
        molecule,
        solvation,
        representation,
        epsilon,
        scaling,
        run,
    )?;
    // The final field stays installed. A callback can solve the
    // electronic problem again, so check the density it actually used
    // against the same surface charges before returning any forces.
    let (reference_gradient, density) = run_gradient(molecule)
        .context("the unrestricted gradient failed inside the continuum")?;
    let solvation_gradient = solvation
        .gradient(
            molecule,
            representation,
            &density,
            &converged.continuum.charges,
        )
        .context("the solvation terms of the gradient failed")?;

    anyhow::ensure!(
        reference_gradient.len() == solvation_gradient.len(),
        "the reference and solvation gradients cover different atom counts"
    );
    let gradient: Vec<[f64; 3]> = reference_gradient
        .iter()
        .zip(&solvation_gradient)
        .map(|(reference, solvent)| {
            std::array::from_fn(|axis| reference[axis] + solvent[axis])
        })
        .collect();

    Ok(SolvatedUnrestrictedGradient {
        free_energy: converged.continuum.free_energy,
        gradient,
        reference_gradient,
        solvation_gradient,
        continuum: converged.continuum,
    })
}
