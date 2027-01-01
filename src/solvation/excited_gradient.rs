//! The solvation terms of an excited-state nuclear gradient.
//!
//! # Why this is not the ground-state gradient with a different density
//!
//! [`ContinuumSolvation::gradient`] is cheap because the ground-state free
//! energy is stationary with respect to both the density and the surface
//! charges, so `drho/dR` and `dq/dR` drop out. An excitation energy is not
//! stationary in that sense, and the shortcut does not transfer. What replaces
//! it is the same structure Furche's equations use for every other term: an
//! explicit geometric derivative contracted with the relaxed difference
//! density, plus one contracted twice with the transition density.
//!
//! # The two terms
//!
//! Write `D` for the ground-state density and `q_D` for its converged charges,
//! `P` for the relaxed difference density and `n` for the symmetrised
//! transition density, both spin-summed. For any density `X`, `q_X` denotes
//! `-f S^-1 v[X]`, the charges that density would induce.
//!
//! ```text
//! A = d/dxi ( v[P] . q_D )            the analogue of V_xc^(xi) P
//! B = d/dxi ( 1/2  v[n] . q_n )       the analogue of f_xc^(xi) (X+Y)(X+Y)
//! ```
//!
//! # Differentiating a bilinear form
//!
//! Both are `v[X] . q_Y` with `q_Y = -f S^-1 v[Y]`, so
//!
//! ```text
//! d/dxi ( v[X] . q_Y ) = (dv[X]/dxi) . q_Y + (dv[Y]/dxi) . q_X
//!                      + (1/f) q_X^T (dS/dxi) q_Y
//! ```
//!
//! Each `dv/dxi` has two halves -- the AO centres move and the tesserae move --
//! which are exactly the `qm_gradient` and `point_charge_gradient` of a
//! prepared embedding. The last term is the conductor matrix deforming, which
//! is [`super::gradient::conductor_matrix_gradient_bilinear`]; note it
//! differentiates `(1/2f) a^T S b`, so it enters here at twice its value.
//!
//! # Which potentials carry nuclei
//!
//! `v[D]` does: the ground-state potential is the whole solute's, nuclei
//! included, and `q_D` was determined from it. `v[P]` and `v[n]` do not: both
//! are *changes* in the electron distribution, and the nuclei do not change
//! with them. Getting this wrong adds the entire ground-state nuclear term a
//! second time, which is large and would not look like a subtle error.

use anyhow::{ensure, Context, Result};
use ndarray::Array2;

use super::conductor::SurfaceElements;
use super::cpcm::ContinuumSolvation;
use super::gradient::{conductor_matrix_gradient_bilinear, project_tessera_forces};
use super::potential::{electronic_potential, solute_potential};
use crate::embedding::PreparedGaussianEmbedding;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

/// Whether a density's potential includes its nuclei.
#[derive(Clone, Copy, PartialEq)]
enum Nuclei {
    /// A total density: the solute's nuclei belong to its potential.
    Included,
    /// A difference or transition density: the nuclei do not change with it.
    Excluded,
}

/// The solvation contribution to an excited state's nuclear gradient.
///
/// `ground_charges` must be the converged ground-state surface charges, and
/// `relaxed_difference` and `transition` the spin-summed relaxed difference
/// density and symmetrised transition density of the root in question.
///
/// `transition_weight` is the same kind of constant every quantity quadratic
/// in the transition density carries: the response solver's normalisation is
/// not the one the energy expression is written in. It is measured, not
/// derived, by the test that differentiates the assembled gradient.
///
/// Equilibrium only. A stable excited-state geometry implies a solvent relaxed
/// around it, and the non-equilibrium gradient is not defined here (nor
/// implemented in any surveyed code), so the caller must have converged the
/// response with the static dielectric.
#[allow(clippy::too_many_arguments)]
pub fn excited_state_solvation_gradient(
    molecule: &mut Molecule,
    solvation: &ContinuumSolvation,
    representation: RhfBasisRepresentation,
    ground_density: &Array2<f64>,
    ground_charges: &[f64],
    relaxed_difference: &Array2<f64>,
    transition: &Array2<f64>,
    transition_weight: f64,
    atoms: usize,
) -> Result<Vec<[f64; 3]>> {
    ensure!(
        ground_charges.len() == solvation.cavity().len(),
        "one ground-state charge per tessera is required"
    );
    let points: Vec<[f64; 3]> = solvation
        .cavity()
        .tesserae
        .iter()
        .map(|t| t.position)
        .collect();
    let scale = solvation.conductor_scale();

    // The charges the difference and transition densities would induce. Both
    // are electron-density changes, so neither potential carries nuclei.
    let charges_of = |molecule: &mut Molecule, density: &Array2<f64>| -> Result<Vec<f64>> {
        let potential = electronic_potential(molecule, density, representation, &points)?;
        solvation.charges_from_potential(&potential)
    };
    let relaxed_charges = charges_of(molecule, relaxed_difference)?;
    let transition_charges = charges_of(molecule, transition)?;

    // `(dv[X]/dxi) . q_Y`, as atom-resolved forces: the AO centres moving plus
    // the tesserae moving, the latter handed back to the atoms carrying them.
    let mut cross = |density: &Array2<f64>, charges: &[f64], nuclei: Nuclei| -> Result<Vec<[f64; 3]>> {
        let environment = solvation.environment(charges)?;
        let prepared = PreparedGaussianEmbedding::new(molecule, &environment, representation)
            .context("failed to prepare the reaction field for a cross gradient")?;
        let embedding = match nuclei {
            Nuclei::Included => prepared.gradient(density)?,
            Nuclei::Excluded => prepared.electronic_gradient(density)?,
        };
        let mut total =
            project_tessera_forces(solvation.cavity(), &embedding.point_charge_gradient, atoms)?;
        ensure!(
            embedding.qm_gradient.len() == atoms,
            "the embedding gradient covers {} atoms, expected {atoms}",
            embedding.qm_gradient.len()
        );
        for (slot, term) in total.iter_mut().zip(&embedding.qm_gradient) {
            for axis in 0..3 {
                slot[axis] += term[axis];
            }
        }
        Ok(total)
    };

    let mut gradient = vec![[0.0f64; 3]; atoms];
    let mut add = |terms: &[[f64; 3]], weight: f64, gradient: &mut Vec<[f64; 3]>| {
        for (slot, term) in gradient.iter_mut().zip(terms) {
            for axis in 0..3 {
                slot[axis] += weight * term[axis];
            }
        }
    };

    // --- Term A: the relaxed difference density in the ground-state field ---
    let a_first = cross(relaxed_difference, ground_charges, Nuclei::Excluded)?;
    let a_second = cross(ground_density, &relaxed_charges, Nuclei::Included)?;
    let a_surface = conductor_matrix_gradient_bilinear(
        solvation.cavity(),
        &relaxed_charges,
        ground_charges,
        SurfaceElements::Gaussian,
        scale,
        atoms,
    )?;
    add(&a_first, 1.0, &mut gradient);
    add(&a_second, 1.0, &mut gradient);
    // The bilinear helper differentiates `(1/2f) a^T S b`; the term wanted is
    // `(1/f) q_P^T (dS) q_D`.
    add(&a_surface, 2.0, &mut gradient);

    // --- Term B: the transition density polarising the continuum ------------
    // Both halves of `d/dxi (v[n] . q_n)` are equal, so the 1/2 in front
    // cancels one of them and the surface term keeps its own factor.
    let b_cross = cross(transition, &transition_charges, Nuclei::Excluded)?;
    let b_surface = conductor_matrix_gradient_bilinear(
        solvation.cavity(),
        &transition_charges,
        &transition_charges,
        SurfaceElements::Gaussian,
        scale,
        atoms,
    )?;
    add(&b_cross, transition_weight, &mut gradient);
    add(&b_surface, transition_weight, &mut gradient);

    let _ = solute_potential;
    ensure!(
        gradient.iter().flatten().all(|value| value.is_finite()),
        "the excited-state solvation gradient contains a non-finite component"
    );
    Ok(gradient)
}
