//! The solute's electrostatic potential at the cavity surface.
//!
//! This is the quantity the conductor equations are driven by: at each tessera
//! the potential of the nuclei plus that of the electron density,
//!
//! ```text
//! V(s) = sum_A Z_A / |R_A - s|  -  integral rho(r) / |r - s| dr
//! ```
//!
//! The electronic term is an expectation value of the same one-electron
//! operator that a point charge contributes to the Fock matrix, evaluated with
//! a unit charge at `s`. Rather than build that operator once per tessera --
//! a thousand matrices, each needing its own spherical transform -- the
//! density is folded onto the Cartesian product space once and every tessera
//! then contracts against Cartesian integrals directly.

use anyhow::{ensure, Result};
use ndarray::Array2;
use rayon::prelude::*;

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::nuclear::nuclear_ao_pair_single_nucleus;
use crate::molecule::Molecule;

/// Potential of the solute at each of `points`, in Hartree per unit charge.
///
/// `density` is the total AO density in `representation`; for an unrestricted
/// reference pass `P_alpha + P_beta`.
pub fn solute_potential(
    molecule: &mut Molecule,
    density: &Array2<f64>,
    representation: RhfBasisRepresentation,
    points: &[[f64; 3]],
) -> Result<Vec<f64>> {
    potential_at(molecule, density, representation, points, true)
}

/// The **electronic** potential alone, with no nuclear contribution.
///
/// What a response calculation needs. The reaction field responds to a change
/// in the electron density; the nuclei do not move with it, so including their
/// potential would add a large constant that has nothing to do with the
/// response and would swamp it.
///
/// A transition density integrates to zero electrons, so its potential is a
/// genuine difference field rather than the field of a charge distribution.
pub fn electronic_potential(
    molecule: &mut Molecule,
    density: &Array2<f64>,
    representation: RhfBasisRepresentation,
    points: &[[f64; 3]],
) -> Result<Vec<f64>> {
    potential_at(molecule, density, representation, points, false)
}

fn potential_at(
    molecule: &mut Molecule,
    density: &Array2<f64>,
    representation: RhfBasisRepresentation,
    points: &[[f64; 3]],
    include_nuclei: bool,
) -> Result<Vec<f64>> {
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let aos = molecule.ao_data_flat.clone();
    ensure!(!aos.is_empty(), "the solute potential needs a molecular AO basis");

    let cartesian_density = match representation {
        RhfBasisRepresentation::Spherical => {
            MolecularSphericalBasis::new(molecule).fold_density_to_cartesian(density)?
        }
        RhfBasisRepresentation::Cartesian => density.clone(),
    };
    ensure!(
        cartesian_density.dim() == (aos.len(), aos.len()),
        "density dimension {:?} does not match the {} Cartesian AOs",
        cartesian_density.dim(),
        aos.len()
    );

    let nuclei: Vec<([f64; 3], f64)> = if include_nuclei {
        molecule
            .atom
            .iter()
            .map(|a| (a.coord, a.effective_nuclear_charge() as f64))
            .collect()
    } else {
        Vec::new()
    };

    Ok(points
        .par_iter()
        .map(|&s| {
            // Nuclei: an ordinary Coulomb sum. Empty, and so zero, when the
            // caller asked for the electronic potential alone.
            let nuclear: f64 = nuclei
                .iter()
                .map(|&(r, z)| {
                    let d = [r[0] - s[0], r[1] - s[1], r[2] - s[2]];
                    z / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                })
                .sum();
            // Electrons: the kernel returns `-znuc * integral(phi phi / |r-s|)`,
            // so contracting it with the density gives the electronic potential
            // with its sign already right.
            let mut electronic = 0.0;
            for mu in 0..aos.len() {
                let a = &aos[mu];
                for nu in 0..=mu {
                    let b = &aos[nu];
                    let integral = nuclear_ao_pair_single_nucleus(
                        &a.lquant, &b.lquant, &a.exps, &b.exps, &a.coeffs, &b.coeffs, &a.center,
                        &b.center, &s, 1.0,
                    );
                    // Off-diagonal pairs appear twice in the symmetric density.
                    let weight = if mu == nu { 1.0 } else { 2.0 };
                    electronic += weight * cartesian_density[(mu, nu)] * integral;
                }
            }
            nuclear + electronic
        })
        .collect())
}
