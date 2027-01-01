//! Small matrix and energy operations specific to restricted Kohn-Sham SCF.

use anyhow::{bail, Result};
use ndarray::Array2;

use crate::molecule::Molecule;

/// Forms a spin-summed density with occupation two per spatial orbital.
pub(super) fn closed_shell_density(
    coefficients: &Array2<f64>,
    occupied_orbitals: usize,
) -> Result<Array2<f64>> {
    if occupied_orbitals > coefficients.ncols() {
        bail!("RKS occupation exceeds the number of molecular orbitals");
    }
    let number_of_aos = coefficients.nrows();
    let mut density = Array2::<f64>::zeros((number_of_aos, number_of_aos));
    for first in 0..number_of_aos {
        for second in 0..=first {
            let value = 2.0
                * (0..occupied_orbitals)
                    .map(|orbital| coefficients[(first, orbital)] * coefficients[(second, orbital)])
                    .sum::<f64>();
            density[(first, second)] = value;
            density[(second, first)] = value;
        }
    }
    Ok(density)
}

/// Elementwise matrix trace Tr[P H] for symmetric AO matrices.
pub(super) fn density_operator_energy(
    density: &Array2<f64>,
    operator: &Array2<f64>,
) -> Result<f64> {
    if density.dim() != operator.dim() {
        bail!("RKS density and operator dimensions do not match");
    }
    Ok(density
        .iter()
        .zip(operator.iter())
        .map(|(&p, &h)| p * h)
        .sum())
}

/// RMS element change between two spin-summed AO densities.
pub(super) fn density_rms_change(old: &Array2<f64>, new: &Array2<f64>) -> Result<f64> {
    if old.dim() != new.dim() {
        bail!("RKS density matrices have inconsistent dimensions");
    }
    Ok((old
        .iter()
        .zip(new.iter())
        .map(|(&left, &right)| (right - left).powi(2))
        .sum::<f64>()
        / old.len().max(1) as f64)
        .sqrt())
}

/// Applies optional density damping after the ordinary Roothaan update.
pub(super) fn damp_density(
    old: &Array2<f64>,
    new: &Array2<f64>,
    damping: f64,
) -> Result<Array2<f64>> {
    if old.dim() != new.dim() {
        bail!("RKS density matrices have inconsistent dimensions");
    }
    Ok(new * (1.0 - damping) + old * damping)
}

/// Classical pairwise nuclear repulsion in Hartree.
pub(super) fn nuclear_repulsion_energy(molecule: &Molecule) -> Result<f64> {
    let mut energy = 0.0;
    for first in 0..molecule.atom.len() {
        for second in 0..first {
            let displacement = [
                molecule.atom[first].coord[0] - molecule.atom[second].coord[0],
                molecule.atom[first].coord[1] - molecule.atom[second].coord[1],
                molecule.atom[first].coord[2] - molecule.atom[second].coord[2],
            ];
            let distance_squared = displacement.iter().map(|value| value * value).sum::<f64>();
            if distance_squared <= f64::EPSILON {
                bail!("RKS nuclear repulsion is undefined for coincident atoms");
            }
            energy += molecule.atom[first].effective_nuclear_charge() as f64 * molecule.atom[second].effective_nuclear_charge() as f64
                / distance_squared.sqrt();
        }
    }
    Ok(energy)
}
