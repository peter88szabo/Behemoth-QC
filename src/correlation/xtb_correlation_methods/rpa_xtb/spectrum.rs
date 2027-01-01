use anyhow::{bail, Result};
use ndarray::Array2;

use super::types::RpaConfiguration;

/// Compute approximate oscillator strengths from xTB-style transition dipoles.
///
/// The transition dipole integrals are built with the same midpoint
/// approximation used by the approximate Boys localization machinery. This is
/// not a replacement for exact dipole integrals, but it gives a useful first
/// intensity diagnostic for RPA and TDA roots using only overlap and nuclear
/// coordinates already present in the xTB wavefunction.
pub(crate) fn oscillator_strengths_from_approx_dipoles(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    configurations: &[RpaConfiguration],
    excitation_energies: &[f64],
    root_vectors: &Array2<f64>,
) -> Result<Vec<f64>> {
    let transition_dipoles = approximate_mo_transition_dipoles(
        overlap,
        coefficients,
        ao_to_atom,
        atom_coords_bohr,
        configurations,
    )?;
    if root_vectors.nrows() != configurations.len()
        || root_vectors.ncols() != excitation_energies.len()
    {
        bail!("transition vectors do not match the RPA configuration or root count");
    }

    let mut strengths = Vec::with_capacity(excitation_energies.len());
    for root in 0..excitation_energies.len() {
        let mut mu = [0.0_f64; 3];
        for cfg in 0..configurations.len() {
            let amplitude = root_vectors[(cfg, root)];
            mu[0] += amplitude * transition_dipoles[cfg][0];
            mu[1] += amplitude * transition_dipoles[cfg][1];
            mu[2] += amplitude * transition_dipoles[cfg][2];
        }
        let mu2 = mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2];
        strengths.push((2.0 / 3.0) * excitation_energies[root].max(0.0) * mu2);
    }

    Ok(strengths)
}

fn approximate_mo_transition_dipoles(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    configurations: &[RpaConfiguration],
) -> Result<Vec<[f64; 3]>> {
    let (nbf, norb) = coefficients.dim();
    if overlap.dim() != (nbf, nbf) {
        bail!("overlap dimension mismatch in approximate transition dipoles");
    }
    if ao_to_atom.len() < nbf {
        bail!("ao_to_atom mapping too short in approximate transition dipoles");
    }
    for &atom in ao_to_atom.iter().take(nbf) {
        if atom >= atom_coords_bohr.len() {
            bail!("ao_to_atom index exceeds coordinate count in approximate transition dipoles");
        }
    }

    let mut out = Vec::with_capacity(configurations.len());
    for cfg in configurations {
        if cfg.occupied >= norb || cfg.virtual_orbital >= norb {
            bail!("RPA configuration orbital index exceeds coefficient column count");
        }
        let mut dip = [0.0_f64; 3];
        for mu in 0..nbf {
            let atom_mu = ao_to_atom[mu];
            for nu in 0..nbf {
                let atom_nu = ao_to_atom[nu];
                let weight = coefficients[(mu, cfg.occupied)]
                    * overlap[(mu, nu)]
                    * coefficients[(nu, cfg.virtual_orbital)];
                for xyz in 0..3 {
                    let midpoint =
                        0.5 * (atom_coords_bohr[atom_mu][xyz] + atom_coords_bohr[atom_nu][xyz]);
                    dip[xyz] += weight * midpoint;
                }
            }
        }
        out.push(dip);
    }

    Ok(out)
}
