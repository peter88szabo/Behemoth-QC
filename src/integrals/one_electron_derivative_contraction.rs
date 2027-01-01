//! Reusable contraction of one-electron AO integral derivatives.
//!
//! Correlated gradients require one matrix for core-Hamiltonian derivatives
//! and another for overlap derivatives. Keeping these weights independent
//! avoids forcing post-Hartree-Fock densities into the RHF-specific Pulay path.

use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::Array2;

use crate::molecule::Molecule;

use super::kinetic_ao_pair_value_and_grad::kinetic_ao_pair_sym_value_and_grad;
use super::nuclear_ao_pair_value_and_grad::nuclear_ao_pair_value_and_grad;
use super::overlap::overlap_ao_pair_value_and_grad;

/// Separately accumulated one-electron derivative contributions and timings.
pub(crate) struct OneElectronDerivativeContraction {
    pub core_gradient: Vec<[f64; 3]>,
    pub overlap_gradient: Vec<[f64; 3]>,
    pub kinetic_seconds: f64,
    pub nuclear_attraction_seconds: f64,
    pub overlap_seconds: f64,
    pub total_seconds: f64,
}

/// Contracts delta with h derivatives and Wprime with overlap derivatives.
pub(crate) fn contract_one_electron_derivatives(
    molecule: &Molecule,
    delta: &Array2<f64>,
    w_prime: &Array2<f64>,
) -> Result<OneElectronDerivativeContraction> {
    let total_start = Instant::now();
    let nao = molecule.ao_data_flat.len();
    let atom_count = molecule.atom.len();
    if delta.dim() != (nao, nao) || w_prime.dim() != (nao, nao) {
        bail!("one-electron derivative weights do not match the Cartesian AO dimension");
    }
    let centers = molecule
        .atom
        .iter()
        .map(|atom| atom.coord)
        .collect::<Vec<_>>();
    let charges = molecule
        .atom
        .iter()
        .map(|atom| atom.effective_nuclear_charge() as f64)
        .collect::<Vec<_>>();

    let kinetic_start = Instant::now();
    let mut kinetic_gradient = vec![[0.0; 3]; atom_count];
    for mu in 0..nao {
        let ao_mu = &molecule.ao_data_flat[mu];
        for nu in 0..=mu {
            let ao_nu = &molecule.ao_data_flat[nu];
            let pair_factor = if mu == nu { 1.0 } else { 2.0 };
            let weight = pair_factor * delta[(mu, nu)];
            if weight == 0.0 {
                continue;
            }
            let (_, derivative_a, derivative_b) = kinetic_ao_pair_sym_value_and_grad(
                &ao_mu.lquant,
                &ao_nu.lquant,
                &ao_mu.exps,
                &ao_nu.exps,
                &ao_mu.coeffs,
                &ao_nu.coeffs,
                &ao_mu.center,
                &ao_nu.center,
            );
            for axis in 0..3 {
                kinetic_gradient[ao_mu.atomindex][axis] += weight * derivative_a[axis];
                kinetic_gradient[ao_nu.atomindex][axis] += weight * derivative_b[axis];
            }
        }
    }
    let kinetic_seconds = kinetic_start.elapsed().as_secs_f64();

    let attraction_start = Instant::now();
    let mut attraction_gradient = vec![[0.0; 3]; atom_count];
    for mu in 0..nao {
        let ao_mu = &molecule.ao_data_flat[mu];
        for nu in 0..=mu {
            let ao_nu = &molecule.ao_data_flat[nu];
            let pair_factor = if mu == nu { 1.0 } else { 2.0 };
            let weight = pair_factor * delta[(mu, nu)];
            if weight == 0.0 {
                continue;
            }
            let (_, derivative_a, derivative_b, derivative_nuclei) = nuclear_ao_pair_value_and_grad(
                &ao_mu.lquant,
                &ao_nu.lquant,
                &ao_mu.exps,
                &ao_nu.exps,
                &ao_mu.coeffs,
                &ao_nu.coeffs,
                &ao_mu.center,
                &ao_nu.center,
                &centers,
                &charges,
            );
            for axis in 0..3 {
                attraction_gradient[ao_mu.atomindex][axis] += weight * derivative_a[axis];
                attraction_gradient[ao_nu.atomindex][axis] += weight * derivative_b[axis];
            }
            for atom in 0..atom_count {
                for axis in 0..3 {
                    attraction_gradient[atom][axis] += weight * derivative_nuclei[atom][axis];
                }
            }
        }
    }
    // Correlated/response densities use the identical ECP derivative operator
    // as HF/DFT; delta is already spin-summed in the Cartesian AO convention.
    let ecp_gradient = crate::integrals::ecp::contract_gradient(molecule, delta)?;
    for (row, correction) in attraction_gradient.iter_mut().zip(ecp_gradient) {
        for axis in 0..3 { row[axis] += correction[axis]; }
    }
    let nuclear_attraction_seconds = attraction_start.elapsed().as_secs_f64();

    let overlap_start = Instant::now();
    let mut overlap_gradient = vec![[0.0; 3]; atom_count];
    for mu in 0..nao {
        let ao_mu = &molecule.ao_data_flat[mu];
        for nu in 0..=mu {
            let ao_nu = &molecule.ao_data_flat[nu];
            let pair_factor = if mu == nu { 1.0 } else { 2.0 };
            let weight = pair_factor * w_prime[(mu, nu)];
            if weight == 0.0 {
                continue;
            }
            let (_, derivative_a, derivative_b) = overlap_ao_pair_value_and_grad(
                &ao_mu.lquant,
                &ao_nu.lquant,
                &ao_mu.exps,
                &ao_nu.exps,
                &ao_mu.coeffs,
                &ao_nu.coeffs,
                &ao_mu.center,
                &ao_nu.center,
            );
            for axis in 0..3 {
                overlap_gradient[ao_mu.atomindex][axis] += weight * derivative_a[axis];
                overlap_gradient[ao_nu.atomindex][axis] += weight * derivative_b[axis];
            }
        }
    }
    let overlap_seconds = overlap_start.elapsed().as_secs_f64();

    for atom in 0..atom_count {
        for axis in 0..3 {
            kinetic_gradient[atom][axis] += attraction_gradient[atom][axis];
        }
    }
    Ok(OneElectronDerivativeContraction {
        core_gradient: kinetic_gradient,
        overlap_gradient,
        kinetic_seconds,
        nuclear_attraction_seconds,
        overlap_seconds,
        total_seconds: total_start.elapsed().as_secs_f64(),
    })
}
