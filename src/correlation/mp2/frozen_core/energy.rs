use anyhow::{bail, Result};
use ndarray::Array4;

use super::orbital_spaces::FrozenCoreOrbitalSpaces;

/// Spin-resolved frozen-core MP2 energy components before result assembly.
pub(crate) struct FrozenCoreEnergyComponents {
    pub(crate) opposite_spin: f64,
    pub(crate) same_spin: f64,
    pub(crate) smallest_denominator: f64,
    pub(crate) excitation_terms: usize,
}

/// Evaluates the conventional canonical closed-shell frozen-core MP2 energy.
///
/// Only active occupied and active virtual orbitals occur in the excitation
/// sums. The absolute MO indices retained in `spaces` are used for orbital
/// energies, so compact integral tensors never change the physical labels.
pub(crate) fn evaluate_frozen_core_mp2(
    occupied_virtual_eris: &Array4<f64>,
    orbital_energies: &[f64],
    spaces: &FrozenCoreOrbitalSpaces,
    denominator_tolerance: f64,
) -> Result<FrozenCoreEnergyComponents> {
    let active_occupied = spaces.active_occupied();
    let active_virtual = spaces.active_virtual();
    if occupied_virtual_eris.dim()
        != (
            active_occupied.len(),
            active_virtual.len(),
            active_occupied.len(),
            active_virtual.len(),
        )
    {
        bail!("frozen-core MP2 occupied-virtual ERI block has an unexpected dimension");
    }
    if orbital_energies.len() != spaces.total_orbitals() {
        bail!("frozen-core MP2 orbital energies do not match the orbital partition");
    }

    let mut opposite_spin = 0.0;
    let mut same_spin = 0.0;
    let mut smallest_denominator = f64::INFINITY;
    let mut excitation_terms = 0usize;

    for (i_local, &i_mo) in active_occupied.iter().enumerate() {
        for (j_local, &j_mo) in active_occupied.iter().enumerate() {
            for (a_local, &a_mo) in active_virtual.iter().enumerate() {
                for (b_local, &b_mo) in active_virtual.iter().enumerate() {
                    let denominator = orbital_energies[i_mo] + orbital_energies[j_mo]
                        - orbital_energies[a_mo]
                        - orbital_energies[b_mo];
                    let denominator_magnitude = denominator.abs();
                    if denominator_magnitude < denominator_tolerance {
                        bail!(
                            "frozen-core MP2 denominator below tolerance for orbitals i={}, j={}, a={}, b={}: {:.6e} Hartree",
                            i_mo + 1,
                            j_mo + 1,
                            a_mo + 1,
                            b_mo + 1,
                            denominator
                        );
                    }
                    smallest_denominator = smallest_denominator.min(denominator_magnitude);

                    let coulomb = occupied_virtual_eris[(i_local, a_local, j_local, b_local)];
                    let exchange = occupied_virtual_eris[(i_local, b_local, j_local, a_local)];
                    opposite_spin += coulomb * coulomb / denominator;
                    same_spin += coulomb * (coulomb - exchange) / denominator;
                    excitation_terms += 1;
                }
            }
        }
    }

    Ok(FrozenCoreEnergyComponents {
        opposite_spin,
        same_spin,
        smallest_denominator,
        excitation_terms,
    })
}
