use anyhow::{bail, Result};

use super::types::{RpaConfiguration, RpaXtbInput, RpaXtbOptions, EV_TO_HARTREE};

pub(crate) struct OrbitalSpaces {
    pub(crate) occupied: Vec<usize>,
    pub(crate) virtuals: Vec<usize>,
    pub(crate) singly_occupied: Vec<usize>,
    pub(crate) configurations: Vec<RpaConfiguration>,
}

/// Select the restricted particle-hole space used by the RPA correction.
///
/// The RPA equations are built only for closed-shell-like occupied orbitals and
/// empty virtual orbitals. Singly occupied ROHF orbitals are deliberately left
/// out because the current implementation is the spin-adapted closed-pair RPA
/// correction. The active energy window follows the sTDA idea: occupied and
/// virtual orbitals close to the frontier region are retained, and the final
/// particle-hole list is limited by twice the requested window.
pub(crate) fn select_orbital_spaces(
    input: &RpaXtbInput<'_>,
    options: &RpaXtbOptions,
) -> Result<OrbitalSpaces> {
    validate_basic_input(input)?;

    let occupied = input
        .occupations
        .iter()
        .enumerate()
        .filter_map(|(i, &occ)| {
            if occ > 2.0 - options.occ_threshold {
                Some(i)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let virtuals = input
        .occupations
        .iter()
        .enumerate()
        .filter_map(|(i, &occ)| {
            if occ < options.virtual_threshold {
                Some(i)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let singly_occupied = input
        .occupations
        .iter()
        .enumerate()
        .filter_map(|(i, &occ)| {
            if occ >= options.virtual_threshold && occ <= 2.0 - options.occ_threshold {
                Some(i)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();

    if occupied.is_empty() {
        bail!("RPA-xTB needs at least one doubly occupied orbital");
    }
    if virtuals.is_empty() {
        bail!("RPA-xTB needs at least one virtual orbital");
    }

    let homo = occupied
        .iter()
        .map(|&i| input.mo_energies[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let lumo = virtuals
        .iter()
        .map(|&a| input.mo_energies[a])
        .fold(f64::INFINITY, f64::min);
    let window = options.active_energy_window_ev * EV_TO_HARTREE;

    let active_occ = occupied
        .iter()
        .copied()
        .filter(|&i| homo - input.mo_energies[i] <= window)
        .collect::<Vec<_>>();
    let active_virt = virtuals
        .iter()
        .copied()
        .filter(|&a| input.mo_energies[a] - lumo <= window)
        .collect::<Vec<_>>();

    let mut configurations = Vec::new();
    for &i in &active_occ {
        for &a in &active_virt {
            let gap = input.mo_energies[a] - input.mo_energies[i];
            if gap > 0.0 && gap <= 2.0 * window {
                configurations.push(RpaConfiguration {
                    occupied: i,
                    virtual_orbital: a,
                    energy_gap: gap,
                });
            }
        }
    }

    if configurations.is_empty() {
        bail!(
            "RPA-xTB active space is empty; increase active_energy_window_ev or check occupations"
        );
    }

    Ok(OrbitalSpaces {
        occupied: active_occ,
        virtuals: active_virt,
        singly_occupied,
        configurations,
    })
}

fn validate_basic_input(input: &RpaXtbInput<'_>) -> Result<()> {
    let (nbf, norb) = input.coefficients.dim();
    if input.overlap.dim() != (nbf, nbf) {
        bail!("RPA-xTB overlap dimension does not match coefficients");
    }
    if input.occupations.len() != norb || input.mo_energies.len() != norb {
        bail!("RPA-xTB occupations and orbital energies must match coefficient column count");
    }
    if input.ao_to_atom.len() < nbf {
        bail!("RPA-xTB ao_to_atom mapping is too short");
    }
    if input.gamma_j.dim() != (input.atom_labels.len(), input.atom_labels.len())
        || input.gamma_k.dim() != (input.atom_labels.len(), input.atom_labels.len())
    {
        bail!("RPA-xTB J and K gamma kernels must be natoms x natoms");
    }
    Ok(())
}
