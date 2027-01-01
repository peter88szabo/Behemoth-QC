//! Finite occupied-virtual stability search for converged UHF determinants.
//!
//! The search rotates frontier occupied and virtual orbitals, evaluates the
//! exact UHF energy with the retained AO integrals, and returns the lowest
//! downhill determinant. It is optional because its cost is several Fock
//! builds, but it supplies a robust escape from symmetry-restricted or local
//! stationary points without differentiating through the SCF iteration.

use std::time::Instant;

use anyhow::Result;
use ndarray::Array2;

use crate::molecule_integrals::PackedAoEri;

use super::super::options::RhfOptions;
use super::open_shell_fock::build_open_shell_focks;
use super::uhf::{one_spin_density, uhf_electronic_energy};

pub(super) struct UhfStabilityCandidate {
    pub(super) alpha_orbitals: Array2<f64>,
    pub(super) beta_orbitals: Array2<f64>,
    pub(super) alpha_density: Array2<f64>,
    pub(super) beta_density: Array2<f64>,
    pub(super) alpha_fock: Array2<f64>,
    pub(super) beta_fock: Array2<f64>,
    pub(super) electronic_energy: f64,
}

pub(super) struct UhfStabilitySearch {
    pub(super) candidate: Option<UhfStabilityCandidate>,
    pub(super) fock_seconds: f64,
}

/// Searches alpha, beta, and opposite-spin frontier rotation directions.
#[allow(clippy::too_many_arguments)]
pub(super) fn search_uhf_instability(
    alpha_orbitals: &Array2<f64>,
    beta_orbitals: &Array2<f64>,
    alpha_electrons: usize,
    beta_electrons: usize,
    core: &Array2<f64>,
    eris: &PackedAoEri,
    reference_energy: f64,
    options: &RhfOptions,
) -> Result<UhfStabilitySearch> {
    let started = Instant::now();
    let dimension = alpha_orbitals.ncols();
    let alpha_pairs = frontier_pairs(
        alpha_electrons,
        dimension,
        options.uhf_stability_occupied_window,
        options.uhf_stability_virtual_window,
    );
    let beta_pairs = frontier_pairs(
        beta_electrons,
        dimension,
        options.uhf_stability_occupied_window,
        options.uhf_stability_virtual_window,
    );
    let mut best: Option<UhfStabilityCandidate> = None;
    let angle = options.uhf_stability_rotation;

    for &(occupied, virtual_orbital) in &alpha_pairs {
        for sign in [-1.0, 1.0] {
            let trial_alpha = rotate_pair(alpha_orbitals, occupied, virtual_orbital, sign * angle);
            consider_trial(
                trial_alpha,
                beta_orbitals.clone(),
                alpha_electrons,
                beta_electrons,
                core,
                eris,
                reference_energy,
                options.uhf_stability_tolerance,
                &mut best,
            )?;
        }
    }
    for &(occupied, virtual_orbital) in &beta_pairs {
        for sign in [-1.0, 1.0] {
            let trial_beta = rotate_pair(beta_orbitals, occupied, virtual_orbital, sign * angle);
            consider_trial(
                alpha_orbitals.clone(),
                trial_beta,
                alpha_electrons,
                beta_electrons,
                core,
                eris,
                reference_energy,
                options.uhf_stability_tolerance,
                &mut best,
            )?;
        }
    }

    // Opposite alpha and beta rotations are the direct probe for an instability
    // that lowers a common-orbital ROHF determinant into the unrestricted space.
    for (&(alpha_occupied, alpha_virtual), &(beta_occupied, beta_virtual)) in
        alpha_pairs.iter().zip(&beta_pairs)
    {
        for sign in [-1.0, 1.0] {
            let trial_alpha =
                rotate_pair(alpha_orbitals, alpha_occupied, alpha_virtual, sign * angle);
            let trial_beta = rotate_pair(beta_orbitals, beta_occupied, beta_virtual, -sign * angle);
            consider_trial(
                trial_alpha,
                trial_beta,
                alpha_electrons,
                beta_electrons,
                core,
                eris,
                reference_energy,
                options.uhf_stability_tolerance,
                &mut best,
            )?;
        }
    }

    Ok(UhfStabilitySearch {
        candidate: best,
        fock_seconds: started.elapsed().as_secs_f64(),
    })
}

#[allow(clippy::too_many_arguments)]
fn consider_trial(
    alpha_orbitals: Array2<f64>,
    beta_orbitals: Array2<f64>,
    alpha_electrons: usize,
    beta_electrons: usize,
    core: &Array2<f64>,
    eris: &PackedAoEri,
    reference_energy: f64,
    tolerance: f64,
    best: &mut Option<UhfStabilityCandidate>,
) -> Result<()> {
    let alpha_density = one_spin_density(&alpha_orbitals, alpha_electrons)?;
    let beta_density = one_spin_density(&beta_orbitals, beta_electrons)?;
    let (alpha_fock, beta_fock) =
        build_open_shell_focks(core, &alpha_density, &beta_density, eris)?;
    let electronic_energy =
        uhf_electronic_energy(&alpha_density, &beta_density, core, &alpha_fock, &beta_fock)?;
    let best_energy = best
        .as_ref()
        .map(|candidate| candidate.electronic_energy)
        .unwrap_or(reference_energy - tolerance);
    if electronic_energy < best_energy {
        *best = Some(UhfStabilityCandidate {
            alpha_orbitals,
            beta_orbitals,
            alpha_density,
            beta_density,
            alpha_fock,
            beta_fock,
            electronic_energy,
        });
    }
    Ok(())
}

fn frontier_pairs(
    occupied: usize,
    orbitals: usize,
    occupied_window: usize,
    virtual_window: usize,
) -> Vec<(usize, usize)> {
    let occupied_start = occupied.saturating_sub(occupied_window);
    let virtual_end = (occupied + virtual_window).min(orbitals);
    let mut pairs = Vec::new();
    for occupied_orbital in occupied_start..occupied {
        for virtual_orbital in occupied..virtual_end {
            pairs.push((occupied_orbital, virtual_orbital));
        }
    }
    pairs
}

fn rotate_pair(
    orbitals: &Array2<f64>,
    occupied: usize,
    virtual_orbital: usize,
    angle: f64,
) -> Array2<f64> {
    let mut rotated = orbitals.clone();
    let occupied_column = orbitals.column(occupied).to_owned();
    let virtual_column = orbitals.column(virtual_orbital).to_owned();
    let cosine = angle.cos();
    let sine = angle.sin();
    rotated
        .column_mut(occupied)
        .assign(&(&occupied_column * cosine + &virtual_column * sine));
    rotated
        .column_mut(virtual_orbital)
        .assign(&(&virtual_column * cosine - &occupied_column * sine));
    rotated
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn orbital_pair_rotation_is_orthogonal() {
        let orbitals = array![[1.0, 0.0], [0.0, 1.0]];
        let rotated = rotate_pair(&orbitals, 0, 1, 0.17);
        let metric = rotated.t().dot(&rotated);
        assert!((metric[(0, 0)] - 1.0).abs() < 1.0e-14);
        assert!((metric[(1, 1)] - 1.0).abs() < 1.0e-14);
        assert!(metric[(0, 1)].abs() < 1.0e-14);
    }
}
