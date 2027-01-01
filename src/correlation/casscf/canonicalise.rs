//! Canonical and natural orbitals of a converged CASSCF solution.
//!
//! The optimisation returns the orbitals as the rotations left them: the
//! energy is invariant to any rotation *within* the inactive, active or
//! virtual space, so nothing fixes those blocks. Afterwards each block is put
//! in its conventional form (PySCF `mc.canonicalization` / `natorb`,
//! OpenMolcas's final pseudo-canonical and natural orbitals):
//!
//! * **inactive and virtual**: eigenvectors of the Fock matrix of the total
//!   density, `F = F^I + F^A`, within each block; the eigenvalues are the
//!   orbital energies. Frozen-core orbitals are left as they are.
//! * **active**: natural orbitals, the eigenvectors of the one-particle density
//!   `gamma` (of the state average), occupations in descending order. The CI
//!   is re-solved in the rotated active orbitals, so the stored CI vectors,
//!   densities and transition properties refer to them; the energies are the
//!   same to the CI convergence, which is checked.
//!
//! Neither changes the energy. Both are what a NEVPT2 on top expects, and the
//! natural occupations are how an active space is judged.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::driver::{ci_options_for, densities_for, solve_for};
use super::generalised_fock::{orbital_gradient, OrbitalGradientInput};
use super::options::CasscfOptions;
use super::orbital_subspace::small_eigh;
use super::result::CasscfResult;
use crate::hamiltonian::hartree_fock::RhfResult;
use super::integral_source::CasscfIntegralSource;
use crate::molecule_integrals::PackedAoEri;

/// Largest energy change re-solving the CI in natural orbitals may cause.
const INVARIANCE_TOLERANCE: f64 = 1.0e-7;

/// Rotate `orbitals` within `block` by the eigenvectors of `matrix[block, block]`,
/// in ascending eigenvalue order. Returns the eigenvalues.
pub(crate) fn diagonalise_block(orbitals: &mut Array2<f64>, matrix: &Array2<f64>, block: &[usize]) -> Result<Vec<f64>> {
    if block.is_empty() {
        return Ok(Vec::new());
    }
    let sub = Array2::from_shape_fn((block.len(), block.len()), |(a, b)| matrix[(block[a], block[b])]);
    let (values, vectors) = small_eigh(&sub)?;
    let old = Array2::from_shape_fn((orbitals.nrows(), block.len()), |(mu, a)| orbitals[(mu, block[a])]);
    let new = old.dot(&vectors);
    for (a, &orbital) in block.iter().enumerate() {
        orbitals.column_mut(orbital).assign(&new.column(a));
    }
    Ok(values.to_vec())
}

pub fn canonicalise(
    reference: &RhfResult,
    ao_eris: &dyn CasscfIntegralSource,
    options: &CasscfOptions,
    mut result: CasscfResult,
) -> Result<CasscfResult> {
    let n_mo = result.molecular_orbitals.ncols();
    let inactive = result.inactive_orbitals.clone();
    let active = result.active_orbitals.clone();
    let frozen = &inactive[..options.frozen_core.min(inactive.len())];
    let optimised_inactive = &inactive[frozen.len()..];
    let mut is_occupied = vec![false; n_mo];
    for &orbital in inactive.iter().chain(&active) {
        is_occupied[orbital] = true;
    }
    let virtual_orbitals: Vec<usize> = (0..n_mo).filter(|p| !is_occupied[*p]).collect();

    let fock_at = |orbitals: &Array2<f64>, rdms: &super::rdm::ActiveSpaceRdms| -> Result<Array2<f64>> {
        let analytic = orbital_gradient(
            &OrbitalGradientInput {
                molecular_orbitals: orbitals,
                core_hamiltonian: &reference.core_hamiltonian,
                ao_eris,
                inactive: &inactive,
                active: &active,
            },
            &rdms.one_particle,
            &rdms.two_particle,
        )?;
        Ok(&analytic.inactive_fock + &analytic.active_fock)
    };

    let mut orbitals = result.molecular_orbitals.clone();
    let mut occupations = vec![0.0; n_mo];
    for &i in &inactive {
        occupations[i] = 2.0;
    }

    // Active natural orbitals first: they change gamma's basis, and the Fock
    // matrix used for the other blocks is invariant to active rotations.
    if options.natural_orbitals && !active.is_empty() {
        let negative = result.rdms.one_particle.mapv(|v| -v);
        let (values, vectors) = small_eigh(&negative)?;
        let old = Array2::from_shape_fn((orbitals.nrows(), active.len()), |(mu, a)| orbitals[(mu, active[a])]);
        let new = old.dot(&vectors);
        for (a, &orbital) in active.iter().enumerate() {
            orbitals.column_mut(orbital).assign(&new.column(a));
        }
        // Re-solve the CI in the rotated active space.
        let ci_options = ci_options_for(options);
        let solved = solve_for(&orbitals, reference, ao_eris, options, &ci_options, None)?;
        let (rdms, energy, state_energies) = densities_for(&solved, options)?;
        ensure!(
            (energy - result.energy).abs() < INVARIANCE_TOLERANCE,
            "natural-orbital rotation changed the CASSCF energy by {:.3e} Eh",
            energy - result.energy
        );
        for (a, &orbital) in active.iter().enumerate() {
            occupations[orbital] = -values[a];
        }
        result.energy = energy;
        result.state_energies = state_energies;
        result.state_spin_squared = solved.spin_squared.iter().take(result.state_energies.len()).copied().collect();
        result.rdms = rdms;
        result.ci_vectors = solved.ci_vectors;
        result.determinants = solved.determinants;
        result.ci_blocks = solved.blocks;
    } else {
        for (a, &orbital) in active.iter().enumerate() {
            occupations[orbital] = result.rdms.one_particle[(a, a)];
        }
    }

    let fock = fock_at(&orbitals, &result.rdms)?;
    let inactive_energies = diagonalise_block(&mut orbitals, &fock, optimised_inactive)?;
    let virtual_energies = diagonalise_block(&mut orbitals, &fock, &virtual_orbitals)?;
    if options.fix_degenerate_orbitals {
        use super::degenerate_convention::{fix_degenerate_sets, DEGENERACY_TOLERANCE};
        let overlap = &reference.overlap;
        let rotated = fix_degenerate_sets(&mut orbitals, overlap, optimised_inactive, &inactive_energies, DEGENERACY_TOLERANCE)?
            + fix_degenerate_sets(&mut orbitals, overlap, &virtual_orbitals, &virtual_energies, DEGENERACY_TOLERANCE)?;
        if options.verbosity > 0 && rotated > 0 {
            println!("  canonicalisation: {rotated} degenerate inactive/virtual orbitals put in the fixed convention");
        }
    }
    // Orbital energies in the final basis, for every block (the active ones
    // are the diagonal of F in the natural orbitals).
    let fock = fock_at(&orbitals, &result.rdms)?;
    result.orbital_energies = (0..n_mo).map(|p| fock[(p, p)]).collect();
    result.orbital_occupations = occupations;
    result.molecular_orbitals = orbitals;
    Ok(result)
}
