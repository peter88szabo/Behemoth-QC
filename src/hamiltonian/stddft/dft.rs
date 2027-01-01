//! Adapter from Behemoth's restricted global-hybrid Kohn-Sham result to the
//! generic sTDA/sTD-DFT response engine.

use anyhow::{ensure, Result};

use crate::correlation::dft::RksResult;
use crate::molecule::Molecule;
use crate::properties::dipolemoment::ao_dipole_matrices;
use crate::reference::ao_to_atom_mapping;

use super::solver::stddft_spectrum;
use super::types::{StddftInput, StddftOptions, StddftResult};

/// Run sTDA or sTD-DFT on a converged restricted global-hybrid DFT reference.
///
/// The exact-exchange fraction is part of the ground-state functional, not an
/// independently adjustable excited-state parameter for global hybrids. The
/// supplied options must therefore carry the same `a_x` as the converged RKS
/// result. Unrestricted references use the explicit-spin
/// `stddft_spectrum_from_uks` adapter; range-separated hybrids still require a
/// distinct parameterization and are intentionally not guessed here.
pub fn stddft_spectrum_from_rks(
    molecule: &mut Molecule,
    result: &RksResult,
    options: StddftOptions,
    functional_name: &str,
) -> Result<StddftResult> {
    ensure!(result.range_separation.is_none(),
        "sTDA/sTD-DFT parameterization for range-separated references is not yet supported");
    ensure!(
        result.converged,
        "sTD-DFT requires a converged RKS reference"
    );
    ensure!(
        result.exact_exchange_fraction > 0.0,
        "sTDA/sTD-DFT with normal DFT requires a global-hybrid functional with nonzero exact exchange"
    );
    ensure!(
        (options.exact_exchange - result.exact_exchange_fraction).abs() <= 1.0e-12,
        "sTD-DFT exact-exchange fraction ({}) differs from the RKS functional ({})",
        options.exact_exchange,
        result.exact_exchange_fraction
    );
    ensure!(
        result.occupied_orbitals > 0
            && result.occupied_orbitals < result.molecular_orbitals.ncols(),
        "sTD-DFT requires occupied and virtual RKS orbitals"
    );

    let mut occupations = vec![0.0_f64; result.molecular_orbitals.ncols()];
    occupations[..result.occupied_orbitals].fill(2.0);
    let ao_to_atom = ao_to_atom_mapping(molecule, result.basis_representation);
    let atom_labels = molecule
        .atom
        .iter()
        .map(|atom| atom.element.clone())
        .collect::<Vec<_>>();
    let atom_coords_bohr = molecule
        .atom
        .iter()
        .map(|atom| atom.coord)
        .collect::<Vec<_>>();
    let dipoles = ao_dipole_matrices(molecule, result.basis_representation)?;
    let orbital_source = format!("Behemoth RKS {functional_name}");

    stddft_spectrum(
        StddftInput {
            overlap: &result.overlap,
            coefficients: &result.molecular_orbitals,
            occupations: &occupations,
            mo_energies: &result.orbital_energies,
            ao_to_atom: &ao_to_atom,
            atom_labels: &atom_labels,
            atom_coords_bohr: &atom_coords_bohr,
            // Spherical p/d/f component ordering should be described by a
            // dedicated basis metadata adapter before chemical pi labels are
            // asserted. The response energies and exact dipoles do not depend
            // on these optional reporting-only AO labels.
            ao_kinds: None,
            atomic_hardnesses: None,
            dipole_matrices: Some([&dipoles[0], &dipoles[1], &dipoles[2]]),
            orbital_source: &orbital_source,
        },
        options,
    )
}
