use anyhow::{bail, Result};

use crate::hamiltonian::xtb_hamiltonian::{XtbEnergy, XtbWavefunction};

use super::solver::stddft_spectrum;
use super::types::{StddftInput, StddftOptions, StddftResult};

/// Run sTDA on Behemoth's retained GFN1-xTB orbitals.
///
/// Enable xTB dipole-matrix construction before the SCF calculation to obtain
/// paper-consistent oscillator strengths. If the matrices were not retained,
/// excitation energies are still returned and intensities remain `None`.
pub fn stda_spectrum_from_xtb(energy: &XtbEnergy, options: StddftOptions) -> Result<StddftResult> {
    let wavefunction = energy
        .wavefunction
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("xTB wavefunction data not available for sTDA"))?;
    if !common_spatial_orbitals(wavefunction) {
        bail!(
            "the current sTDA adapter supports closed-shell common spatial xTB orbitals only; unrestricted/open-shell sTDA is not implemented"
        );
    }
    let occupations = wavefunction
        .occ_alpha
        .iter()
        .zip(&wavefunction.occ_beta)
        .map(|(alpha, beta)| alpha + beta)
        .collect::<Vec<_>>();
    let atomic_hardnesses = (0..wavefunction.gamma_atom.nrows())
        .map(|atom| wavefunction.gamma_atom[(atom, atom)])
        .collect::<Vec<_>>();
    let dipole_matrices = energy.scf_data.as_ref().and_then(|data| {
        Some([
            data.dipole_x.as_ref()?,
            data.dipole_y.as_ref()?,
            data.dipole_z.as_ref()?,
        ])
    });

    stddft_spectrum(
        StddftInput {
            overlap: &wavefunction.overlap,
            coefficients: &wavefunction.c_alpha,
            occupations: &occupations,
            mo_energies: &wavefunction.mo_energies_alpha,
            ao_to_atom: &wavefunction.ao_to_atom,
            atom_labels: &wavefunction.atom_labels,
            atom_coords_bohr: &wavefunction.atom_coords_bohr,
            ao_kinds: Some(&wavefunction.ao_kinds),
            atomic_hardnesses: Some(&atomic_hardnesses),
            dipole_matrices,
            orbital_source: "Behemoth GFN1-xTB",
        },
        options,
    )
}

fn common_spatial_orbitals(wavefunction: &XtbWavefunction) -> bool {
    if wavefunction.c_alpha.dim() != wavefunction.c_beta.dim()
        || wavefunction.occ_alpha.len() != wavefunction.occ_beta.len()
    {
        return false;
    }
    wavefunction
        .c_alpha
        .iter()
        .zip(wavefunction.c_beta.iter())
        .all(|(alpha, beta)| (alpha - beta).abs() <= 1.0e-10)
}
