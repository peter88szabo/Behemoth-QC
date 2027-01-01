use anyhow::{bail, Result};

use crate::hamiltonian::xtb_hamiltonian::{XtbEnergy, XtbWavefunction};

use super::correction::rassolov_ssg_correction;
use super::types::{RassolovSsgInput, RassolovSsgOptions, RassolovSsgResult};

/// Convenience wrapper for applying fixed-orbital Rassolov SSG to xTB output.
///
/// The current implementation supports common spatial orbitals, which covers
/// RHF and the ROHF-like xTB reference used in this codebase. True spin-separated
/// UHF needs alpha beta pairing and is intentionally rejected for now.
pub fn rassolov_ssg_correction_from_xtb(
    energy: &XtbEnergy,
    options: RassolovSsgOptions,
) -> Result<RassolovSsgResult> {
    let wfn = energy
        .wavefunction
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("xTB wavefunction data not available"))?;
    if !common_spatial_orbitals(wfn) {
        bail!(
            "Rassolov SSG xTB wrapper currently supports RHF and ROHF common spatial orbitals only; true UHF alpha beta pairing is not implemented"
        );
    }

    let occupations = wfn
        .occ_alpha
        .iter()
        .zip(wfn.occ_beta.iter())
        .map(|(a, b)| a + b)
        .collect::<Vec<_>>();
    let fock = 0.5 * (&wfn.fock_alpha + &wfn.fock_beta);

    rassolov_ssg_correction(
        RassolovSsgInput {
            overlap: &wfn.overlap,
            h0: &wfn.h0,
            fock: &fock,
            coefficients: &wfn.c_alpha,
            occupations: &occupations,
            mo_energies: &wfn.mo_energies_alpha,
            ao_to_atom: &wfn.ao_to_atom,
            atom_labels: &wfn.atom_labels,
            gamma_atom: &wfn.gamma_atom,
            atom_coords_bohr: Some(&wfn.atom_coords_bohr),
            reference_energy: energy.e_total,
        },
        options,
    )
}

fn common_spatial_orbitals(wfn: &XtbWavefunction) -> bool {
    if wfn.c_alpha.dim() != wfn.c_beta.dim() || wfn.occ_alpha.len() != wfn.occ_beta.len() {
        return false;
    }
    for i in 0..wfn.c_alpha.nrows() {
        for j in 0..wfn.c_alpha.ncols() {
            if (wfn.c_alpha[(i, j)] - wfn.c_beta[(i, j)]).abs() > 1.0e-10 {
                return false;
            }
        }
    }
    true
}
