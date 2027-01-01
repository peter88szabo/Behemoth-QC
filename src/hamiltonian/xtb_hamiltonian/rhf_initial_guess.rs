//! Transfer data for using a GFN1 wavefunction as an all-electron RHF guess.

use anyhow::{Context, Result};
use ndarray::Array2;

use crate::integrals::eri_mcmurchie::primitive_norm;
use crate::integrals::overlap::overlap_ao_pair_no_norm;
use crate::molecule::{AODataFlat, Molecule};

use super::core::{
    build_xtb_mol_from_molecule, scaled_shell_coefficients, shell_ao_count, shell_cart_lquant,
    shell_sao_cart_coeffs,
};
use super::{gfn1_energy_closed_shell, XtbParams};

/// GFN1 orbitals and target-by-xTB overlaps needed by the RHF projector.
pub(crate) struct Gfn1RhfProjectionData {
    pub(crate) cross_overlap: Array2<f64>,
    pub(crate) coefficients: Array2<f64>,
    pub(crate) occupations: Vec<f64>,
}

/// Runs a zero-temperature closed-shell GFN1 calculation and builds overlaps
/// between the target normalized Gaussian AOs and the normalized xTB SAOs.
pub(crate) fn gfn1_rhf_projection_data(
    molecule: &Molecule,
    target_aos: &[AODataFlat],
) -> Result<Gfn1RhfProjectionData> {
    let parameters = XtbParams::from_default_gfn1_json_file()
        .context("failed to load the default GFN1 parameter set")?;
    let mut xtb_molecule = molecule.clone();
    xtb_molecule.method.elec_temp = 0.0;
    let energy = gfn1_energy_closed_shell(&xtb_molecule, &parameters, 0)
        .context("GFN1 calculation for the RHF initial guess failed")?;
    let wavefunction = energy
        .wavefunction
        .context("GFN1 calculation did not return a wavefunction")?;
    let xtb_basis = build_xtb_mol_from_molecule(&xtb_molecule, &parameters)?;

    let mut cross_overlap = Array2::<f64>::zeros((target_aos.len(), xtb_basis.nbf));
    for (target_index, target) in target_aos.iter().enumerate() {
        let target_coefficients = target
            .exps
            .iter()
            .zip(&target.coeffs)
            .map(|(&exponent, &coefficient)| coefficient * primitive_norm(exponent, &target.lquant))
            .collect::<Vec<_>>();

        for shell in &xtb_basis.shells {
            let center = xtb_basis.x_bohr[shell.atom];
            for local_sao in 0..shell_ao_count(shell.shtyp) {
                let mut value = 0.0;
                for &(cartesian, transformation) in shell_sao_cart_coeffs(shell.shtyp, local_sao) {
                    let angular = shell_cart_lquant(shell.shtyp, cartesian);
                    let source_coefficients = scaled_shell_coefficients(shell, cartesian);
                    value += transformation
                        * overlap_ao_pair_no_norm(
                            &target.lquant,
                            &angular,
                            &target.exps,
                            &shell.zeta,
                            &target_coefficients,
                            &source_coefficients,
                            &target.center,
                            &center,
                        );
                }
                cross_overlap[(target_index, shell.aosh + local_sao)] = value;
            }
        }
    }

    let occupations = wavefunction
        .occ_alpha
        .iter()
        .zip(&wavefunction.occ_beta)
        .map(|(&alpha, &beta)| alpha + beta)
        .collect::<Vec<_>>();
    Ok(Gfn1RhfProjectionData {
        cross_overlap,
        coefficients: wavefunction.c_alpha,
        occupations,
    })
}
