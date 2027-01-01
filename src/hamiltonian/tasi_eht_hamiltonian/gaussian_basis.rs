//! The Gaussian integral engine: a rescaled STO-3G contraction per shell.
//!
//! This is the historical `gtasi` path. It reads the AO layout off
//! [`crate::molecule::Molecule::ao_data_flat`], which means it can only carry
//! shells the loaded Gaussian basis set provides -- see [`super::slater_basis`]
//! for why sulfur and chlorine `3d` are missing here.

use anyhow::{anyhow, bail, Result};
use ndarray::Array2;

use crate::integrals::multipole::multipole_ao_pair_mcmurchie;
use crate::integrals::overlap::overlap_ao_pair;
use crate::molecule::{AODataFlat, Molecule};

use super::hamiltonian_core::AoAtomAndIonization;
use super::params::{atom_type_label, TasiAtomParams, TasiEhtParams};
use super::sto3g_reference;

pub(crate) fn shell_key_for_ao(ao: &AODataFlat) -> String {
    format!("{}{}", ao.nshell, ao.orbital.to_ascii_lowercase())
}

/// Select the ionization potential `Iµ` used in Eq. (9) from Table 2.
///
/// Working equations:
/// - Eq. (9): `Hµµ = -Iµ`.
/// - Mapping rule used here:
///   - `nshell = 1, orbital = S` → `I1s`
///   - `nshell = 2, orbital = S` → `I2s`
///   - `nshell = 2, orbital = P` → `I2p`
pub(crate) fn ionization_potential_for_ao(ao: &AODataFlat, at: &TasiAtomParams) -> Result<f64> {
    let shell_key = shell_key_for_ao(ao);
    if let Some(shell) = at.shells.get(&shell_key) {
        return Ok(shell.ionization);
    }
    let orb = ao.orbital.as_str();
    match (ao.nshell, orb) {
        (1, "S") => Ok(at.i_1s),
        (2, "S") => Ok(at.i_2s),
        (2, "P") => Ok(at.i_2p),
        _ => bail!(
            "unsupported AO (nshell={}, orbital={}) for atom type {}",
            ao.nshell,
            ao.orbital,
            at.label
        ),
    }
}

/// Select the basis scaling factor `ζ` (Table 2) used to scale primitive exponents.
///
/// Working equations:
/// - The paper states the `ζ` factors "determine the size of the AOs".
/// - We apply them by scaling primitive Gaussian exponents as:
///   `α' = α · ζ^2`.
pub(crate) fn zeta_scale_for_ao(ao: &AODataFlat, at: &TasiAtomParams) -> Result<f64> {
    let shell_key = shell_key_for_ao(ao);
    if let Some(shell) = at.shells.get(&shell_key) {
        return Ok(shell.zeta);
    }
    let orb = ao.orbital.as_str();
    match (ao.nshell, orb) {
        (1, "S") => Ok(at.zeta_1s),
        (2, "S") => Ok(at.zeta_2s),
        (2, "P") => Ok(at.zeta_2p),
        _ => bail!(
            "unsupported AO (nshell={}, orbital={}) for atom type {}",
            ao.nshell,
            ao.orbital,
            at.label
        ),
    }
}

/// The contracted Gaussians TASI's Gaussian path uses, one per AO.
///
/// Each shell is built directly from its Slater exponent:
///
/// ```text
/// alpha = alpha(zeta = 1) * zeta^2        d = d(zeta = 1)
/// ```
///
/// which is exact, because an STO-nG basis *is* the unit-exponent fit scaled.
/// Nothing is taken from the loaded basis-set file except the AO layout, and no
/// per-element exponent table is involved; see [`sto3g_reference`].
///
/// # A correction
///
/// This previously multiplied the *tabulated* STO-3G exponents by `zeta^2`.
/// Those are already scaled to each element, so the exponents were scaled twice
/// and the model ran on a far more contracted basis than its parameters
/// describe — carbon's `1s` at `5.366 * 5.67 = 30.4` rather than `5.366`.
/// Tasi and Mizukami's published values (`H 1.324`, `C 5.366 / 1.820 / 1.600`)
/// are plainly absolute Slater exponents. Parameter sets fitted against the old
/// behaviour absorbed the error and need refitting.
pub(crate) fn tasi_contracted_gaussians(
    mol: &Molecule,
    params: &TasiEhtParams,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let nao = mol.ao_data_flat.len();
    let mut exponents: Vec<Vec<f64>> = Vec::with_capacity(nao);
    let mut coefficients: Vec<Vec<f64>> = Vec::with_capacity(nao);
    for ao in &mol.ao_data_flat {
        let atom = &mol.atom[ao.atomindex];
        let at_label = atom_type_label(&atom.element, params)?;
        let at = params
            .atoms
            .get(&at_label)
            .ok_or_else(|| anyhow!("missing ATOM parameters for `{at_label}`"))?;
        let zeta = zeta_scale_for_ao(ao, at)?;
        // Tasi and Mizukami call these "the scaling factors of the GTO basis
        // functions" (1998, p. 633). They multiply the *element's own* STO-3G
        // exponents, they are not absolute Slater exponents: a Gaussian
        // exponent scales as the square of the orbital exponent, hence zeta^2.
        //
        // Reading them as absolute exponents instead makes every AO far too
        // diffuse -- S(C2s,H1s) comes out 0.45 rather than 0.20 -- and the
        // generalized eigenproblem is then dominated by -eps*S, dragging
        // methane to -52.75 Eh against the paper's -40.41.
        let scaled: Vec<f64> = ao.exps.iter().map(|e| e * zeta * zeta).collect();
        // Scaling the exponents while keeping the tabulated contraction
        // coefficients denormalizes the contraction, so renormalize here. The
        // model assumes unit-normalized AOs: `H_mu mu = -I_mu` is an orbital
        // energy, not an energy per unit norm.
        let self_overlap = overlap_ao_pair(
            &ao.lquant,
            &ao.lquant,
            &scaled,
            &scaled,
            &ao.coeffs,
            &ao.coeffs,
            &ao.center,
            &ao.center,
        );
        if !(self_overlap > 0.0) {
            bail!("non-positive self-overlap {self_overlap:e} for an AO on `{at_label}`");
        }
        let norm = self_overlap.sqrt();
        exponents.push(scaled);
        coefficients.push(ao.coeffs.iter().map(|c| c / norm).collect());
    }
    Ok((exponents, coefficients))
}

/// Backwards-compatible accessor returning only the exponents.
pub(crate) fn scaled_exponents_for_tasi(mol: &Molecule, params: &TasiEhtParams) -> Result<Vec<Vec<f64>>> {
    Ok(tasi_contracted_gaussians(mol, params)?.0)
}

pub(crate) fn build_overlap_from_scaled_exps(mol: &Molecule, scaled_exps: &[Vec<f64>]) -> Result<Array2<f64>> {
    let nao = mol.ao_data_flat.len();
    if scaled_exps.len() != nao {
        bail!(
            "scaled exponent length mismatch: expected {nao}, got {}",
            scaled_exps.len()
        );
    }
    let mut s = Array2::<f64>::zeros((nao, nao));
    for i in 0..nao {
        for j in i..nao {
            let ao_i = &mol.ao_data_flat[i];
            let ao_j = &mol.ao_data_flat[j];
            let sij = overlap_ao_pair(
                &ao_i.lquant,
                &ao_j.lquant,
                &scaled_exps[i],
                &scaled_exps[j],
                &ao_i.coeffs,
                &ao_j.coeffs,
                &ao_i.center,
                &ao_j.center,
            );
            s[(i, j)] = sij;
            s[(j, i)] = sij;
        }
    }
    Ok(s)
}

pub(crate) fn build_scaled_overlap_matrix(mol: &mut Molecule, params: &TasiEhtParams) -> Result<Array2<f64>> {
    Ok(params.basis_kind.overlap(mol, params)?.matrix)
}

/// Per-AO `(atom index, ionization)` read off the Gaussian AO layout.
pub(crate) fn gaussian_ao_data(
    mol: &Molecule,
    params: &TasiEhtParams,
) -> Result<Vec<AoAtomAndIonization>> {
    let mut descriptors = Vec::with_capacity(mol.ao_data_flat.len());
    for ao in &mol.ao_data_flat {
        let atom = &mol.atom[ao.atomindex];
        let at_label = atom_type_label(&atom.element, params)?;
        let at = params
            .atoms
            .get(&at_label)
            .ok_or_else(|| anyhow!("missing ATOM parameters for `{at_label}`"))?;
        descriptors.push((ao.atomindex, ionization_potential_for_ao(ao, at)?));
    }
    Ok(descriptors)
}

/// Build Cartesian AO position-operator matrices in the same exponent-scaled
/// basis used by the TASI generalized eigenproblem.
///
/// These matrices must not be replaced by [`Molecule::build_dipole_matrices`]:
/// that generic builder uses the unscaled STO-3G exponents, whereas TASI
/// applies its fitted zeta factors before constructing both `S` and `H`.
pub(crate) fn tasi_scaled_dipole_matrices(
    mol: &mut Molecule,
    params: &TasiEhtParams,
) -> Result<[Array2<f64>; 3]> {
    params
        .basis_kind
        .dipole_matrices(mol, params, [0.0_f64; 3])
}

/// Cartesian AO dipole matrices over the rescaled STO-3G contraction.
pub(crate) fn gaussian_dipole_matrices(
    mol: &mut Molecule,
    params: &TasiEhtParams,
    origin: [f64; 3],
) -> Result<[Array2<f64>; 3]> {
    let scaled_exps = scaled_exponents_for_tasi(mol, params)?;
    let nao = mol.ao_data_flat.len();
    let mut dipoles = [
        Array2::<f64>::zeros((nao, nao)),
        Array2::<f64>::zeros((nao, nao)),
        Array2::<f64>::zeros((nao, nao)),
    ];
    let orders: [[isize; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for mu in 0..nao {
        for nu in mu..nao {
            let ao_mu = &mol.ao_data_flat[mu];
            let ao_nu = &mol.ao_data_flat[nu];
            for (axis, order) in orders.iter().enumerate() {
                let value = multipole_ao_pair_mcmurchie(
                    &ao_mu.lquant,
                    &ao_nu.lquant,
                    order,
                    &scaled_exps[mu],
                    &scaled_exps[nu],
                    &ao_mu.coeffs,
                    &ao_nu.coeffs,
                    &ao_mu.center,
                    &ao_nu.center,
                    &origin,
                );
                dipoles[axis][(mu, nu)] = value;
                dipoles[axis][(nu, mu)] = value;
            }
        }
    }
    Ok(dipoles)
}
