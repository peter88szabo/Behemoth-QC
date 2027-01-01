//! The SEOEM Hamiltonian, independent of how the basis was built.
//!
//! `H_mu mu = -I_mu` and `H_mu nu = (1/2) K_AB(R) (H_mu mu + H_nu nu) S_mu nu`.
//! Both integral engines feed the same assembly here; the only thing they
//! supply is `S` and the per-AO `(atom, ionization)` list.

use anyhow::{anyhow, bail, Result};
use ndarray::Array2;

use crate::molecule::Molecule;

use super::gaussian_basis::ionization_potential_for_ao;
use super::geometry::dist_bohr;
use super::params::{atom_type_label, bond_key, TasiEhtParams};

/// Per-AO data the SEOEM Hamiltonian needs: which atom the orbital sits on, and
/// its shell ionization potential in hartree.
///
/// Both basis paths reduce to this, which is why the Hamiltonian itself is
/// shared: the Gaussian path reads it off `ao_data_flat`, the Slater path off
/// its own AO list, and nothing below here cares which.
pub(crate) type AoAtomAndIonization = (usize, f64);

/// Gaussian-path wrapper: reads the per-AO data from `ao_data_flat`.
pub(crate) fn build_tasi_seoem_hamiltonian(
    mol: &Molecule,
    s: &Array2<f64>,
    params: &TasiEhtParams,
) -> Result<Array2<f64>> {
    let mut descriptors: Vec<AoAtomAndIonization> = Vec::with_capacity(mol.ao_data_flat.len());
    for ao in &mol.ao_data_flat {
        let atom = &mol.atom[ao.atomindex];
        let at_label = atom_type_label(&atom.element, params)?;
        let at = params
            .atoms
            .get(&at_label)
            .ok_or_else(|| anyhow!("missing ATOM parameters for `{at_label}`"))?;
        descriptors.push((ao.atomindex, ionization_potential_for_ao(ao, at)?));
    }
    build_tasi_seoem_hamiltonian_core(mol, s, params, &descriptors)
}

/// The SEOEM Hamiltonian, independent of how the basis was built.
///
/// Working equations are unchanged: `Hµµ = -Iµ` and, for orbitals on different
/// atoms, `Hµν = (1/2) K_AB(R_AB) (Hµµ + Hνν) Sµν`.
pub(crate) fn build_tasi_seoem_hamiltonian_core(
    mol: &Molecule,
    s: &Array2<f64>,
    params: &TasiEhtParams,
    descriptors: &[AoAtomAndIonization],
) -> Result<Array2<f64>> {
    let nao = descriptors.len();
    if s.dim() != (nao, nao) {
        bail!(
            "overlap matrix shape mismatch: expected {nao}x{nao}, got {:?}",
            s.dim()
        );
    }

    // Diagonal terms.
    let mut h_diag = vec![0.0f64; nao];
    for (mu, (_, ionization)) in descriptors.iter().enumerate() {
        h_diag[mu] = -ionization;
    }

    // Precompute pairwise K_AB(RAB) parameters per atom pair.
    let nat = mol.atom.len();
    let mut k_ab = Array2::<f64>::zeros((nat, nat));
    for a in 0..nat {
        // `b == a` is included: TASI is an all-electron model, so an atom
        // carries two shells of the same angular momentum (carbon 1s and 2s)
        // whose mutual overlap is not zero. yaehmop applies the
        // Wolfsberg-Helmholtz formula to *every* orbital pair
        // (`R_hamil.c`: `for(i..) for(j<i)`), and xtb only skips same-atom
        // pairs because its valence basis makes them zero by symmetry.
        // Keeping the overlap in `S` while forcing `H = 0` there is the one
        // combination none of the reference codes use, and it leaves a
        // spurious `-eps*S` coupling behind.
        for b in a..nat {
            let la = atom_type_label(&mol.atom[a].element, params)?;
            let lb = atom_type_label(&mol.atom[b].element, params)?;
            let bp = params
                .bonds
                .get(&bond_key(&la, &lb))
                .ok_or_else(|| anyhow!("missing BOND parameters for `{la}`-`{lb}`"))?;
            let rab = dist_bohr(mol.atom[a].coord, mol.atom[b].coord);
            let k = bp.kappa * (-bp.r * rab.powf(bp.beta)).exp();
            k_ab[(a, b)] = k;
            k_ab[(b, a)] = k;
        }
    }

    // Full matrix.
    let mut h = Array2::<f64>::zeros((nao, nao));
    for mu in 0..nao {
        h[(mu, mu)] = h_diag[mu];
    }
    for mu in 0..nao {
        for nu in (mu + 1)..nao {
            let a = descriptors[mu].0;
            let b = descriptors[nu].0;
            let hmunu = 0.5 * k_ab[(a, b)] * (h_diag[mu] + h_diag[nu]) * s[(mu, nu)];
            h[(mu, nu)] = hmunu;
            h[(nu, mu)] = hmunu;
        }
    }

    Ok(h)
}
