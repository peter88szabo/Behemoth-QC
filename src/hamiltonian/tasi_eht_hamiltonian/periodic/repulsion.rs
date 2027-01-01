//! The short-range repulsion summed over lattice images.
//!
//! Classical and `k`-independent: it depends only on nuclear positions, so it
//! is the same sum for the Gamma point and for full `k`-point sampling.

use anyhow::{Context, Result};

use super::matrices::is_origin;
use super::options::PeriodicTasiOptions;
use crate::hamiltonian::tasi_eht_hamiltonian::{atom_type_label, TasiEhtParams};
use crate::molecule::Molecule;
use crate::numeric::lattice::{lattice_images, supercell_range};

/// Short-range repulsion summed over lattice images.
///
/// Each pair is counted once: the origin image takes `A < B` as in the
/// molecular case, and every other image takes all ordered pairs but with a
/// factor of one half, because image `+R` and image `-R` both appear in the
/// list and describe the same interaction.
pub fn periodic_repulsion_energy(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
) -> Result<f64> {
    let count = mol.atom.len();
    let range = supercell_range(&options.lattice, options.repulsion_cutoff)?;
    let images = lattice_images(&options.lattice, range);

    let mut labels = Vec::with_capacity(count);
    for atom in &mol.atom {
        labels.push(atom_type_label(&atom.element, params)?);
    }

    let mut energy = 0.0;
    for translation in &images {
        let origin_image = is_origin(translation);
        for a in 0..count {
            let parameters_a = params
                .atoms
                .get(&labels[a])
                .with_context(|| format!("missing ATOM parameters for `{}`", labels[a]))?;
            for b in 0..count {
                if origin_image && b <= a {
                    continue;
                }
                let parameters_b = params
                    .atoms
                    .get(&labels[b])
                    .with_context(|| format!("missing ATOM parameters for `{}`", labels[b]))?;
                let displacement = [
                    mol.atom[b].coord[0] + translation[0] - mol.atom[a].coord[0],
                    mol.atom[b].coord[1] + translation[1] - mol.atom[a].coord[1],
                    mol.atom[b].coord[2] + translation[2] - mol.atom[a].coord[2],
                ];
                let separation = (displacement[0].powi(2)
                    + displacement[1].powi(2)
                    + displacement[2].powi(2))
                .sqrt();
                if separation < 1.0e-12 || separation > options.repulsion_cutoff {
                    continue;
                }
                let charge_product =
                    mol.atom[a].nproton as f64 * mol.atom[b].nproton as f64;
                let exponent = -(parameters_a.delta + parameters_b.delta)
                    * separation.powf(parameters_a.phi + parameters_b.phi);
                // Non-origin images double-count, since -R is also in the list.
                let weight = if origin_image { 1.0 } else { 0.5 };
                energy += weight * (charge_product / separation) * exponent.exp();
            }
        }
    }
    Ok(energy)
}

/// Gradient of [`periodic_repulsion_energy`], accumulated into `gradient`.
///
/// The image enumeration and the per-image weights are identical to the energy
/// above, deliberately: a repulsion gradient that visits a different set of
/// pairs than the energy it differentiates is the failure mode this mirroring
/// exists to prevent.
///
/// A pair of an atom with its own image contributes nothing, because the two
/// halves land on the same atom with opposite signs. That is left to cancel
/// rather than special-cased, so the enumeration stays literally the same.
///
/// Working equation, for `E_AB = (Z_A Z_B / R) exp(-(d_A + d_B) R^(p_A + p_B))`:
///
/// ```text
/// dE_AB/dR = -E_AB (1/R + (d_A + d_B)(p_A + p_B) R^(p_A + p_B - 1))
/// ```
pub(super) fn periodic_repulsion_gradient(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    gradient: &mut [f64],
    virial: &mut [[f64; 3]; 3],
) -> Result<()> {
    let count = mol.atom.len();
    if gradient.len() != 3 * count {
        anyhow::bail!(
            "gradient buffer has {} entries, expected {}",
            gradient.len(),
            3 * count
        );
    }
    let range = supercell_range(&options.lattice, options.repulsion_cutoff)?;
    let images = lattice_images(&options.lattice, range);

    let mut labels = Vec::with_capacity(count);
    for atom in &mol.atom {
        labels.push(atom_type_label(&atom.element, params)?);
    }

    for translation in &images {
        let origin_image = is_origin(translation);
        for a in 0..count {
            let parameters_a = params
                .atoms
                .get(&labels[a])
                .with_context(|| format!("missing ATOM parameters for `{}`", labels[a]))?;
            for b in 0..count {
                if origin_image && b <= a {
                    continue;
                }
                let parameters_b = params
                    .atoms
                    .get(&labels[b])
                    .with_context(|| format!("missing ATOM parameters for `{}`", labels[b]))?;
                let displacement = [
                    mol.atom[b].coord[0] + translation[0] - mol.atom[a].coord[0],
                    mol.atom[b].coord[1] + translation[1] - mol.atom[a].coord[1],
                    mol.atom[b].coord[2] + translation[2] - mol.atom[a].coord[2],
                ];
                let separation = (displacement[0].powi(2)
                    + displacement[1].powi(2)
                    + displacement[2].powi(2))
                .sqrt();
                if separation < 1.0e-12 || separation > options.repulsion_cutoff {
                    continue;
                }
                let charge_product = mol.atom[a].nproton as f64 * mol.atom[b].nproton as f64;
                let decay = parameters_a.delta + parameters_b.delta;
                let power = parameters_a.phi + parameters_b.phi;
                let pair_energy =
                    (charge_product / separation) * (-decay * separation.powf(power)).exp();
                let weight = if origin_image { 1.0 } else { 0.5 };
                let radial = -weight
                    * pair_energy
                    * (1.0 / separation + decay * power * separation.powf(power - 1.0));

                for k in 0..3 {
                    // dR/dR_a points from the image towards atom a.
                    let direction = -displacement[k] / separation;
                    gradient[3 * a + k] += radial * direction;
                    gradient[3 * b + k] -= radial * direction;
                    // dE/dd for this pair is the force on the ket end.
                    let along_displacement = -radial * direction;
                    for axis in 0..3 {
                        virial[k][axis] += along_displacement * displacement[axis];
                    }
                }
            }
        }
    }
    Ok(())
}
