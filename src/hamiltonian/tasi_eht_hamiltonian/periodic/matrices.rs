//! `S(Gamma)` and `H(Gamma)`, accumulated over lattice images.
//!
//! Both matrices are built in the same image loop because the
//! Wolfsberg-Helmholtz factor `K_AB(R)` depends on the per-image separation,
//! so `H` cannot be recovered from a finished `S(Gamma)`.

use anyhow::{Context, Result};
use ndarray::Array2;

use super::options::PeriodicTasiOptions;
use crate::hamiltonian::tasi_eht_hamiltonian::slater_basis::{build_slater_basis, TasiSlaterAo};
use crate::hamiltonian::tasi_eht_hamiltonian::{atom_type_label, bond_key, TasiEhtParams};
use crate::integrals::slater_ao::rotation::{two_centre_block, SlaterShell, TwoCentreOperator};
use crate::molecule::Molecule;
use crate::numeric::lattice::{lattice_images, supercell_range};

/// Whether a translation is the origin cell.
#[inline]
pub(super) fn is_origin(translation: &[f64; 3]) -> bool {
    translation.iter().all(|value| value.abs() < 1.0e-12)
}

/// Groups the AO list into shells, mirroring `slater_basis`.
pub(super) struct PeriodicShell {
    pub(super) shell: SlaterShell,
    /// AO index per block component, ordered `m = -l ..= l`.
    pub(super) ao_of_component: Vec<usize>,
    pub(super) atom_index: usize,
}

pub(super) fn group_shells(orbitals: &[TasiSlaterAo]) -> Vec<PeriodicShell> {
    let mut groups = Vec::new();
    let mut index = 0usize;
    while index < orbitals.len() {
        let head = &orbitals[index];
        let count = (2 * head.l + 1) as usize;
        let mut ao_of_component = vec![usize::MAX; count];
        for offset in 0..count {
            let orbital = &orbitals[index + offset];
            ao_of_component[(orbital.m + orbital.l) as usize] = index + offset;
        }
        groups.push(PeriodicShell {
            shell: SlaterShell {
                n: head.n,
                l: head.l,
                zeta: head.zeta,
                position: head.center,
            },
            ao_of_component,
            atom_index: head.atom_index,
        });
        index += count;
    }
    groups
}

/// The Gamma-point overlap and Hamiltonian, lattice-summed.
pub struct GammaPointMatrices {
    /// `S(Gamma) = sum_R S(0, R)`.
    pub overlap: Array2<f64>,
    /// `H(Gamma)`, accumulated image by image because `K_AB` depends on the
    /// per-image separation.
    pub hamiltonian: Array2<f64>,
    /// The AO list of the origin cell.
    pub orbitals: Vec<TasiSlaterAo>,
    /// How many lattice images contributed.
    pub image_count: usize,
}

/// Builds `S(Gamma)` and `H(Gamma)` by summing over lattice images.
///
/// The origin-cell block is included once; every other image contributes its
/// full block. Diagonal Hamiltonian elements `-I_mu` are added only from the
/// origin image, since an orbital has one on-site energy however many images
/// surround it.
/// One shell-pair block at one lattice image, as the visitor sees it.
pub(super) struct ImagePair<'a> {
    /// The lattice vector that carries the ket shell out of the origin cell.
    pub translation: &'a [f64; 3],
    /// Whether that vector is zero.
    pub origin_image: bool,
    pub left: &'a PeriodicShell,
    pub right: &'a PeriodicShell,
    /// The ket shell, already shifted into the image cell.
    pub shifted: SlaterShell,
    /// `r_ket_image - r_bra`.
    pub displacement: [f64; 3],
    pub separation: f64,
    /// `K_AB` at *this image's* separation. At zero separation it equals the atomic kappa.
    pub coupling: f64,
}

impl ImagePair<'_> {
    /// An orbital interacts with its translated copies, even when the AO
    /// indices coincide. The origin-cell diagonal has already been filled.
    pub(super) fn contributes_to_hamiltonian(&self, row: usize, column: usize) -> bool {
        self.coupling != 0.0 && !(self.origin_image && row == column)
    }
}

/// Walk every shell pair of every lattice image inside the overlap cutoff.
///
/// The Gamma matrices, the Bloch matrices and the gradient all need exactly
/// this enumeration, and they must agree on it: a gradient that visits a
/// different set of pairs than the energy it differentiates is wrong in a way
/// finite differences catch only if the disagreement happens to matter at the
/// test geometry. Writing it once removes the possibility.
///
/// Returns the number of lattice images considered.
pub(super) fn visit_image_pairs<F>(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    groups: &[PeriodicShell],
    mut visit: F,
) -> Result<usize>
where
    F: FnMut(&ImagePair) -> Result<()>,
{
    let range = supercell_range(&options.lattice, options.overlap_cutoff)?;
    let images = lattice_images(&options.lattice, range);

    for translation in &images {
        let origin_image = is_origin(translation);
        for left in groups {
            for right in groups {
                // Shift the ket shell into the image cell.
                let shifted = SlaterShell {
                    position: [
                        right.shell.position[0] + translation[0],
                        right.shell.position[1] + translation[1],
                        right.shell.position[2] + translation[2],
                    ],
                    ..right.shell
                };
                let displacement = [
                    shifted.position[0] - left.shell.position[0],
                    shifted.position[1] - left.shell.position[1],
                    shifted.position[2] - left.shell.position[2],
                ];
                let separation = (displacement[0].powi(2)
                    + displacement[1].powi(2)
                    + displacement[2].powi(2))
                .sqrt();
                if separation > options.overlap_cutoff {
                    continue;
                }

                // Same-centre pairs are *not* special-cased. The kernel handles
                // zero separation, and it has to: two shells on one atom have a
                // genuine non-zero overlap, because Slater orbitals of different
                // principal quantum number and exponent are not orthogonal.
                // Substituting an identity block here would both discard that
                // overlap and, since the branch runs once per shell *pair*, add
                // 1 to each diagonal element once per shell on the atom.
                // Molecular TASI also couples distinct shells of one atom.
                // For example 1s and 2s Slater orbitals overlap. Only the
                // actual on-site diagonal (row = column, T = 0) is -I.
                let coupling = wolfsberg_helmholtz(
                    mol, params, left.atom_index, right.atom_index, separation,
                )?;

                visit(&ImagePair {
                    translation,
                    origin_image,
                    left,
                    right,
                    shifted,
                    displacement,
                    separation,
                    coupling,
                })?;
            }
        }
    }
    Ok(images.len())
}

pub fn gamma_point_matrices(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
) -> Result<GammaPointMatrices> {
    let orbitals = build_slater_basis(mol, params)?;
    let count = orbitals.len();
    let groups = group_shells(&orbitals);

    let mut overlap = Array2::<f64>::zeros((count, count));
    let mut hamiltonian = Array2::<f64>::zeros((count, count));

    // On-site energies, from the origin cell only.
    for (index, orbital) in orbitals.iter().enumerate() {
        hamiltonian[(index, index)] = -orbital.ionization;
    }

    // At k = 0 every Bloch phase is one, so the lattice sum is a plain sum.
    let image_count = visit_image_pairs(mol, params, options, &groups, |pair| {
        let block = two_centre_block(&pair.left.shell, &pair.shifted, TwoCentreOperator::Overlap);
        for (left_component, &row) in pair.left.ao_of_component.iter().enumerate() {
            for (right_component, &column) in pair.right.ao_of_component.iter().enumerate() {
                let value = block[left_component][right_component];
                overlap[(row, column)] += value;
                if pair.contributes_to_hamiltonian(row, column) {
                    let on_site = -orbitals[row].ionization - orbitals[column].ionization;
                    hamiltonian[(row, column)] += 0.5 * pair.coupling * on_site * value;
                }
            }
        }
        Ok(())
    })?;

    Ok(GammaPointMatrices {
        overlap,
        hamiltonian,
        orbitals,
        image_count,
    })
}

/// `K_AB(R) = kappa exp(-r R^beta)` for one atom pair at one separation.
pub(super) fn wolfsberg_helmholtz(
    mol: &Molecule,
    params: &TasiEhtParams,
    atom_a: usize,
    atom_b: usize,
    separation: f64,
) -> Result<f64> {
    let label_a = atom_type_label(&mol.atom[atom_a].element, params)?;
    let label_b = atom_type_label(&mol.atom[atom_b].element, params)?;
    let bond = params
        .bonds
        .get(&bond_key(&label_a, &label_b))
        .with_context(|| format!("missing BOND parameters for `{label_a}`-`{label_b}`"))?;
    Ok(bond.kappa * (-bond.r * separation.powf(bond.beta)).exp())
}
