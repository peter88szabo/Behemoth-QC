//! `S(k)` and `H(k)`: the Bloch sums over lattice images.
//!
//! ```text
//! S_mu nu(k) = sum_R exp(i k.R) S_mu nu(0, R)
//! ```
//!
//! and likewise for `H`, with the Wolfsberg-Helmholtz factor evaluated at each
//! image's own separation as always.
//!
//! # Why every `k` is accumulated in one pass
//!
//! The expensive part is the two-centre integral, not the phase factor. A loop
//! that rebuilt the real-space blocks for each `k` would repeat that work once
//! per `k`; a version that cached every image's block would need
//! `n_images * n_ao^2` storage, which for a few hundred images and a few
//! hundred orbitals runs to hundreds of megabytes.
//!
//! Accumulating all `k` inside a single pass over images costs
//! `n_k * n_ao^2` instead and evaluates each integral exactly once. For the
//! meshes that are useful here, `n_k` is far smaller than `n_images`.

use anyhow::Result;
use ndarray::Array2;

use super::kpoints::KPointMesh;
use super::matrices::{group_shells, visit_image_pairs};
use super::options::PeriodicTasiOptions;
use crate::hamiltonian::tasi_eht_hamiltonian::slater_basis::{build_slater_basis, TasiSlaterAo};
use crate::hamiltonian::tasi_eht_hamiltonian::TasiEhtParams;
use crate::integrals::slater_ao::rotation::{two_centre_block, TwoCentreOperator};
use crate::molecule::Molecule;
use crate::numeric::complex_linalg::Complex;

/// The Bloch matrices at every point of a mesh.
pub struct BlochMatrices {
    /// `S(k)` per `k`, in mesh order.
    pub overlap: Vec<Array2<Complex>>,
    /// `H(k)` per `k`, in mesh order.
    pub hamiltonian: Vec<Array2<Complex>>,
    /// The AO list of the origin cell.
    pub orbitals: Vec<TasiSlaterAo>,
    /// How many lattice images entered the sums.
    pub image_count: usize,
}

/// Build `S(k)` and `H(k)` for every point of `mesh`.
pub fn bloch_matrices(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    mesh: &KPointMesh,
) -> Result<BlochMatrices> {
    let orbitals = build_slater_basis(mol, params)?;
    let count = orbitals.len();
    let groups = group_shells(&orbitals);
    let points = mesh.points.len();

    let mut overlap = vec![Array2::<Complex>::zeros((count, count)); points];
    let mut hamiltonian = vec![Array2::<Complex>::zeros((count, count)); points];

    // On-site energies belong to the origin cell, whose phase is one at every k.
    for matrix in hamiltonian.iter_mut() {
        for (index, orbital) in orbitals.iter().enumerate() {
            matrix[(index, index)] = Complex::new(-orbital.ionization, 0.0);
        }
    }

    let mut phases = vec![Complex::new(0.0, 0.0); points];
    let image_count = visit_image_pairs(mol, params, options, &groups, |pair| {
        let block = two_centre_block(&pair.left.shell, &pair.shifted, TwoCentreOperator::Overlap);

        // exp(i k.R), once per k for this image, reused by every shell pair
        // below. Recomputing it inside the orbital loops would dominate.
        for (index, point) in mesh.points.iter().enumerate() {
            let phase = point.cartesian[0] * pair.translation[0]
                + point.cartesian[1] * pair.translation[1]
                + point.cartesian[2] * pair.translation[2];
            phases[index] = Complex::new(phase.cos(), phase.sin());
        }

        for (left_component, &row) in pair.left.ao_of_component.iter().enumerate() {
            for (right_component, &column) in pair.right.ao_of_component.iter().enumerate() {
                let value = block[left_component][right_component];
                if value == 0.0 && pair.coupling == 0.0 {
                    continue;
                }
                let on_site = -orbitals[row].ionization - orbitals[column].ionization;
                let coupled = 0.5 * pair.coupling * on_site * value;
                for index in 0..points {
                    overlap[index][(row, column)] += phases[index] * value;
                    if pair.contributes_to_hamiltonian(row, column) {
                        hamiltonian[index][(row, column)] += phases[index] * coupled;
                    }
                }
            }
        }
        Ok(())
    })?;

    Ok(BlochMatrices {
        overlap,
        hamiltonian,
        orbitals,
        image_count,
    })
}
