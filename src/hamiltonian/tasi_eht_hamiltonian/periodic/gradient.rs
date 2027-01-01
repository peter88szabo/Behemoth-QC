//! The analytic nuclear gradient of the periodic energy.
//!
//! # The real-space density is what makes this the molecular loop again
//!
//! The energy is a sum over `k` of `tr[H(k) P(k)]`, but `H(k)` is itself a
//! phase sum over images, so the two sums can be exchanged:
//!
//! ```text
//! E = sum_k w_k sum_mu nu H_mu nu(k) P_nu mu(k)
//!   = sum_R sum_mu nu H_mu nu(0, R) D_mu nu(R),
//!
//! D_mu nu(R) = sum_k w_k exp(i k.R) conj(P_mu nu(k))
//! ```
//!
//! `D(R)` is the real-space density matrix. It is real whenever the mesh is
//! closed under `k -> -k`, which every mesh built here is. So the gradient is
//! the *same* image loop as the Gamma-point one, with the single density `P`
//! replaced by a per-image `D(R)`; at Gamma, where the only phase is one,
//! `D(R) = P` for every image and the two coincide. That equality is not a
//! coincidence to be checked numerically -- it is why the Gamma code was
//! correct, and why this generalization does not need a second derivation.
//!
//! # What changes relative to the molecular gradient
//!
//! Structurally, nothing beyond `D(R)`. Three details follow from the sum
//! being over images:
//!
//! 1. `K_AB(R)` is evaluated at *this image's* separation.
//! 2. The force from an image of atom `B` accumulates onto atom `B` of the
//!    origin cell, because every image of an atom moves with it.
//! 3. A pair of an atom with its own image contributes nothing. That is left
//!    to cancel rather than special-cased, because the separation across a
//!    lattice vector is fixed by the cell and not by where the atom sits.
//!
//! # Counting
//!
//! [`super::matrices::visit_image_pairs`] yields *all ordered* shell pairs, so
//! this module carries the factor of `1/2` from
//! `H = (1/2) K (h_mu + h_nu) S` explicitly. The molecular driver instead
//! visits `A < B` only and folds the transpose in by doubling; the two agree,
//! and the isolating-cell test checks that they do.
//!
//! # What is differentiated
//!
//! With smearing on, the energy is the free energy `E - T S`. The occupations
//! are stationary with respect to it, so `d(-TS)/dR` contributes nothing
//! beyond the band term. That is why the free energy, and not `E` alone, is
//! the quantity whose derivative is the force.

use anyhow::{bail, Result};
use ndarray::Array2;

use super::dispersion::periodic_dispersion;
use super::dispersion_response::dispersion_response;
use super::energy::{periodic_tasi_energy, KPointBands, PeriodicTasiResult};
use super::matrices::{group_shells, visit_image_pairs};
use super::options::PeriodicTasiOptions;
use super::repulsion::periodic_repulsion_gradient;
use crate::hamiltonian::tasi_eht_hamiltonian::params::{atom_type_label, bond_key};
use crate::hamiltonian::tasi_eht_hamiltonian::TasiEhtParams;
use crate::integrals::slater_ao::block_gradient::two_centre_block_gradient;
use crate::integrals::slater_ao::rotation::{two_centre_block, TwoCentreOperator};
use crate::molecule::Molecule;
use crate::numeric::complex_linalg::Complex;

/// A periodic TASI energy together with its nuclear gradient.
#[derive(Debug, Clone)]
pub struct PeriodicTasiGradient {
    /// The single point the gradient belongs to.
    pub energy: PeriodicTasiResult,
    /// `dE/dR` in hartree per bohr, three entries per atom of the origin cell.
    pub gradient: Vec<f64>,
    /// `dE/d(strain)`, hartree. See [`super::stress`].
    pub virial: [[f64; 3]; 3],
}

/// `P(k)` and `W(k)` at one sampled point.
struct DensityAtK {
    density: Array2<Complex>,
    weighted: Array2<Complex>,
    weight: f64,
    wavevector: [f64; 3],
}

/// Build `P(k)` and `W(k)` from the bands.
///
/// `P_mu nu(k) = sum_i n_i C_mu i conj(C_nu i)` and the same with `eps_i` in
/// the sum for `W`. Bands with no electrons in them are skipped, which for a
/// minimal basis on an insulator is most of them.
fn densities_at_k(bands: &[KPointBands]) -> Vec<DensityAtK> {
    bands
        .iter()
        .map(|at_k| {
            let (nao, nband) = at_k.coefficients.dim();
            let mut density = Array2::<Complex>::zeros((nao, nao));
            let mut weighted = Array2::<Complex>::zeros((nao, nao));
            for band in 0..nband {
                let occupation = at_k.occupations[band];
                if occupation.abs() < 1.0e-14 {
                    continue;
                }
                let scaled_energy = occupation * at_k.energies[band];
                for mu in 0..nao {
                    let left = at_k.coefficients[(mu, band)];
                    if left == Complex::new(0.0, 0.0) {
                        continue;
                    }
                    for nu in 0..nao {
                        let product = left * at_k.coefficients[(nu, band)].conj();
                        density[(mu, nu)] += product * occupation;
                        weighted[(mu, nu)] += product * scaled_energy;
                    }
                }
            }
            DensityAtK {
                density,
                weighted,
                weight: at_k.point.weight,
                wavevector: at_k.point.cartesian,
            }
        })
        .collect()
}

/// Back-transform to the real-space matrices for one lattice vector.
///
/// `D(R) = sum_k w_k exp(i k.R) conj(P(k))`, taking the real part. The
/// imaginary part cancels for a mesh closed under `k -> -k`; discarding it is
/// what makes the result a real force rather than a complex number that would
/// then have to be interpreted.
fn real_space_matrices(
    per_k: &[DensityAtK],
    translation: &[f64; 3],
    density: &mut Array2<f64>,
    weighted: &mut Array2<f64>,
) {
    density.fill(0.0);
    weighted.fill(0.0);
    for at_k in per_k {
        let angle = at_k.wavevector[0] * translation[0]
            + at_k.wavevector[1] * translation[1]
            + at_k.wavevector[2] * translation[2];
        let phase = Complex::new(angle.cos(), angle.sin());
        for ((mu, nu), value) in at_k.density.indexed_iter() {
            density[(mu, nu)] += at_k.weight * (phase * value.conj()).re;
        }
        for ((mu, nu), value) in at_k.weighted.indexed_iter() {
            weighted[(mu, nu)] += at_k.weight * (phase * value.conj()).re;
        }
    }
}

/// Periodic TASI energy and analytic gradient.
///
/// The gradient is with respect to the atomic positions of the origin cell, at
/// fixed lattice vectors. The stress -- the derivative with respect to the
/// cell -- is [`super::stress`].
pub fn periodic_tasi_gradient(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    tol: f64,
) -> Result<PeriodicTasiGradient> {
    let energy = periodic_tasi_energy(mol, params, options, tol)?;
    let dispersion = periodic_dispersion(mol, params, options, &energy.populations)?;
    let mut per_k = densities_at_k(&energy.bands);

    // Fold the dispersion response into P and W, so the ordinary gradient loop
    // below produces it without knowing dispersion exists.
    if let Some(dispersion) = dispersion.as_ref() {
        let ao_to_atom: Vec<usize> = energy
            .orbitals
            .iter()
            .map(|orbital| orbital.atom_index)
            .collect();
        let response = dispersion_response(
            &energy.bands,
            &ao_to_atom,
            &dispersion.population_derivative,
        );
        for (at_k, extra) in per_k.iter_mut().zip(response) {
            at_k.density = &at_k.density + &extra.density;
            at_k.weighted = &at_k.weighted - &extra.weighted;
        }
    }
    let gamma_only = energy.mesh.is_gamma_only();

    let atoms = mol.atom.len();
    let count = energy.orbitals.len();
    let mut gradient = vec![0.0f64; 3 * atoms];
    // Every term of this energy depends on positions only through pair
    // displacement vectors, so the strain derivative is the sum of
    // (dE/dd) outer d over exactly the same pairs -- no second enumeration,
    // and no second chance for the two to disagree.
    let mut virial = [[0.0f64; 3]; 3];

    // Bond parameters per atom pair, resolved once rather than per image.
    let mut labels = Vec::with_capacity(atoms);
    for atom in &mol.atom {
        labels.push(atom_type_label(&atom.element, params)?);
    }
    let mut decay = Array2::<f64>::zeros((atoms, atoms));
    let mut exponent = Array2::<f64>::zeros((atoms, atoms));
    for a in 0..atoms {
        for b in 0..atoms {
            let Some(bond) = params.bonds.get(&bond_key(&labels[a], &labels[b])) else {
                bail!("missing BOND parameters for `{}`-`{}`", labels[a], labels[b]);
            };
            decay[(a, b)] = bond.r;
            exponent[(a, b)] = bond.beta;
        }
    }

    let groups = group_shells(&energy.orbitals);
    let mut density = Array2::<f64>::zeros((count, count));
    let mut weighted = Array2::<f64>::zeros((count, count));
    // The visitor walks images in its outer loop, so the back-transform is
    // recomputed only when the lattice vector actually changes.
    let mut current: Option<[f64; 3]> = None;
    if gamma_only {
        real_space_matrices(&per_k, &[0.0; 3], &mut density, &mut weighted);
    }

    visit_image_pairs(mol, params, options, &groups, |pair| {
        if !gamma_only && current != Some(*pair.translation) {
            real_space_matrices(&per_k, pair.translation, &mut density, &mut weighted);
            current = Some(*pair.translation);
        }

        // Two shells at the same point move together, so every block
        // derivative vanishes and the kernel would be asked for a direction
        // that does not exist.
        if pair.separation < 1.0e-12 {
            return Ok(());
        }
        // Same atom, same cell: no coupling, and the derivative is zero above.
        if pair.origin_image && pair.left.atom_index == pair.right.atom_index {
            return Ok(());
        }

        let a = pair.left.atom_index;
        let b = pair.right.atom_index;
        let values = two_centre_block(&pair.left.shell, &pair.shifted, TwoCentreOperator::Overlap);
        // Derivative with respect to the *ket* centre. Moving the image means
        // moving the origin-cell atom it is an image of.
        let derivative =
            two_centre_block_gradient(&pair.left.shell, &pair.shifted, TwoCentreOperator::Overlap);

        // dR/dR_a, the unit vector from the ket image towards the bra.
        let direction = [
            -pair.displacement[0] / pair.separation,
            -pair.displacement[1] / pair.separation,
            -pair.displacement[2] / pair.separation,
        ];
        // K = kappa exp(-r R^beta)  =>  dK/dR = -K r beta R^(beta - 1).
        let beta = exponent[(a, b)];
        let coupling_derivative =
            -pair.coupling * decay[(a, b)] * beta * pair.separation.powf(beta - 1.0);

        for (left_component, &row) in pair.left.ao_of_component.iter().enumerate() {
            for (right_component, &column) in pair.right.ao_of_component.iter().enumerate() {
                let overlap = values[left_component][right_component];
                let population = density[(row, column)];
                let on_site =
                    -energy.orbitals[row].ionization - energy.orbitals[column].ionization;

                // One ordered entry, so the 1/2 from H is explicit.
                let overlap_coefficient =
                    0.5 * pair.coupling * on_site * population - weighted[(row, column)];
                let distance_coefficient =
                    0.5 * coupling_derivative * on_site * population * overlap;

                for k in 0..3 {
                    let ket = derivative[k][left_component][right_component];
                    // The bra derivative is the exact negative: the integral
                    // depends on the two centres only through their
                    // displacement.
                    let along_displacement =
                        overlap_coefficient * ket - distance_coefficient * direction[k];
                    gradient[3 * a + k] -= along_displacement;
                    gradient[3 * b + k] += along_displacement;
                    for axis in 0..3 {
                        virial[k][axis] += along_displacement * pair.displacement[axis];
                    }
                }
            }
        }
        Ok(())
    })?;

    periodic_repulsion_gradient(mol, params, options, &mut gradient, &mut virial)?;

    // The direct dispersion force and strain derivative. Its response through
    // the density is already in P and W above.
    if let Some(dispersion) = dispersion {
        for (target, value) in gradient.iter_mut().zip(&dispersion.gradient) {
            *target += value;
        }
        for row in 0..3 {
            for column in 0..3 {
                virial[row][column] += dispersion.virial[row][column];
            }
        }
    }

    Ok(PeriodicTasiGradient {
        energy,
        gradient,
        virial,
    })
}
