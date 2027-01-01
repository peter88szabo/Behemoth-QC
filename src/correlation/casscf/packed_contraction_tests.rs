//! The batched contraction against the definition it replaces.
//!
//! [`super::packed_contraction::coulomb_batch`] and the rewritten
//! `general_active_integrals` are pure optimisations: they must reproduce the
//! straightforward quadruple loop to the last bit that floating-point
//! reassociation allows, on real integrals rather than a toy tensor. A
//! hand-built tensor would not exercise the packed triangular layout, which is
//! where the scatter in the sweep can go wrong.

use anyhow::Result;
use ndarray::{Array2, Array4};

use super::generalised_fock::general_active_integrals;
use super::packed_contraction::coulomb_batch;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions, RhfResult};
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;

fn water() -> Result<RhfResult> {
    let mut molecule = Molecule::new(
        "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            ..RhfOptions::default()
        },
    )
}

/// `J_{mu nu} = sum_{kappa lambda} (mu nu | kappa lambda) D_{kappa lambda}`,
/// written out.
fn reference_coulomb(density: &Array2<f64>, eris: &PackedAoEri) -> Array2<f64> {
    let n = eris.number_of_aos();
    let mut coulomb = Array2::<f64>::zeros((n, n));
    for mu in 0..n {
        for nu in 0..n {
            let mut value = 0.0;
            for kappa in 0..n {
                for lambda in 0..n {
                    value += eris.get(mu, nu, kappa, lambda) * density[(kappa, lambda)];
                }
            }
            coulomb[(mu, nu)] = value;
        }
    }
    coulomb
}

#[test]
fn the_batched_coulomb_reproduces_the_direct_contraction() -> Result<()> {
    let rhf = water()?;
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");
    let coefficients = &rhf.molecular_orbitals;
    let n = eris.number_of_aos();

    // Three genuinely different symmetric densities: a closed-shell one, an
    // orbital-pair one of the kind the gradient actually asks for, and the
    // identity, whose Coulomb matrix sums whole integral rows and so catches a
    // scatter that drops or double-counts a diagonal pair.
    let mut closed_shell = Array2::<f64>::zeros((n, n));
    for i in 0..rhf.occupied_orbitals {
        for mu in 0..n {
            for nu in 0..n {
                closed_shell[(mu, nu)] += 2.0 * coefficients[(mu, i)] * coefficients[(nu, i)];
            }
        }
    }
    let mut orbital_pair = Array2::<f64>::zeros((n, n));
    for mu in 0..n {
        for nu in 0..n {
            orbital_pair[(mu, nu)] = 0.5
                * (coefficients[(mu, 2)] * coefficients[(nu, 4)]
                    + coefficients[(mu, 4)] * coefficients[(nu, 2)]);
        }
    }
    let densities = vec![closed_shell, orbital_pair, Array2::<f64>::eye(n)];

    let batched = coulomb_batch(&densities, eris)?;
    assert_eq!(batched.len(), densities.len());
    for (index, density) in densities.iter().enumerate() {
        let reference = reference_coulomb(density, eris);
        let largest = batched[index]
            .iter()
            .zip(reference.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            largest < 1.0e-12,
            "batched Coulomb for density {index} differs from the direct \
             contraction by {largest:.3e}"
        );
    }
    Ok(())
}

/// `(n v | w x)` by a plain four-index transformation.
fn reference_general_active(
    coefficients: &Array2<f64>,
    active: &[usize],
    eris: &PackedAoEri,
) -> Array4<f64> {
    let n_ao = eris.number_of_aos();
    let n_mo = coefficients.ncols();
    let n_act = active.len();
    let mut out = Array4::<f64>::zeros((n_mo, n_act, n_act, n_act));
    for n in 0..n_mo {
        for (v_local, &v) in active.iter().enumerate() {
            for (w_local, &w) in active.iter().enumerate() {
                for (x_local, &x) in active.iter().enumerate() {
                    let mut value = 0.0;
                    for mu in 0..n_ao {
                        for nu in 0..n_ao {
                            for kappa in 0..n_ao {
                                for lambda in 0..n_ao {
                                    value += coefficients[(mu, n)]
                                        * coefficients[(nu, v)]
                                        * coefficients[(kappa, w)]
                                        * coefficients[(lambda, x)]
                                        * eris.get(mu, nu, kappa, lambda);
                                }
                            }
                        }
                    }
                    out[(n, v_local, w_local, x_local)] = value;
                }
            }
        }
    }
    out
}

#[test]
fn the_general_active_block_reproduces_a_plain_four_index_transformation() -> Result<()> {
    let rhf = water()?;
    let eris = rhf
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .expect("RHF retains packed AO ERIs");
    // Deliberately non-contiguous: the fast path indexes the active orbitals
    // through a lookup, and a stride assumption would survive 3,4,5.
    let active = [2usize, 4, 5];

    let fast = general_active_integrals(&rhf.molecular_orbitals, &active, eris)?;
    let reference = reference_general_active(&rhf.molecular_orbitals, &active, eris);
    let largest = fast
        .iter()
        .zip(reference.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        largest < 1.0e-12,
        "batched (n v | w x) differs from the four-index transformation by {largest:.3e}"
    );

    // The symmetry the saving rests on: half^{wx} == half^{xw}, so the block
    // must come out symmetric in its last two indices.
    let n_mo = rhf.molecular_orbitals.ncols();
    for n in 0..n_mo {
        for v in 0..active.len() {
            for w in 0..active.len() {
                for x in 0..active.len() {
                    assert!(
                        (fast[(n, v, w, x)] - fast[(n, v, x, w)]).abs() < 1.0e-14,
                        "(n v | w x) is not symmetric in w <-> x at {n},{v},{w},{x}"
                    );
                }
            }
        }
    }
    Ok(())
}
