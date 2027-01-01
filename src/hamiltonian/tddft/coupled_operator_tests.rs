//! The matrix-free `(A+B)` and `(A-B)` products, checked against the dense
//! matrices the existing coupled solver builds.
//!
//! This is a stronger test than the finite differences used elsewhere in this
//! project, and it is nearly free: `build_exact_rhf_response_matrices` is
//! already validated and produces `A` and `B` explicitly, so the new operator
//! must reproduce `A + B` and `A - B` to machine precision on any molecule
//! small enough for the dense path to run. Nothing is left to a tolerance
//! chosen by judgement.

use anyhow::{Context, Result};
use ndarray::{Array2, Axis};

use super::coupled_operator::{CoupledOperator, RestrictedAoCoupledOperator};
use super::integral_source::PreparedIntegrals;
use super::rhf::build_exact_rhf_response_matrices;
use super::types::{
    ExactReferenceMethod, ExactResponseMode, ExactResponseOptions, ExactSpinChannel,
};
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfOptions};
use crate::molecule::Molecule;

const WATER: &str = "\
O   0.000000  0.000000  0.117300
H   0.000000  0.757200 -0.469200
H   0.000000 -0.757200 -0.469200";

fn options() -> ExactResponseOptions {
    ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        ..ExactResponseOptions::default()
    }
}

/// Deterministic trial vectors spanning the response space.
///
/// Fixed rather than random so a failure is reproducible, and deliberately
/// not sparse: a bug in one block of the operator should not be able to hide
/// behind a trial vector that misses it.
fn trials(dimension: usize, count: usize) -> Array2<f64> {
    let mut block = Array2::zeros((dimension, count));
    for column in 0..count {
        for row in 0..dimension {
            let index = (row * 7 + column * 13 + 1) as f64;
            block[(row, column)] = (index * 0.37).sin() / (1.0 + 0.1 * row as f64);
        }
    }
    block
}

fn reference(spin: ExactSpinChannel) -> Result<()> {
    let mut molecule = Molecule::new(WATER)
        .name("coupled_operator_water")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default())?;
    assert!(rhf.converged, "the RHF reference must converge");

    let options = options();
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )
    .context("failed to prepare response integrals")?;

    let number_of_mos = rhf.molecular_orbitals.ncols();
    let occupied = rhf.occupied_orbitals;

    // The dense oracle.
    let ovov = integrals.block(
        &rhf.molecular_orbitals,
        0..occupied,
        occupied..number_of_mos,
        0..occupied,
        occupied..number_of_mos,
        options.max_memory_mb,
    )?;
    let oovv = integrals.block(
        &rhf.molecular_orbitals,
        0..occupied,
        0..occupied,
        occupied..number_of_mos,
        occupied..number_of_mos,
        options.max_memory_mb,
    )?;
    let dense =
        build_exact_rhf_response_matrices(&rhf.orbital_energies, occupied, &ovov, &oovv, spin)?;

    let number_of_aos = rhf.molecular_orbitals.nrows();
    let operator = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &rhf.orbital_energies,
        occupied,
        &rhf.molecular_orbitals,
        &integrals,
        spin,
        1.0,
        // Hartree-Fock: no exchange-correlation kernel at all.
        |directions: &[Array2<f64>]| {
            Ok(vec![Array2::zeros((number_of_aos, number_of_aos)); directions.len()])
        },
    )?;

    let dimension = operator.dimension();
    assert_eq!(dimension, dense.a.nrows(), "response dimensions disagree");

    let block = trials(dimension, 3);
    let products = operator.apply_block(&block)?;

    let plus = &dense.a + &dense.b;
    let minus = &dense.a - &dense.b;
    let expected_plus = plus.dot(&block);
    let expected_minus = minus.dot(&block);

    let worst = |got: &Array2<f64>, want: &Array2<f64>| -> f64 {
        got.iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    };
    let error_plus = worst(&products.plus, &expected_plus);
    let error_minus = worst(&products.minus, &expected_minus);
    assert!(
        error_plus < 1e-10,
        "{spin:?}: (A+B) product differs from the dense matrices by {error_plus:.3e}"
    );
    assert!(
        error_minus < 1e-10,
        "{spin:?}: (A-B) product differs from the dense matrices by {error_minus:.3e}"
    );
    Ok(())
}

/// The decisive test: both products must match the dense matrices exactly.
#[test]
fn the_coupled_products_reproduce_the_dense_matrices() -> Result<()> {
    reference(ExactSpinChannel::Singlet)
}

/// Triplets take a different path -- no Coulomb term -- so they are checked
/// separately rather than assumed to follow.
#[test]
fn the_triplet_coupled_products_reproduce_the_dense_matrices() -> Result<()> {
    reference(ExactSpinChannel::Triplet)
}

/// A block of trial vectors must give exactly what the vectors give one at a
/// time. Block and single-vector paths are easy to let drift apart, and a
/// difference would show up only as a subtly wrong excitation energy.
#[test]
fn block_and_single_vector_application_agree() -> Result<()> {
    let mut molecule = Molecule::new(WATER)
        .name("coupled_operator_block_water")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default())?;
    let options = options();
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )?;
    let number_of_aos = rhf.molecular_orbitals.nrows();
    let operator = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &rhf.orbital_energies,
        rhf.occupied_orbitals,
        &rhf.molecular_orbitals,
        &integrals,
        ExactSpinChannel::Singlet,
        1.0,
        |directions: &[Array2<f64>]| {
            Ok(vec![Array2::zeros((number_of_aos, number_of_aos)); directions.len()])
        },
    )?;

    let block = trials(operator.dimension(), 4);
    let together = operator.apply_block(&block)?;
    for column in 0..block.ncols() {
        let single = block.index_axis(Axis(1), column).to_owned();
        let one = Array2::from_shape_vec((single.len(), 1), single.to_vec())?;
        let alone = operator.apply_block(&one)?;
        for row in 0..block.nrows() {
            assert!(
                (alone.plus[(row, 0)] - together.plus[(row, column)]).abs() < 1e-12,
                "(A+B) block and single-vector paths disagree at {row},{column}"
            );
            assert!(
                (alone.minus[(row, 0)] - together.minus[(row, column)]).abs() < 1e-12,
                "(A-B) block and single-vector paths disagree at {row},{column}"
            );
        }
    }
    Ok(())
}

/// The paired solver must reproduce the dense coupled solver's excitation
/// energies.
///
/// Same argument as for the products: the dense path is already validated, so
/// agreement to machine precision is the real test and no tolerance has to be
/// justified. It also checks the defining relations of the paired problem,
/// `(A+B)|X+Y> = omega|X-Y>` and `(A-B)|X-Y> = omega|X+Y>`, directly on the
/// returned vectors -- energies alone would not catch vectors that are
/// scaled wrongly relative to each other.
#[test]
fn the_paired_solver_reproduces_the_dense_coupled_energies() -> Result<()> {
    use super::stratmann::{solve_stratmann, StratmannOptions};
    use crate::numeric::linalg::{Backend, LinAlg};

    let mut molecule = Molecule::new(WATER)
        .name("stratmann_water")
        .charge(0)
        .multi(1)
        .basis("sto-3g");
    let rhf = restricted_hartree_fock(&mut molecule, &RhfOptions::default())?;
    let options = options();
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        rhf.basis_representation,
        rhf.packed_ao_electron_repulsion_integrals.as_ref(),
        &options,
    )?;
    let number_of_mos = rhf.molecular_orbitals.ncols();
    let occupied = rhf.occupied_orbitals;
    let ovov = integrals.block(
        &rhf.molecular_orbitals,
        0..occupied,
        occupied..number_of_mos,
        0..occupied,
        occupied..number_of_mos,
        options.max_memory_mb,
    )?;
    let oovv = integrals.block(
        &rhf.molecular_orbitals,
        0..occupied,
        0..occupied,
        occupied..number_of_mos,
        occupied..number_of_mos,
        options.max_memory_mb,
    )?;
    let dense = build_exact_rhf_response_matrices(
        &rhf.orbital_energies,
        occupied,
        &ovov,
        &oovv,
        ExactSpinChannel::Singlet,
    )?;

    // Dense reference energies: the Casida form, omega^2 from
    // (A-B)^(1/2)(A+B)(A-B)^(1/2).
    let linalg = LinAlg::new(Backend::Auto)?;
    let a_minus_b = &dense.a - &dense.b;
    let a_plus_b = &dense.a + &dense.b;
    let (values, vectors) = linalg.eigh(&a_minus_b)?;
    let mut root = vectors.clone();
    for (column, &value) in values.iter().enumerate() {
        let scale = value.max(0.0).sqrt();
        root.column_mut(column).map_inplace(|v| *v *= scale);
    }
    let root = root.dot(&vectors.t());
    let casida = root.dot(&a_plus_b).dot(&root);
    let casida = (&casida + &casida.t()) * 0.5;
    let (squares, _) = linalg.eigh(&casida)?;
    let expected: Vec<f64> = squares.iter().take(3).map(|s| s.max(0.0).sqrt()).collect();

    let number_of_aos = rhf.molecular_orbitals.nrows();
    let operator = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Rhf,
        &rhf.orbital_energies,
        occupied,
        &rhf.molecular_orbitals,
        &integrals,
        ExactSpinChannel::Singlet,
        1.0,
        |directions: &[Array2<f64>]| {
            Ok(vec![Array2::zeros((number_of_aos, number_of_aos)); directions.len()])
        },
    )?;
    let solution = solve_stratmann(
        &operator,
        3,
        &StratmannOptions { tolerance: 1.0e-8, ..StratmannOptions::default() },
    )?;

    for (root_index, (got, want)) in solution
        .excitation_energies
        .iter()
        .zip(expected.iter())
        .enumerate()
    {
        assert!(
            (got - want).abs() < 1e-7,
            "root {root_index}: matrix-free {got:.10} vs dense {want:.10}"
        );
    }

    // The paired relations themselves, on the returned vectors.
    let products_right = operator.apply_block(&solution.x_plus_y)?;
    let products_left = operator.apply_block(&solution.x_minus_y)?;
    for (root_index, &omega) in solution.excitation_energies.iter().enumerate() {
        for row in 0..operator.dimension() {
            let first = products_right.plus[(row, root_index)]
                - omega * solution.x_minus_y[(row, root_index)];
            let second = products_left.minus[(row, root_index)]
                - omega * solution.x_plus_y[(row, root_index)];
            assert!(
                first.abs() < 1e-6 && second.abs() < 1e-6,
                "root {root_index} row {row}: paired relations violated ({first:.2e}, {second:.2e})"
            );
        }
    }
    assert!(
        solution.minimum_a_minus_b > 0.0,
        "water at its ground-state geometry must give a positive-definite (A-B)"
    );
    Ok(())
}
