use anyhow::Result;
use ndarray::{Array2, Array4};

use super::{
    build_csr_hamiltonian, one_rdm, solve_casci, solve_casci_dense, two_rdm, ActiveSpaceIntegrals,
    CasciHamiltonian, CasciOptions, SolverMode,
};
use crate::numeric::davidson::DavidsonOptions;
use crate::numeric::linalg::Backend;

fn small_integrals() -> Result<ActiveSpaceIntegrals> {
    let n = 3;
    let mut h = Array2::<f64>::zeros((n, n));
    h[(0, 0)] = -1.20;
    h[(1, 1)] = -0.35;
    h[(2, 2)] = 0.42;
    h[(0, 1)] = 0.08;
    h[(1, 0)] = 0.08;
    h[(1, 2)] = -0.05;
    h[(2, 1)] = -0.05;

    let mut v = Array4::<f64>::zeros((n, n, n, n));
    for p in 0..n {
        for r in 0..n {
            v[(p, p, r, r)] = 0.22 / (1.0 + (p as f64 - r as f64).abs());
        }
    }
    v[(0, 1, 1, 0)] = 0.03;
    v[(1, 0, 0, 1)] = 0.03;
    v[(1, 2, 2, 1)] = -0.02;
    v[(2, 1, 1, 2)] = -0.02;

    ActiveSpaceIntegrals::new(n, 1, 1, 0.17, h, v)
}

#[test]
fn doubly_occupied_single_orbital_has_positive_coulomb_energy() -> Result<()> {
    let one_body = Array2::<f64>::zeros((1, 1));
    let mut two_body = Array4::<f64>::zeros((1, 1, 1, 1));
    two_body[(0, 0, 0, 0)] = 0.7;
    let result = solve_casci_dense(
        ActiveSpaceIntegrals::new(1, 1, 1, 0.0, one_body, two_body)?,
        1,
    )?;
    assert!((result.states[0].energy - 0.7).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn dense_hamiltonian_is_symmetric_for_symmetric_integrals() -> Result<()> {
    let hamiltonian = CasciHamiltonian::new(small_integrals()?)?;
    let matrix = hamiltonian.dense_matrix();
    for i in 0..matrix.nrows() {
        for j in 0..matrix.ncols() {
            assert!((matrix[(i, j)] - matrix[(j, i)]).abs() < 1.0e-12);
        }
    }
    Ok(())
}

#[test]
fn multiroot_davidson_matches_dense_casci() -> Result<()> {
    let integrals = small_integrals()?;
    let dense = solve_casci_dense(integrals.clone(), 4)?;
    let davidson = solve_casci(
        integrals,
        CasciOptions {
            n_roots: 4,
            solver: SolverMode::Davidson,
            backend: Backend::Pure,
            davidson: DavidsonOptions {
                initial_subspace: 4,
                max_subspace: 9,
                tolerance: 1.0e-10,
                ..DavidsonOptions::default()
            },
            build_dense_hamiltonian: false,
            ..CasciOptions::default()
        },
    )?;

    assert!(davidson.converged);
    for root in 0..4 {
        assert!((davidson.states[root].energy - dense.states[root].energy).abs() < 1.0e-9);
    }
    Ok(())
}

#[test]
fn rdm_trace_and_energy_reconstruct_dense_casci_energy() -> Result<()> {
    let integrals = small_integrals()?;
    let result = solve_casci_dense(integrals.clone(), 2)?;
    let ci = &result.states[0].ci_vector;
    let gamma = one_rdm(&result.determinants, result.n_orbitals, ci)?;
    let gamma2 = two_rdm(&result.determinants, result.n_orbitals, ci)?;

    let trace: f64 = (0..result.n_orbitals).map(|p| gamma[(p, p)]).sum();
    assert!((trace - 2.0).abs() < 1.0e-10);

    let mut energy = integrals.core_energy;
    for p in 0..result.n_orbitals {
        for q in 0..result.n_orbitals {
            energy += integrals.one_body[(p, q)] * gamma[(p, q)];
            for r in 0..result.n_orbitals {
                for s in 0..result.n_orbitals {
                    energy += 0.5 * integrals.two_body[(p, q, r, s)] * gamma2[(p, q, r, s)];
                }
            }
        }
    }

    assert!((energy - result.states[0].energy).abs() < 1.0e-9);
    Ok(())
}

#[test]
fn sparse_csr_matches_dense_hamiltonian() -> Result<()> {
    let hamiltonian = CasciHamiltonian::new(small_integrals()?)?;
    let dense = hamiltonian.dense_matrix();
    let csr = build_csr_hamiltonian(&hamiltonian, 1.0e-14);
    let sparse_dense = csr.to_dense();
    for i in 0..dense.nrows() {
        for j in 0..dense.ncols() {
            assert!((dense[(i, j)] - sparse_dense[(i, j)]).abs() < 1.0e-12);
        }
    }
    Ok(())
}
