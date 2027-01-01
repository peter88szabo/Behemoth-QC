//! Multistate CASCI solver front end.
//!
//! The dense path is intended for validation and small active spaces. The Davidson path uses direct Hamiltonian application and can optionally include a spin penalty.

use anyhow::{ensure, Result};
use ndarray::{s, Array1};

use crate::numeric::davidson::{davidson_lowest, DavidsonOperator};
use crate::numeric::linalg::LinAlg;

use super::hamiltonian::CasciHamiltonian;
use super::spin::{leading_determinants, spin_squared_expectation, SpinPenaltyHamiltonian};
use super::types::{
    ActiveSpaceIntegrals, CasciOptions, CasciResult, CasciState, SolverMode, SpinLabel,
};

pub fn solve_casci(
    integrals: ActiveSpaceIntegrals,
    mut options: CasciOptions,
) -> Result<CasciResult> {
    integrals.validate()?;
    ensure!(options.n_roots > 0, "CASCI root count must be positive");
    options.davidson.backend = options.backend;
    let hamiltonian = CasciHamiltonian::new(integrals)?;
    ensure!(
        options.n_roots <= hamiltonian.dimension(),
        "requested more CASCI roots than determinants"
    );

    match options.solver {
        SolverMode::Davidson => solve_with_davidson(&hamiltonian, options),
        SolverMode::Dense => solve_with_dense(&hamiltonian, options),
    }
}

pub fn solve_casci_dense(integrals: ActiveSpaceIntegrals, n_roots: usize) -> Result<CasciResult> {
    let options = CasciOptions {
        n_roots,
        solver: SolverMode::Dense,
        build_dense_hamiltonian: true,
        ..CasciOptions::default()
    };
    solve_casci(integrals, options)
}

fn solve_with_davidson(
    hamiltonian: &CasciHamiltonian,
    options: CasciOptions,
) -> Result<CasciResult> {
    let davidson = if let Some(spin_penalty) = options.spin_penalty {
        let penalized = SpinPenaltyHamiltonian::new(hamiltonian, spin_penalty);
        davidson_lowest(&penalized, options.n_roots, options.davidson.clone())?
    } else {
        davidson_lowest(hamiltonian, options.n_roots, options.davidson.clone())?
    };
    let states = build_states(
        hamiltonian,
        &davidson.eigenvalues,
        &davidson.eigenvectors,
        &davidson.residual_norms,
        options.n_roots,
        options.leading_determinants,
    )?;
    let dense_hamiltonian = if options.build_dense_hamiltonian {
        Some(hamiltonian.dense_matrix())
    } else {
        None
    };
    Ok(CasciResult {
        states,
        determinants: hamiltonian.determinants.clone(),
        n_orbitals: hamiltonian.integrals.n_orbitals,
        n_alpha: hamiltonian.integrals.n_alpha,
        n_beta: hamiltonian.integrals.n_beta,
        iterations: davidson.iterations,
        converged: davidson.converged,
        dense_hamiltonian,
    })
}

fn solve_with_dense(hamiltonian: &CasciHamiltonian, options: CasciOptions) -> Result<CasciResult> {
    let matrix = if let Some(spin_penalty) = options.spin_penalty {
        let penalized = SpinPenaltyHamiltonian::new(hamiltonian, spin_penalty);
        let n = penalized.dimension();
        let mut matrix = ndarray::Array2::<f64>::zeros((n, n));
        for col in 0..n {
            let mut unit = Array1::<f64>::zeros(n);
            unit[col] = 1.0;
            let sigma = penalized.apply(&unit)?;
            for row in 0..n {
                matrix[(row, col)] = sigma[row];
            }
        }
        matrix
    } else {
        hamiltonian.dense_matrix()
    };
    let linalg = LinAlg::new(options.backend)?;
    let (evals, evecs) = linalg.eigh(&matrix)?;
    ensure!(
        options.n_roots <= evals.len(),
        "too many dense CASCI roots requested"
    );
    let mut residual_norms = Array1::<f64>::zeros(options.n_roots);
    for root in 0..options.n_roots {
        let ci_vector: Array1<f64> = evecs.slice(s![.., root]).to_owned();
        let residual = &matrix.dot(&ci_vector) - &(ci_vector * evals[root]);
        residual_norms[root] = residual.iter().map(|x| x * x).sum::<f64>().sqrt();
    }
    let states = build_states(
        hamiltonian,
        &evals,
        &evecs,
        &residual_norms,
        options.n_roots,
        options.leading_determinants,
    )?;
    Ok(CasciResult {
        states,
        determinants: hamiltonian.determinants.clone(),
        n_orbitals: hamiltonian.integrals.n_orbitals,
        n_alpha: hamiltonian.integrals.n_alpha,
        n_beta: hamiltonian.integrals.n_beta,
        iterations: 1,
        converged: true,
        dense_hamiltonian: if options.build_dense_hamiltonian {
            Some(matrix)
        } else {
            None
        },
    })
}

fn build_states(
    hamiltonian: &CasciHamiltonian,
    eigenvalues: &Array1<f64>,
    eigenvectors: &ndarray::Array2<f64>,
    residual_norms: &Array1<f64>,
    n_roots: usize,
    n_leading: usize,
) -> Result<Vec<CasciState>> {
    let mut states = Vec::with_capacity(n_roots);
    let e0 = eigenvalues[0];
    for root in 0..n_roots {
        let ci_vector = eigenvectors.column(root).to_owned();
        let spin_squared = spin_squared_expectation(
            &hamiltonian.determinants,
            hamiltonian.integrals.n_orbitals,
            hamiltonian.integrals.n_alpha,
            hamiltonian.integrals.n_beta,
            &ci_vector,
        )?;
        let leading_determinants =
            leading_determinants(&hamiltonian.determinants, &ci_vector, n_leading)?;
        let spin_label = SpinLabel::from_spin_squared(spin_squared);
        states.push(CasciState {
            root,
            energy: eigenvalues[root],
            excitation_energy: eigenvalues[root] - e0,
            ci_vector,
            residual_norm: residual_norms[root],
            spin_squared,
            spin_label,
            leading_determinants,
        });
    }
    Ok(states)
}
