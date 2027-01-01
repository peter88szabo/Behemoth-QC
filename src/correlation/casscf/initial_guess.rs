//! CASSCF starting orbitals other than the RHF canonical ones.
//!
//! The CASSCF drivers read their start from `reference.molecular_orbitals`,
//! so a guess is a copy of the RHF result with those orbitals replaced. The
//! copy leaves out the AO integrals (the drivers take them as a separate
//! argument), so it costs a few `n_ao x n_ao` matrices, not the ERIs.
//!
//! Orbitals read from a file are checked against this calculation's overlap:
//! `C^T S C` must be the identity. A small deviation (a slightly different
//! geometry) is removed by symmetric orthonormalisation and reported; a large
//! one means the file belongs to another basis or molecule and is refused.

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::reference::orbital_file::OrbitalFile;

/// Largest `|C^T S C - 1|` element accepted without re-orthonormalising.
const ORTHONORMAL_TOLERANCE: f64 = 1.0e-8;
/// Largest deviation that is still re-orthonormalised rather than refused.
const REPAIRABLE_DEVIATION: f64 = 0.1;

/// `reference` with `orbitals` (AO x MO) as its molecular orbitals.
pub fn reference_with_orbitals(reference: &RhfResult, orbitals: Array2<f64>, orbital_energies: Vec<f64>) -> Result<RhfResult> {
    ensure!(
        orbitals.dim() == reference.molecular_orbitals.dim(),
        "start orbitals are {:?}, the RHF orbitals {:?}",
        orbitals.dim(),
        reference.molecular_orbitals.dim()
    );
    Ok(RhfResult {
        embedding: reference.embedding.clone(),
        basis_representation: reference.basis_representation,
        two_electron_mode: reference.two_electron_mode.clone(),
        reference_identity: reference.reference_identity.clone(),
        converged: reference.converged,
        total_energy: reference.total_energy,
        electronic_energy: reference.electronic_energy,
        nuclear_repulsion_energy: reference.nuclear_repulsion_energy,
        occupied_orbitals: reference.occupied_orbitals,
        orbital_energies,
        molecular_orbitals: orbitals,
        density: reference.density.clone(),
        fock: reference.fock.clone(),
        core_hamiltonian: reference.core_hamiltonian.clone(),
        overlap: reference.overlap.clone(),
        packed_ao_electron_repulsion_integrals: None,
        ao_electron_repulsion_integrals: ndarray::Array4::zeros((0, 0, 0, 0)),
        iterations: reference.iterations,
        one_electron_integral_seconds: reference.one_electron_integral_seconds,
        ao_eri_build_seconds: reference.ao_eri_build_seconds,
        initial_guess_seconds: reference.initial_guess_seconds,
        scf_seconds: reference.scf_seconds,
        fock_build_seconds: reference.fock_build_seconds,
        fock_diagonalization_seconds: reference.fock_diagonalization_seconds,
        scf_solver_seconds: reference.scf_solver_seconds,
        wall_time_seconds: reference.wall_time_seconds,
        history: Vec::new(),
    })
}

/// Orbitals from a file, checked (and if needed re-orthonormalised) against
/// `reference`'s basis. Returns the orbitals and the deviation found.
pub fn orbitals_from_file(reference: &RhfResult, file: &OrbitalFile) -> Result<(Array2<f64>, f64)> {
    let representation = format!("{:?}", reference.basis_representation);
    ensure!(
        file.basis_representation == representation,
        "the orbital file is for a {} basis, this calculation uses {representation}",
        file.basis_representation
    );
    ensure!(
        file.coefficients.dim() == reference.molecular_orbitals.dim(),
        "the orbital file has {:?} coefficients, this basis needs {:?}",
        file.coefficients.dim(),
        reference.molecular_orbitals.dim()
    );
    let metric = file.coefficients.t().dot(&reference.overlap).dot(&file.coefficients);
    let n = metric.nrows();
    let deviation = (0..n)
        .flat_map(|p| (0..n).map(move |q| (p, q)))
        .map(|(p, q)| (metric[(p, q)] - if p == q { 1.0 } else { 0.0 }).abs())
        .fold(0.0, f64::max);
    ensure!(
        deviation <= REPAIRABLE_DEVIATION,
        "the orbital file's orbitals are far from orthonormal in this basis (max |C^T S C - 1| = {deviation:.2e}): \
         it was written for another molecule, geometry or basis"
    );
    if deviation <= ORTHONORMAL_TOLERANCE {
        return Ok((file.coefficients.clone(), deviation));
    }
    // C (C^T S C)^(-1/2), which keeps the orbitals as close as possible.
    let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(&((&metric + &metric.t()) * 0.5))?;
    let inverse_sqrt = Array1::from_iter(values.iter().map(|x| 1.0 / x.sqrt()));
    let scaled = &vectors * &inverse_sqrt;
    Ok((file.coefficients.dot(&scaled.dot(&vectors.t())), deviation))
}
