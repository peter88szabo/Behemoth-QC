//! The active-space CI in configuration state functions (spin-adapted).
//!
//! The determinant CI ([`super::ci`]) works in one `M_s` sector and returns
//! whatever spin is lowest there; [`super::spin_penalty`] then pushes the
//! wrong spins up with an `S^2` level shift. This solver removes the problem
//! instead of penalising it: the CI vector lives in the CSFs of the requested
//! spin ([`super::csf_basis`]), so every root has `S(S+1)` exactly and the
//! space is smaller (singlet CAS(10,10): 19 404 CSFs against 63 504 `M_s = 0`
//! determinants).
//!
//! # The operator
//!
//! ```text
//! sigma_CSF = T^T H_det (T c)
//! ```
//!
//! with the threaded determinant sigma of [`super::ci::DirectCasHamiltonian`]
//! unchanged in the middle. This is OpenMolcas's RASSCF arrangement (the CI
//! vector is transformed CSF -> determinant, sigma is formed in determinants,
//! and transformed back), and it keeps the determinant code as the single
//! implementation of `H`.
//!
//! # What comes out
//!
//! [`solve_csf_from`] returns a [`DirectCasSolution`] in the **determinant**
//! basis (`T c`), so densities, gradients, root tracking, SC-NEVPT2 and AC
//! see exactly what the determinant solver would have given them. A warm-start
//! guess in determinants is projected with `T^T` first.

use std::sync::Arc;

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use super::ci::{DirectCasHamiltonian, DirectCasSolution};
use super::ci_pspace_precondition::PSpacePreconditioner;
use super::csf_basis::CsfBasis;
use crate::correlation::xtb_correlation_methods::casci::ActiveSpaceIntegrals;
use crate::numeric::davidson::{DavidsonOperator, DavidsonOptions};

/// `T^T H T` on CSF vectors.
pub struct CsfHamiltonian {
    determinant: DirectCasHamiltonian,
    basis: Arc<CsfBasis>,
    diagonal: Array1<f64>,
    /// The P-space preconditioner ([`super::ci_pspace_precondition`]);
    /// `None` = the diagonal one.
    preconditioner: Option<PSpacePreconditioner>,
}

impl CsfHamiltonian {
    /// The spin-`S` CI operator for `integrals` (`2S = twice_spin`, in the
    /// integrals' `M_s` sector).
    pub fn new(integrals: &ActiveSpaceIntegrals, twice_spin: usize) -> Result<Self> {
        let determinant = DirectCasHamiltonian::new(integrals)?;
        let basis = CsfBasis::cached(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta, twice_spin)?;
        ensure!(
            basis.n_determinants == determinant.dimension(),
            "CSF basis built over {} determinants, CI has {}",
            basis.n_determinants,
            determinant.dimension()
        );
        let diagonal = basis.diagonal(&DavidsonOperator::diagonal(&determinant)?);
        Ok(Self { determinant, basis, diagonal, preconditioner: None })
    }

    pub fn basis(&self) -> &CsfBasis {
        &self.basis
    }

    /// The determinant Hamiltonian's diagonal (for the P-space selection).
    pub fn determinant_diagonal(&self) -> Result<Array1<f64>> {
        DavidsonOperator::diagonal(&self.determinant)
    }

    /// The CSF basis, shared.
    pub fn basis_arc(&self) -> Arc<CsfBasis> {
        Arc::clone(&self.basis)
    }

    /// Precondition Davidson's corrections with the P-space block.
    pub fn set_preconditioner(&mut self, preconditioner: PSpacePreconditioner) {
        self.preconditioner = Some(preconditioner);
    }
}

impl DavidsonOperator for CsfHamiltonian {
    fn dimension(&self) -> usize {
        self.basis.n_csf
    }

    fn diagonal(&self) -> Result<Array1<f64>> {
        Ok(self.diagonal.clone())
    }

    fn precondition(&self, x: &Array1<f64>, theta: f64) -> Option<Array1<f64>> {
        self.preconditioner.as_ref().map(|p| p.apply(x, &self.diagonal, theta))
    }

    fn apply(&self, c: &Array1<f64>) -> Result<Array1<f64>> {
        let determinants = Array1::from(self.basis.to_determinants(&c.to_vec()));
        let sigma = self.determinant.apply(&determinants)?;
        let sigma = sigma.as_slice().expect("sigma is contiguous");
        Ok(Array1::from(self.basis.to_csfs(sigma)))
    }
}

/// `2S` from a spin `S` given as a float (0, 0.5, 1, ...).
pub fn twice_spin_of(spin: f64) -> Result<usize> {
    let twice = (2.0 * spin).round();
    ensure!(twice >= 0.0 && (2.0 * spin - twice).abs() < 1.0e-8, "spin {spin} is not a multiple of 1/2");
    Ok(twice as usize)
}

/// Lowest `n_roots` spin-`S` eigenpairs of the active-space Hamiltonian
/// (`spin = S`), returned in determinants.
pub fn solve_csf_from(
    integrals: &ActiveSpaceIntegrals,
    n_roots: usize,
    low_memory: bool,
    options: DavidsonOptions,
    spin: f64,
    guess: Option<&Array2<f64>>,
) -> Result<DirectCasSolution> {
    let hamiltonian = CsfHamiltonian::new(integrals, twice_spin_of(spin)?)?;
    let projected = guess.map(|g| hamiltonian.basis.columns_to_csfs(g));
    Ok(solve_csf_operator(&hamiltonian, integrals, n_roots, low_memory, options, projected.as_ref())?.0)
}

/// As [`solve_csf_from`] for an operator already built, with the guess in
/// CSFs; also returns the roots in CSFs (columns).
pub fn solve_csf_operator(
    hamiltonian: &CsfHamiltonian,
    integrals: &ActiveSpaceIntegrals,
    n_roots: usize,
    low_memory: bool,
    options: DavidsonOptions,
    guess: Option<&Array2<f64>>,
) -> Result<(DirectCasSolution, Array2<f64>)> {
    use crate::correlation::xtb_correlation_methods::casci::determinant::generate_determinants;
    use crate::numeric::davidson::davidson_lowest_from;
    use crate::numeric::davidson_lowmem::davidson_lowmem;

    ensure!(
        n_roots <= hamiltonian.dimension(),
        "asked for {n_roots} roots but the active space has {} CSFs of spin {}",
        hamiltonian.dimension(),
        hamiltonian.basis.twice_spin as f64 / 2.0
    );
    let solved = if low_memory {
        davidson_lowmem(hamiltonian, n_roots, options)?
    } else {
        davidson_lowest_from(hamiltonian, n_roots, options, guess)?
    };
    let vectors = hamiltonian.basis.columns_to_determinants(&solved.eigenvectors);
    let determinants = generate_determinants(integrals.n_orbitals, integrals.n_alpha, integrals.n_beta)?;
    Ok((
        DirectCasSolution {
            energies: solved.eigenvalues.to_vec(),
            vectors,
            determinants,
            iterations: solved.iterations,
            converged: solved.converged,
        },
        solved.eigenvectors,
    ))
}
