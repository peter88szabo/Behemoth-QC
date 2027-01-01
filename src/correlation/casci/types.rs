use anyhow::{ensure, Result};

use crate::correlation::xtb_correlation_methods::casci::{
    ActiveSpaceIntegrals, CasciOptions, CasciResult, SolverMode,
};
use crate::numeric::memory::default_max_memory_mb;

/// Orbital and spin definition of a conventional ab initio active space.
///
/// Orbital indices address columns of a converged common-spatial-orbital RHF
/// or ROHF coefficient matrix. Occupied doubly occupied orbitals not listed
/// here are frozen core; unlisted virtual orbitals are external and discarded.
/// Every singly occupied ROHF orbital must be included in the active space.
#[derive(Debug, Clone)]
pub struct AbInitioCasciActiveSpace {
    pub active_orbitals: Vec<usize>,
    pub spin_sector: Option<(usize, usize)>,
    /// `(n_alpha, n_beta)` of an open-shell (ROHF) reference: its singly
    /// occupied orbitals must be active, and the active electrons follow
    /// from these occupations rather than from a closed-shell count.
    pub open_shell: Option<(usize, usize)>,
}

impl AbInitioCasciActiveSpace {
    /// Creates an active space and infers the closed-shell active spin sector.
    pub fn new(active_orbitals: Vec<usize>) -> Self {
        Self {
            active_orbitals,
            spin_sector: None,
            open_shell: None,
        }
    }

    /// The reference is open-shell with these total `(n_alpha, n_beta)`:
    /// orbitals `0..n_beta` doubly occupied, `n_beta..n_alpha` singly (ROHF
    /// order). Every resolution then follows [`Self::validate_and_resolve_rohf`].
    pub fn with_open_shell_occupations(mut self, n_alpha: usize, n_beta: usize) -> Self {
        self.open_shell = Some((n_alpha, n_beta));
        self
    }

    /// Requests an explicit `(n_alpha, n_beta)` active-electron sector.
    pub fn with_spin_sector(mut self, n_alpha: usize, n_beta: usize) -> Self {
        self.spin_sector = Some((n_alpha, n_beta));
        self
    }

    pub(crate) fn validate_and_resolve_rhf(
        &self,
        number_of_mos: usize,
        occupied_orbitals: usize,
    ) -> Result<ResolvedActiveSpace> {
        if let Some((n_alpha, n_beta)) = self.open_shell {
            return self.validate_and_resolve_rohf(number_of_mos, n_alpha, n_beta);
        }
        ensure!(
            occupied_orbitals <= number_of_mos,
            "RHF occupied-orbital count exceeds the MO dimension"
        );
        let seen = self.validate_orbital_indices(number_of_mos)?;

        let core_orbitals = (0..occupied_orbitals)
            .filter(|&orbital| !seen[orbital])
            .collect::<Vec<_>>();
        let active_occupied = self
            .active_orbitals
            .iter()
            .filter(|&&orbital| orbital < occupied_orbitals)
            .count();
        let active_electrons = 2 * active_occupied;
        let (n_alpha, n_beta) = self
            .spin_sector
            .unwrap_or((active_occupied, active_occupied));
        ensure!(
            n_alpha + n_beta == active_electrons,
            "requested active spin sector ({n_alpha}, {n_beta}) has {} electrons, but the RHF partition leaves {active_electrons}",
            n_alpha + n_beta
        );
        ensure!(
            n_alpha <= self.active_orbitals.len() && n_beta <= self.active_orbitals.len(),
            "active spin sector does not fit in {} spatial orbitals",
            self.active_orbitals.len()
        );

        Ok(ResolvedActiveSpace {
            active_orbitals: self.active_orbitals.clone(),
            core_orbitals,
            n_alpha,
            n_beta,
        })
    }

    pub(crate) fn validate_and_resolve_rohf(
        &self,
        number_of_mos: usize,
        alpha_electrons: usize,
        beta_electrons: usize,
    ) -> Result<ResolvedActiveSpace> {
        ensure!(
            beta_electrons <= alpha_electrons && alpha_electrons <= number_of_mos,
            "ROHF electron occupations do not fit the MO dimension"
        );
        let seen = self.validate_orbital_indices(number_of_mos)?;

        for orbital in beta_electrons..alpha_electrons {
            ensure!(
                seen[orbital],
                "singly occupied ROHF orbital {orbital} must be included in the CASCI active space"
            );
        }

        let core_orbitals = (0..beta_electrons)
            .filter(|&orbital| !seen[orbital])
            .collect::<Vec<_>>();
        let reference_n_alpha = self
            .active_orbitals
            .iter()
            .filter(|&&orbital| orbital < alpha_electrons)
            .count();
        let reference_n_beta = self
            .active_orbitals
            .iter()
            .filter(|&&orbital| orbital < beta_electrons)
            .count();
        let active_electrons = reference_n_alpha + reference_n_beta;
        let (n_alpha, n_beta) = self
            .spin_sector
            .unwrap_or((reference_n_alpha, reference_n_beta));
        ensure!(
            n_alpha + n_beta == active_electrons,
            "requested active spin sector ({n_alpha}, {n_beta}) has {} electrons, but the ROHF partition leaves {active_electrons}",
            n_alpha + n_beta
        );
        ensure!(
            n_alpha <= self.active_orbitals.len() && n_beta <= self.active_orbitals.len(),
            "active spin sector does not fit in {} spatial orbitals",
            self.active_orbitals.len()
        );

        Ok(ResolvedActiveSpace {
            active_orbitals: self.active_orbitals.clone(),
            core_orbitals,
            n_alpha,
            n_beta,
        })
    }

    pub(crate) fn validate_and_resolve_unrestricted(
        &self,
        number_of_mos: usize,
        alpha_electrons: usize,
        beta_electrons: usize,
        _reference_label: &str,
    ) -> Result<ResolvedActiveSpace> {
        self.validate_and_resolve_rohf(number_of_mos, alpha_electrons, beta_electrons)
    }

    fn validate_orbital_indices(&self, number_of_mos: usize) -> Result<Vec<bool>> {
        ensure!(
            !self.active_orbitals.is_empty(),
            "ab initio CASCI requires at least one active orbital"
        );
        ensure!(
            self.active_orbitals.len() <= 64,
            "ab initio CASCI supports at most 64 active spatial orbitals"
        );
        let mut seen = vec![false; number_of_mos];
        for &orbital in &self.active_orbitals {
            ensure!(
                orbital < number_of_mos,
                "active MO index {orbital} is outside the available range 0..{number_of_mos}"
            );
            ensure!(!seen[orbital], "active MO index {orbital} is repeated");
            seen[orbital] = true;
        }
        Ok(seen)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedActiveSpace {
    pub active_orbitals: Vec<usize>,
    pub core_orbitals: Vec<usize>,
    pub n_alpha: usize,
    pub n_beta: usize,
}

/// Controls integral transformation, diagonalization, and presentation.
#[derive(Debug, Clone)]
pub struct AbInitioCasciOptions {
    pub solver: CasciOptions,
    pub max_memory_mb: usize,
    /// Print the same final root and leading-determinant table used by the
    /// xTB-CASCI examples. Davidson iteration lines remain controlled by
    /// `solver.davidson.verbose` and are produced by the shared solver.
    pub print: bool,
}

impl Default for AbInitioCasciOptions {
    fn default() -> Self {
        Self {
            solver: CasciOptions::default(),
            max_memory_mb: default_max_memory_mb(),
            print: true,
        }
    }
}

/// Integral construction times separated from the determinant solve.
#[derive(Debug, Clone, Copy, Default)]
pub struct AbInitioCasciTimings {
    pub core_hamiltonian_seconds: f64,
    pub active_eri_transformation_seconds: f64,
    pub diagonalization_seconds: f64,
    pub wall_time_seconds: f64,
}

/// Fully prepared common-spatial-orbital active-space Hamiltonian.
#[derive(Debug, Clone)]
pub struct AbInitioActiveSpaceHamiltonian {
    pub integrals: ActiveSpaceIntegrals,
    pub active_orbitals: Vec<usize>,
    pub core_orbitals: Vec<usize>,
    pub timings: AbInitioCasciTimings,
}

/// Backward-compatible name for an RHF-prepared Hamiltonian.
pub type RhfActiveSpaceHamiltonian = AbInitioActiveSpaceHamiltonian;

/// ROHF-prepared Hamiltonian. ROHF and RHF share the same spatial-integral
/// representation after the inactive doubly occupied core is contracted.
pub type RohfActiveSpaceHamiltonian = AbInitioActiveSpaceHamiltonian;

/// RKS-orbital Hamiltonian. The stored operators are the physical electronic
/// Hamiltonian, not the Kohn--Sham matrix or exchange-correlation functional.
pub type RksActiveSpaceHamiltonian = AbInitioActiveSpaceHamiltonian;

/// Result and partition metadata for an RHF- or ROHF-CASCI calculation.
#[derive(Debug, Clone)]
pub struct AbInitioCasciResult {
    pub casci: CasciResult,
    pub reference_energy: f64,
    pub correlation_energy: f64,
    pub active_orbitals: Vec<usize>,
    pub core_orbitals: Vec<usize>,
    pub core_energy: f64,
    pub solver_mode: SolverMode,
    pub timings: AbInitioCasciTimings,
}
