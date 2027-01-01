//! Rebuilding the active-space Hamiltonian at a new set of orbitals.
//!
//! A CASSCF macro-iteration changes the orbitals, so the active-space
//! Hamiltonian has to be rebuilt every cycle: the inactive Fock contribution,
//! the scalar core energy and the active integrals all depend on `C`.
//!
//! No new transformation code is needed. [`crate::correlation::casci`] already
//! builds exactly this object, and it takes the MO coefficients as an argument
//! rather than reading them from a converged reference — so the same routine
//! serves the fixed-orbital CASCI and every CASSCF iteration.

use anyhow::Result;
use ndarray::Array2;

use crate::correlation::casci::common::build_common_orbital_active_space_hamiltonian;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use super::ci_solve::solve_ci;
use super::options::{CiBasis, CiMethod};
use super::spin_penalty::{SpinPenalty, SpinSquared};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use super::integral_source::CasscfIntegralSource;
use crate::molecule_integrals::PackedAoEri;

/// The active-space problem at one set of orbitals.
pub struct ActiveSpaceAtOrbitals {
    /// CI vectors, one column per root.
    pub ci_vectors: ndarray::Array2<f64>,
    /// Energy of each root, including the core term.
    pub state_energies: Vec<f64>,
    pub determinants: Vec<crate::correlation::xtb_correlation_methods::casci::Determinant>,
    /// Indices of the doubly occupied orbitals outside the active space.
    pub inactive: Vec<usize>,
    /// Indices of the active orbitals, in density-matrix order.
    pub active: Vec<usize>,
    /// Nuclear repulsion plus the inactive-electron energy.
    pub core_energy: f64,
    /// Ground-state energy, including the core term.
    pub energy: f64,
    /// Seconds spent rebuilding the active-space integrals at these orbitals.
    pub transformation_seconds: f64,
    /// Seconds spent diagonalising, once the integrals were in hand.
    pub ci_seconds: f64,
    /// `<S^2>` of each root.
    pub spin_squared: Vec<f64>,
    /// Per-multiplicity CI solutions when several spins are averaged
    /// ([`super::spin_blocks`]); empty otherwise.
    pub blocks: Vec<super::spin_blocks::BlockSolution>,
    /// The inactive Fock and `(n v|w x)` at these orbitals, when they were
    /// built for the CI ([`super::orbital_integrals`]); the gradient reuses them.
    pub integrals: Option<super::orbital_integrals::OrbitalIntegrals>,
}

/// Transform to the given orbitals and solve the CI problem there.
#[allow(clippy::too_many_arguments)]
pub fn solve_at_orbitals(
    molecular_orbitals: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    nuclear_repulsion_energy: f64,
    ao_eris: &dyn CasscfIntegralSource,
    active_space: &AbInitioCasciActiveSpace,
    occupied_orbitals: usize,
    ci_options: &CasciOptions,
    max_memory_mb: usize,
    n_roots: usize,
    low_memory: bool,
) -> Result<ActiveSpaceAtOrbitals> {
    solve_at_orbitals_with(
        molecular_orbitals,
        core_hamiltonian,
        nuclear_repulsion_energy,
        ao_eris,
        active_space,
        occupied_orbitals,
        ci_options,
        max_memory_mb,
        n_roots,
        low_memory,
        None,
        None,
        false,
        CiMethod { basis: CiBasis::Determinants, pspace: 0, root_check: false, pspace_preconditioner: false },
    )
}

/// As [`solve_at_orbitals`], optionally with the `S^2` penalty of
/// [`super::spin_penalty`] in the CI solver, or in spin-adapted CSFs
/// (`ci.basis = Csf`; the penalty's `target_spin`, else `S = |M_s|`, is the
/// spin, and the shift itself is not used); start and root check as `ci`
/// says ([`super::ci_solve`]).
#[allow(clippy::too_many_arguments)]
pub fn solve_at_orbitals_with(
    molecular_orbitals: &Array2<f64>,
    core_hamiltonian: &Array2<f64>,
    nuclear_repulsion_energy: f64,
    ao_eris: &dyn CasscfIntegralSource,
    active_space: &AbInitioCasciActiveSpace,
    occupied_orbitals: usize,
    ci_options: &CasciOptions,
    max_memory_mb: usize,
    n_roots: usize,
    low_memory: bool,
    spin_penalty: Option<SpinPenalty>,
    guess: Option<&Array2<f64>>,
    fused: bool,
    ci: CiMethod,
) -> Result<ActiveSpaceAtOrbitals> {
    let prepared = super::orbital_integrals::prepare(
        molecular_orbitals,
        core_hamiltonian,
        nuclear_repulsion_energy,
        ao_eris,
        active_space,
        occupied_orbitals,
        max_memory_mb,
        fused,
    )?;
    let inactive = prepared.inactive.clone();
    let active = prepared.active.clone();
    let transformation_seconds = prepared.seconds;
    let core_energy = prepared.integrals.core_energy;
    let ci_start = std::time::Instant::now();
    // The direct Hamiltonian, not the shared CASCI solver: a macro-iteration
    // solves this tens of times, and the shared solver evaluates every matrix
    // element through the general operator-string machinery.
    let projection = 0.5 * (prepared.integrals.n_alpha as f64 - prepared.integrals.n_beta as f64);
    let target_spin = spin_penalty.and_then(|p| p.target_spin).unwrap_or(projection.abs());
    let penalty = if ci.basis == CiBasis::Csf { None } else { spin_penalty };
    let (solved, _) = solve_ci(
        &prepared.integrals,
        n_roots,
        low_memory,
        ci_options.davidson.clone(),
        ci,
        penalty,
        target_spin,
        guess,
    )?;
    let spin = SpinSquared::new(
        prepared.integrals.n_orbitals,
        prepared.integrals.n_alpha,
        prepared.integrals.n_beta,
    )?;
    let spin_squared: Vec<f64> = (0..solved.vectors.ncols())
        .map(|root| spin.expectation(&solved.vectors.column(root).to_vec()))
        .collect();
    let ci_seconds = ci_start.elapsed().as_secs_f64();
    let energy = *solved
        .energies
        .first()
        .ok_or_else(|| anyhow::anyhow!("CI returned no states"))?;
    Ok(ActiveSpaceAtOrbitals {
        ci_vectors: solved.vectors,
        state_energies: solved.energies,
        determinants: solved.determinants,
        inactive,
        active,
        core_energy,
        energy,
        transformation_seconds,
        ci_seconds,
        spin_squared,
        blocks: Vec::new(),
        integrals: prepared.orbital,
    })
}
