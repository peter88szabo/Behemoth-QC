//! Low-spin restricted open-shell Kohn--Sham (ROKS) for spin-purified states.
//!
//! This is the *spin-purified* sense of "ROKS", not high-spin restricted
//! open-shell KS (where one determinant is already a spin eigenfunction) and
//! not broken-symmetry UKS. A single common set of restricted spatial orbitals
//! is optimized directly for a multiplet energy built as a fixed weighted sum
//! of determinant ("microstate") energies. For the central two-open-orbital
//! singlet that is
//!
//! ```text
//!   E_S = 2 E_M - E_T
//! ```
//!
//! with `M` the mixed determinant and `T` the `M_S = 1` triplet, *both
//! evaluated from the same spatial orbitals*. Running two independent UKS
//! optimizations and then combining their energies is projected Delta-SCF, a
//! different method.
//!
//! # Layering
//!
//! - [`spec`] holds only the combinatorics: which determinants enter and with
//!   what weights (the Schulte--Frank construction, generated rather than
//!   table-copied). It needs no integrals and is tested directly against the
//!   published coefficients.
//! - The evaluator (added on top of this module) turns a common orbital matrix
//!   into microstate spin densities, calls the existing UKS builder once per
//!   microstate *at fixed density*, and combines the results into the ROKS
//!   energy, the shell-specific generalized Fock matrices, and the exact
//!   orbital gradient.
//! - Solvers consume that evaluator through one interface, so agreement between
//!   independent solvers at a stationary point is a real test rather than a
//!   tautology.
//!
//! # Invocation
//!
//! The CLI-facing method is **LowSpin-ROKS** (`--method lowspin-roks`), one
//! method with three interchangeable *engines* selected via `--roks-solver`
//! ([`solver_choice::RoksSolver`]), not three different methods:
//!
//! - **sgm** — [`minimize_square_gradient`] ([`sgm`]). The dependency-free
//!   correctness reference; no operator choice, no state tracking, but
//!   needs 100+ iterations on a real molecule.
//! - **gfdiis** (the default) — [`solve_generalized_fock_diis`]
//!   ([`generalized_fock_diis`]). The fast production path: 6-10 iterations
//!   on the O2 validation case versus SGM's 150+.
//! - **bfgs** — [`minimize_energy_via_bfgs`] ([`bfgs`]). A third,
//!   algorithmically unrelated engine kept only for cross-validation; the
//!   notes flag direct energy minimization as unsafe alone, so this one
//!   reports [`bfgs::BfgsSolution::collapsed`] explicitly rather than being
//!   trusted as a production path.
//!
//! [`solver_choice::solve`] dispatches on the selected engine through one
//! call, so a caller (the CLI, or any other code in this crate) does not
//! need to know ahead of time which of the three `*Options` structs is live.
//!
//! All three engines solve the same stationarity condition and are validated
//! against each other on the O2 `X^3(Sigma_g^-) -> a^1(Delta_g)` gap; see
//! `IMPLEMENTATION_AND_VALIDATION_REPORT.md` in this directory for the full
//! report (algorithms, bugs found and fixed, and the O2 numbers).
//!
//! # References
//!
//! - I. Frank, J. Hutter, D. Marx, M. Parrinello, J. Chem. Phys. 108, 4060
//!   (1998) — the original low-spin ROKS formulation.
//! - T. Kowalczyk, T. Tsuchimochi, P.-T. Chen, L. Top, T. Van Voorhis,
//!   J. Chem. Phys. 138, 164101 (2013) — unified generalized-Fock SCF form,
//!   implemented as ROKS-GFDIIS.
//! - M. Schulte, I. Frank, Chem. Phys. 373, 283 (2010) — `N` unpaired
//!   electrons, the general weighted-microstate construction used by [`spec`].
//! - D. Hait, M. Head-Gordon, J. Chem. Theory Comput. 16, 1699 (2020) —
//!   square-gradient minimization, implemented as ROKS-SGM and used as the
//!   correctness reference because an excited-state stationary point is
//!   generally a *saddle* of the orbital energy, so ordinary energy
//!   minimization is not globally safe. Direct BFGS on the energy (ROKS-BFGS)
//!   is the unsafe alternative the notes describe and reject in favor of SGM.

pub mod bfgs;
pub mod context;
pub mod evaluator;
pub mod generalized_fock_diis;
pub mod hf_context;
pub mod sgm;
pub mod solver_choice;
pub mod spec;

#[cfg(test)]
mod test_surrogate;

#[cfg(all(test, feature = "libxc"))]
mod o2_delta_g;

#[cfg(all(test, feature = "libxc"))]
mod o2_delta_g_bfgs;

#[cfg(all(test, feature = "libxc"))]
mod o2_delta_g_gfdiis;

#[cfg(test)]
mod o2_delta_g_rohf;

pub use bfgs::{minimize_energy_via_bfgs, BfgsIteration, BfgsOptions, BfgsSolution};
pub use context::RoksContext;
pub use evaluator::{
    assemble, microstate_densities, nonredundant_pairs, orbital_gradient, rotation_from_step,
    shell_focks, MicrostateBuild, OrbitalGradientEntry, RoksEvaluation,
};
pub use generalized_fock_diis::{
    ground_state_overlap, solve_generalized_fock_diis, GfDiisIteration, GfDiisOptions,
    GfDiisSolution, StateTracking,
};
pub use hf_context::RohfContext;
pub use sgm::{minimize_square_gradient, SgmIteration, SgmOptions, SgmSolution};
pub use solver_choice::{solve, RoksSolver, RoksSolverOptions, RoksSolverSolution};
pub use spec::{Microstate, RoksStateSpec, ShellClass};
