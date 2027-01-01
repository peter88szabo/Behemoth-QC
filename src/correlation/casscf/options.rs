//! Settings and per-stage timings for a CASSCF calculation.

use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;

use super::spin_blocks::SpinBlock;
use super::stability::{StabilityAction, StabilityAlgorithm};
use super::spin_penalty::SpinPenalty;

/// Which CI solver drives the configuration-interaction half.
///
/// The three differ only in how the eigenproblem is solved, never in the
/// answer, so this is a cost decision rather than a model one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CiBackend {
    /// Dense diagonalisation. Exact, and only for small spaces or validation.
    Dense,
    /// Davidson with a growing expansion space.
    #[default]
    Davidson,
    /// Van Lenthe and Pulay's fixed-subspace recursion,
    /// [`crate::numeric::davidson_lowmem`].
    ///
    /// Holds a few vectors per root instead of an expansion space, which is
    /// roughly a factor of five on the CI vector — about one `(n,n)` step of
    /// active space. It converges roots **one at a time** with deflation, so
    /// for state-averaged CASSCF the cost scales with the number of states and
    /// plain Davidson is usually the better choice.
    LowMemory,
}

/// The many-electron basis the CI vector is expanded in.
///
/// Both give the same energies for a state of the requested spin; they differ
/// in whether a root of another spin can appear at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CiBasis {
    /// Slater determinants of one `M_s` sector ([`super::ci`]). Every spin
    /// with `S >= |M_s|` is present, so a singlet calculation can return a
    /// triplet unless the `S^2` shift ([`SpinPenalty`]) pushes it up.
    Determinants,
    /// Spin-adapted configuration state functions of the requested spin
    /// ([`super::ci_csf`], OpenMolcas-style): exact `S^2`, no shift needed,
    /// a smaller CI space; sigma is still formed in determinants. The
    /// default since 2026-10-02 (user decision): same energies, faster CI,
    /// no wrong-spin roots.
    #[default]
    Csf,
}

/// How the CI is solved: the basis, the start, and the missed-root check
/// ([`super::ci_solve`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CiMethod {
    pub basis: CiBasis,
    /// Functions in the explicit P-space Hamiltonian whose eigenvectors start
    /// a cold Davidson solve ([`super::ci_guess`]); 0 = unit vectors on the
    /// lowest diagonal elements (the earlier start).
    pub pspace: usize,
    /// After a cold solve, probe for a root the start vectors missed
    /// ([`super::ci_root_probe`]); after the optimisation, re-solve the CI
    /// cold at the final orbitals and re-optimise if lower roots appear
    /// ([`super::root_check`]).
    pub root_check: bool,
    /// CSF CI: precondition Davidson with the explicit P-space block
    /// ([`super::ci_pspace_precondition`]) instead of the diagonal alone.
    pub pspace_preconditioner: bool,
}

/// Which rule turns the orbital gradient into a step.
///
/// All three converge to the same stationary point; they differ only in how
/// many macro-iterations that takes, and the ordering between them depends on
/// the size of the rotation space rather than on the molecule. See
/// [`crate::correlation::casscf::orbital_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrbitalSolver {
    /// Limited-memory BFGS re-anchored on the analytic Hessian diagonal every
    /// cycle, with a line search. The default until 2026-09-30; on propenal
    /// CAS(6,6)/cc-pVDZ it needs 63 macro-iterations, 25 of them crossing a
    /// saddle region its diagonal metric cannot see.
    LimitedMemoryBfgs,
    /// Dense BFGS seeded from the analytic diagonal. Accumulates off-diagonal
    /// curvature, which pays while the rotation space is small.
    Bfgs,
    /// Preconditioned descent with DIIS extrapolation on the accumulated
    /// rotation.
    ///
    /// **Experimental: does not converge on propenal/cc-pVDZ CAS(6,6) within
    /// 100 macro-iterations.** The obstacle is structural rather than a bug in
    /// the extrapolation. DIIS is not a descent method -- it raises the energy
    /// on individual iterations by design -- while the driver's line search
    /// accepts a step only if the energy falls and otherwise substitutes
    /// steepest descent, which discards exactly the extrapolation that makes
    /// DIIS worth having. Fixing it means letting this solver own its iterate
    /// and bypass the line search, which changes the driver's contract for all
    /// three solvers and has not been done.
    Diis,
    /// Trust-region Newton in a Davidson subspace of exact orbital-Hessian
    /// products (MRCC's default `AugHessG`). Owns its iterate: driven by
    /// [`crate::correlation::casscf::driver_trust_region`], no line search.
    ///
    /// Fewest macro-iterations: propenal CAS(6,6)/cc-pVDZ in 16, to the same
    /// solution as PySCF's `newton()` (17); PySCF's default CIAH needs 155 at
    /// matched thresholds. Each iteration costs ~9 Hessian products, so it is
    /// not the fastest in wall time.
    TrustRegionNewton,
    /// Augmented-Hessian step (PySCF CIAH / Psi4 AH), capped at the radius.
    AugmentedHessian,
    /// Preconditioned truncated CG in a trust region (Steihaug-Toint), with
    /// exact Hessian products (PyBEST's step search on the true Hessian).
    SteihaugCg,
    /// OpenMolcas super-CI without the quasi-Newton correction (`NOQUne`).
    SuperCi,
    /// OpenMolcas super-CI with its BFGS correction (`QUNE`, OpenMolcas's
    /// default). One CI solve per macro-iteration, every step accepted.
    ///
    /// The default: fastest in wall time (propenal CAS(6,6)/cc-pVDZ 6.1 s on
    /// 4 threads, 45 iterations, against 27 s for the old line-search L-BFGS),
    /// and it reaches the lowest solution found there, -190.8836667 Eh,
    /// 8.2 mEh below the one the Hessian-based solvers stop at. CASSCF is
    /// variational, so the lower solution is the better one.
    #[default]
    SuperCiQuasiNewton,
}

impl OrbitalSolver {
    /// Whether this strategy runs under the trust-region driver rather than
    /// the line-search one.
    pub fn owns_iterate(self) -> bool {
        matches!(
            self,
            Self::TrustRegionNewton
                | Self::AugmentedHessian
                | Self::SteihaugCg
                | Self::SuperCi
                | Self::SuperCiQuasiNewton
        )
    }
}

/// How the orbital Hessian-vector product is differentiated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HessianProductScheme {
    /// Two gradients per product, error `O(h^2)`.
    Central,
    /// One gradient per product (the base gradient is already known),
    /// error `O(h)`. The default: on propenal CAS(6,6)/cc-pVDZ it takes the
    /// same 16 macro-iterations and 148 products as `Central` and reaches the
    /// same energy to 1e-11, in 14 s instead of 37 s. The error only perturbs
    /// the step, never the gradient that decides convergence.
    #[default]
    Forward,
    /// CI-relaxed products (orbital-CI coupled second-order step) from the
    /// analytic CI response ([`super::relaxed_hessian_product`]); single
    /// state only, otherwise `Forward`.
    Relaxed,
}

/// Settings for a CASSCF calculation.
#[derive(Debug, Clone)]
pub struct CasscfOptions {
    pub active_space: AbInitioCasciActiveSpace,
    /// Options passed through to the CI solver.
    pub ci: CasciOptions,
    pub backend: CiBackend,
    /// Determinants (default) or spin-adapted CSFs. With `Csf` the `S^2`
    /// penalty is not used: the CI space contains only the requested spin.
    pub ci_basis: CiBasis,
    /// P-space size for cold CI starts ([`CiMethod::pspace`]); default 400.
    pub ci_pspace: usize,
    /// Missed-root checks ([`CiMethod::root_check`]); default on.
    pub ci_root_check: bool,
    /// P-space preconditioner of the CSF CI ([`CiMethod::pspace_preconditioner`]).
    pub ci_pspace_preconditioner: bool,
    pub max_iterations: usize,
    /// Convergence on the largest orbital-gradient element.
    pub gradient_threshold: f64,
    /// Convergence on the energy change between macro-iterations.
    pub energy_threshold: f64,
    /// Largest single rotation angle accepted in one step.
    pub max_rotation: f64,
    pub max_memory_mb: usize,
    /// Which orbital solver drives the macro-iteration.
    pub orbital_solver: OrbitalSolver,
    /// `(step, gradient change)` pairs kept by the limited-memory solver, and
    /// the DIIS subspace size. Ignored by the dense solver.
    pub orbital_history: usize,
    /// Weights of the CI roots entering the density matrices.
    ///
    /// One entry of 1.0 is ordinary ground-state CASSCF. More than one entry
    /// is state-averaged CASSCF; the weights must sum to one and the CI solver
    /// must be asked for at least that many roots.
    pub state_weights: Vec<f64>,
    /// Number of the lowest inactive orbitals kept frozen (not rotated).
    ///
    /// Default 0: every orbital is optimised, as in PySCF (`frozen = None`)
    /// and OpenMolcas (`FROZen` 0), so reference comparisons stay like for
    /// like. Resolve a policy with
    /// [`crate::correlation::frozen_core::FrozenCorePolicy::frozen_occupied`]
    /// (`auto` = the NWChem/PyBEST chemical core). Freezing removes the stiff
    /// core rotations from the optimisation; the energy changes by the small
    /// core relaxation the frozen orbitals would otherwise have had.
    pub frozen_core: usize,
    /// `S^2` level shift in the CI solver (PySCF `fix_spin_`). `None` (the
    /// default) leaves the determinant CI free to return any spin with the
    /// requested `M_s`; set it for state-averaged calculations, where a
    /// wrong-spin root would otherwise be averaged in silently.
    pub spin_penalty: Option<SpinPenalty>,
    /// State averaging over several multiplicities (ORCA `mult`/`nroots`/
    /// `bweight`). Empty (the default): one block in the reference's own
    /// `M_s`, weighted by `state_weights`. When set, it replaces
    /// `state_weights`, and each block's CI carries the `S^2` penalty
    /// (`spin_penalty`'s shift, or 0.2 Eh).
    pub spin_blocks: Vec<SpinBlock>,
    /// Start each CI solve from the CI vectors at the previous accepted
    /// orbitals rather than from diagonal unit vectors (PySCF's `ci0`). The
    /// orbitals move by a bounded rotation per step, so the previous vectors
    /// are already close. On by default; off reproduces the cold start.
    pub ci_warm_start: bool,
    /// After convergence, check the lowest CI-relaxed orbital-Hessian
    /// eigenvalue ([`super::stability`]); `Restart` (the default) also
    /// leaves saddle points for the minimum below them.
    pub stability: StabilityAction,
    /// How the stability check finds the lowest CI-relaxed eigenvalue
    /// ([`super::stability::StabilityAlgorithm`]); `Relative` by default.
    pub stability_algorithm: StabilityAlgorithm,
    /// Follow the weighted CI roots by overlap between iterations instead of
    /// taking the lowest ones ([`super::root_tracking`]). Off by default;
    /// turn it on for unequal weights or state-specific excited states.
    pub root_tracking: bool,
    /// After convergence, diagonalise the Fock matrix within the inactive and
    /// virtual blocks ([`super::canonicalise`]). On by default, as in PySCF.
    pub canonicalise: bool,
    /// With `canonicalise`, also rotate the active orbitals to natural
    /// orbitals and re-solve the CI there. On by default.
    pub natural_orbitals: bool,
    /// After canonicalisation, rotate each set of degenerate inactive or
    /// virtual orbitals to a fixed, reproducible basis
    /// ([`super::degenerate_convention`]), so SC-NEVPT2 on top does not change
    /// with the thread count. On by default.
    pub fix_degenerate_orbitals: bool,
    /// Converge each CI solve only to `0.1 x` the current largest orbital
    /// gradient (between the Davidson tolerance and 1e-4) instead of always
    /// to the Davidson tolerance: the energy error goes as the residual
    /// squared and the gradient's as the residual, so neither limits the
    /// macro-iterations. The final natural-orbital CI keeps the full
    /// tolerance. On by default.
    pub adaptive_ci_tolerance: bool,
    /// CI-relaxed Hessian products for the stability check from a CI
    /// linear-response solve ([`super::relaxed_hessian_product`]) instead of
    /// a CI re-solve per product; single-state CASSCF only. Off by default:
    /// measured 1.45x slower on naphthalene CAS(10,10) (two gradients and a
    /// transition-density build per product, and as many sigma builds in the
    /// CG response as the warm-started re-solve needs), same final energy.
    pub analytic_relaxed_hessian: bool,
    /// Build the inactive Fock and `(n v|w x)` once per set of orbitals and
    /// take both the CI Hamiltonian and the gradient from them
    /// ([`super::orbital_integrals`]). On by default; off is the separate
    /// CASCI transform.
    pub fused_integrals: bool,
    /// Initial trust radius of the second-order strategies (2-norm of the
    /// packed step; the preconditioner norm for Steihaug CG).
    pub trust_radius: f64,
    /// Largest trust radius the second-order strategies may grow to.
    pub trust_radius_max: f64,
    pub hessian_product: HessianProductScheme,
    pub verbosity: u8,
}

impl Default for CasscfOptions {
    fn default() -> Self {
        Self {
            active_space: AbInitioCasciActiveSpace::new(Vec::new()),
            ci: CasciOptions::default(),
            backend: CiBackend::default(),
            ci_basis: CiBasis::default(),
            ci_pspace: super::ci_guess::DEFAULT_PSPACE,
            ci_root_check: true,
            ci_pspace_preconditioner: true,
            max_iterations: 100,
            gradient_threshold: 1.0e-5,
            energy_threshold: 1.0e-9,
            max_rotation: 0.2,
            max_memory_mb: 4096,
            orbital_solver: OrbitalSolver::default(),
            orbital_history: 20,
            state_weights: vec![1.0],
            frozen_core: 0,
            spin_penalty: None,
            spin_blocks: Vec::new(),
            ci_warm_start: true,
            stability: StabilityAction::default(),
            stability_algorithm: StabilityAlgorithm::default(),
            root_tracking: false,
            canonicalise: true,
            natural_orbitals: true,
            fix_degenerate_orbitals: true,
            adaptive_ci_tolerance: true,
            analytic_relaxed_hessian: false,
            fused_integrals: true,
            trust_radius: 0.5,
            trust_radius_max: 1.5,
            hessian_product: HessianProductScheme::default(),
            verbosity: 1,
        }
    }
}

impl CasscfOptions {
    /// The CI settings as one value for the solvers.
    pub fn ci_method(&self) -> CiMethod {
        CiMethod {
            basis: self.ci_basis,
            pspace: self.ci_pspace,
            root_check: self.ci_root_check,
            pspace_preconditioner: self.ci_pspace_preconditioner,
        }
    }
}

/// Where the time went, per stage.
#[derive(Debug, Clone, Copy, Default)]
pub struct CasscfTimings {
    pub transformation_seconds: f64,
    pub ci_seconds: f64,
    pub density_seconds: f64,
    pub gradient_seconds: f64,
    /// Orbital-Hessian products (second-order strategies only).
    pub hessian_seconds: f64,
    pub hessian_products: usize,
    /// Transform + CI solves, including rejected and line-search trials.
    pub energy_evaluations: usize,
    /// The post-convergence stability analyses and saddle escapes
    /// (`casscf_stability`), included in `wall_seconds`.
    pub stability_seconds: f64,
    /// The cold CI solves of the final missed-root check
    /// ([`super::root_check`]), included in `wall_seconds`.
    pub root_check_seconds: f64,
    pub wall_seconds: f64,
}
