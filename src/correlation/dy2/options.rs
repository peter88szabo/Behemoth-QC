use anyhow::{bail, Result};

use crate::numeric::memory::default_max_memory_mb;

/// Selects how the MP2-like energy denominators are constructed.
///
/// The three variants are genuinely different approximations rather than
/// convergence settings of one method, so the choice is recorded in the result
/// and printed. `HartreeFock` exists so that the dressed code path can
/// reproduce conventional MP2 through the same denominator interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenominatorModel {
    /// Canonical Hartree-Fock orbital energies.
    HartreeFock,

    /// One-shot Dyson map evaluated at the Hartree-Fock spectrum, giving the
    /// MP2-MP2 method.
    Mp2OneShot,

    /// Nonlinear diagonal Dyson roots, giving the DY2 method.
    Dyson2,
}

impl DenominatorModel {
    /// Returns the unambiguous method label printed in the output.
    pub fn label(self) -> &'static str {
        match self {
            Self::HartreeFock => "RHF-MP2 (undressed denominators)",
            Self::Mp2OneShot => "RHF-MP2-MP2 (one-shot dressed denominators)",
            Self::Dyson2 => "RHF-DY2 (nonlinear Dyson dressed denominators)",
        }
    }
}

/// Selects which orbitals receive a correlation-dressed one-particle energy.
///
/// This is a scope choice with large practical consequences, not a numerical
/// setting. The diagonal second-order self-energy is defined for every orbital,
/// occupied or virtual, but dressing all of them is *not* the variant that the
/// original work validated or that later applications use.
///
/// Surjan and Szabados (Int. J. Quantum Chem. 69, 713, 1998) distinguish a
/// restricted variant, `DY2-occ`, in which only (valence) occupied orbital
/// energies are shifted. Mochizuki (Chem. Phys. Lett. 472, 143, 2009), applying
/// DY2 to a range of molecules, states plainly that "the shifts for virtual
/// orbitals are not considered here by some reasons such as an increased
/// overestimation in correlation energies," and further restricts the shift to
/// outer-valence occupied orbitals above roughly -0.8 to -0.7 Hartree, leaving
/// deeper orbitals at their Hartree-Fock values.
///
/// This matters numerically as well as physically. A high-lying virtual orbital
/// sits inside a dense forest of two-particle-one-hole poles at
/// `eps_a + eps_b - eps_i`, whose count grows as `O * V^2`; in a polarized
/// double-zeta basis the pole spacing there becomes comparable to the shift
/// itself, so the principal root is no longer separable and the quasiparticle
/// weight collapses. Dressing those orbitals is what makes the nonlinear DY2
/// root search stagnate or cross poles, while the occupied-only variant stays
/// well conditioned.
///
/// Restricting the dressed set also removes the `ovvv` integral class from the
/// self-energy entirely, because the external index then never runs over
/// virtuals, which makes the occupied-only variants substantially cheaper as
/// well as better behaved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DressedOrbitalSelection {
    /// Dress every correlated occupied orbital and every virtual orbital.
    ///
    /// The broadest reading of the diagonal Dyson equation, and the scope
    /// implied by a literal transcription of the self-energy formula. It is
    /// retained because it is the formally complete choice and is useful for
    /// studying the method's own breakdown, but it is not recommended: it
    /// requires the expensive `ovvv` block, overestimates correlation energies,
    /// and routinely prevents the DY2 root search from converging.
    OccupiedAndVirtual,

    /// Dress only the correlated occupied orbitals: the `DY2-occ` variant.
    OccupiedOnly,

    /// Dress only outer-valence occupied orbitals whose Hartree-Fock energy is
    /// above `minimum_orbital_energy` Hartree, leaving deeper occupied
    /// orbitals undressed.
    ///
    /// This is the shipped default at -0.8 Hartree, matching the published
    /// protocol. Deep inner-valence orbitals sit far below the frontier and
    /// their `2h1p` poles at `eps_i + eps_j - eps_a` crowd their own root, so
    /// excluding them removes the last remaining source of root-branch
    /// ambiguity while changing the correlation energy only slightly.
    OuterValenceOccupied {
        /// Lower Hartree-Fock orbital-energy bound in Hartree, for example
        /// -0.8, as used in the 2009 application work.
        minimum_orbital_energy: f64,
    },
}

impl DressedOrbitalSelection {
    /// Returns the label printed alongside the method name.
    pub fn label(self) -> &'static str {
        match self {
            Self::OccupiedAndVirtual => "all occupied and virtual orbitals dressed",
            Self::OccupiedOnly => "occupied orbitals dressed (DY2-occ)",
            Self::OuterValenceOccupied { .. } => "outer-valence occupied orbitals dressed",
        }
    }
}

/// Root-solver strategy for the nonlinear DY2 quasiparticle equations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DysonRootSolver {
    /// Undamped mixed fixed point first, finite-eta continuation on failure.
    Automatic,

    /// Mixed fixed point only. A failure is reported instead of continued.
    FixedPoint,

    /// Finite-eta continuation from the first stage onwards.
    EtaContinuation,
}

/// Controls a closed-shell MP2-MP2 or DY2 calculation.
///
/// The fields up to `verbosity` mirror `Mp2Options` because both methods reuse
/// the canonical MP2 numerator contraction. The remaining fields configure the
/// diagonal second-order self-energy and the quasiparticle root solver, and are
/// ignored by the one-shot MP2-MP2 path, which performs no root search.
#[derive(Debug, Clone)]
pub struct Dy2Options {
    /// Maximum memory available to integral transformations in MiB.
    pub max_memory_mb: usize,

    /// Number of lowest-energy doubly occupied orbitals excluded from correlation.
    ///
    /// The same active occupied set is used in the self-energy, in the root
    /// selection, and in the final correlation-energy sum. Frozen orbitals
    /// receive no quasiparticle root because their shifts are never used.
    pub frozen_occupied_orbitals: usize,

    /// Smallest allowed absolute dressed double-excitation denominator in Hartree.
    pub denominator_tolerance: f64,

    /// Controls summary output. Zero is silent and one prints the full report.
    pub verbosity: u8,

    /// Maximum fixed-point iterations allowed at each continuation stage.
    pub max_iterations: usize,

    /// Convergence threshold on the largest quasiparticle-energy update in Hartree.
    pub step_tolerance: f64,

    /// Convergence threshold on the largest Dyson residual in Hartree.
    ///
    /// A small step alone is not sufficient near a pole or under heavy damping,
    /// so both this and `step_tolerance` must be satisfied.
    pub residual_tolerance: f64,

    /// Mixing factor for the damped fixed-point update, in the interval (0, 1].
    pub initial_mixing: f64,

    /// Descending imaginary-damping homotopy schedule, which must end at zero.
    ///
    /// Damping is a numerical continuation device for reaching the correct
    /// branch. The reported DY2 energy always comes from the final zero-damping
    /// solve, so no regularization survives into the result.
    pub eta_schedule: Vec<f64>,

    /// Smallest tolerated distance between a converged root and a self-energy pole.
    ///
    /// Roots closer than this are flagged rather than silently accepted, because
    /// a single Hartree-Fock orbital is then a poor model of that charged
    /// excitation.
    pub minimum_pole_distance: f64,

    /// Quasiparticle weight below which a root is reported as suspicious.
    pub low_z_warning: f64,

    /// Selects which orbitals receive a dressed one-particle energy.
    ///
    /// Defaults to the literature-validated occupied-only `DY2-occ` variant;
    /// see [`DressedOrbitalSelection`] for why dressing virtuals is both more
    /// expensive and much worse conditioned.
    pub dressed_orbitals: DressedOrbitalSelection,

    /// Selects the quasiparticle root-solver strategy.
    pub root_solver: DysonRootSolver,

    /// Accelerates the fixed-point iteration with Pulay/Anderson DIIS
    /// extrapolation over the joint vector of every solved orbital's
    /// damped-updated iterate and residual.
    ///
    /// The plain damped mixing of the original method converges only
    /// linearly and can stall well short of `residual_tolerance` on systems
    /// with a dense virtual manifold. DIIS is a modern robustness addition,
    /// not part of the 1998 theory: it changes the path to the root, never
    /// the converged root itself, and a candidate extrapolation is rejected
    /// in favor of the plain damped step if it is not finite, would move far
    /// outside the plain step's trust region, or does not actually reduce the
    /// largest residual over all orbitals once verified.
    ///
    /// Every orbital's diagonal Dyson equation is formally decoupled from
    /// every other orbital's, which suggests running DIIS as one independent
    /// scalar accelerator per orbital instead. That was tried and measured
    /// against this joint formulation on this crate's own benchmark set: the
    /// per-orbital version needed more self-energy passes and, on the same
    /// water/def2-SVP system where the joint version converges directly at
    /// zero damping, needed (and then still failed) finite-damping
    /// continuation. Each orbital's residual history is also only a scalar
    /// sequence, for which Pulay's commutator matrix is rank one beyond two
    /// points, i.e. underdetermined for any larger per-orbital subspace. The
    /// joint vector, whose commutator matrix is genuinely full rank, is kept
    /// as the shipped choice for that reason: decoupled-in-theory is not the
    /// same as better-in-practice for this particular rational, multi-pole
    /// self-energy, and the joint form is both simpler and empirically the
    /// one that helps.
    pub use_diis: bool,

    /// Number of past (iterate, residual) pairs retained for DIIS extrapolation.
    pub diis_subspace: usize,
}

impl Default for Dy2Options {
    fn default() -> Self {
        Self {
            max_memory_mb: default_max_memory_mb(),
            frozen_occupied_orbitals: 0,
            denominator_tolerance: 1.0e-12,
            verbosity: 1,
            max_iterations: 2000,
            step_tolerance: 1.0e-10,
            residual_tolerance: 1.0e-10,
            initial_mixing: 0.5,
            // Development schedule to be replaced by adaptive reduction once
            // the solver has been benchmarked broadly. It is a Behemoth
            // numerical default, not a prescription of the original theory.
            eta_schedule: vec![1.0e-1, 3.0e-2, 1.0e-2, 3.0e-3, 1.0e-3, 0.0],
            minimum_pole_distance: 1.0e-6,
            low_z_warning: 0.5,
            // The published production protocol: outer-valence occupied
            // orbitals only, with the -0.8 Hartree cut used in the 2009
            // application work. This is the only selection that converges for
            // every molecule in this crate's own benchmark set, and it is also
            // the cheapest and best conditioned. See DressedOrbitalSelection.
            dressed_orbitals: DressedOrbitalSelection::OuterValenceOccupied {
                minimum_orbital_energy: -0.8,
            },
            root_solver: DysonRootSolver::Automatic,
            use_diis: true,
            diis_subspace: 8,
        }
    }
}

impl Dy2Options {
    /// Validates numerical settings before any integral transformation begins.
    pub(super) fn validate(&self) -> Result<()> {
        if self.max_memory_mb == 0 {
            bail!("DY2 max_memory_mb must be greater than zero");
        }
        if !self.denominator_tolerance.is_finite() || self.denominator_tolerance <= 0.0 {
            bail!("DY2 denominator_tolerance must be finite and greater than zero");
        }
        if self.max_iterations == 0 {
            bail!("DY2 max_iterations must be greater than zero");
        }
        if !self.step_tolerance.is_finite() || self.step_tolerance <= 0.0 {
            bail!("DY2 step_tolerance must be finite and greater than zero");
        }
        if !self.residual_tolerance.is_finite() || self.residual_tolerance <= 0.0 {
            bail!("DY2 residual_tolerance must be finite and greater than zero");
        }
        if !self.initial_mixing.is_finite() || self.initial_mixing <= 0.0 {
            bail!("DY2 initial_mixing must be finite and greater than zero");
        }
        if self.initial_mixing > 1.0 {
            bail!("DY2 initial_mixing must not exceed one");
        }
        if !self.minimum_pole_distance.is_finite() || self.minimum_pole_distance <= 0.0 {
            bail!("DY2 minimum_pole_distance must be finite and greater than zero");
        }
        if !self.low_z_warning.is_finite() || self.low_z_warning < 0.0 || self.low_z_warning > 1.0 {
            bail!("DY2 low_z_warning must lie between zero and one");
        }
        if let DressedOrbitalSelection::OuterValenceOccupied {
            minimum_orbital_energy,
        } = self.dressed_orbitals
        {
            if !minimum_orbital_energy.is_finite() {
                bail!("DY2 outer-valence minimum_orbital_energy must be finite");
            }
        }
        if self.use_diis && self.diis_subspace < 2 {
            bail!("DY2 diis_subspace must be at least two when use_diis is enabled");
        }
        self.validate_eta_schedule()?;
        Ok(())
    }

    /// Requires a descending, nonnegative schedule whose final stage is undamped.
    fn validate_eta_schedule(&self) -> Result<()> {
        if self.eta_schedule.is_empty() {
            bail!("DY2 eta_schedule must contain at least the final zero stage");
        }
        if self.eta_schedule.iter().any(|eta| !eta.is_finite()) {
            bail!("DY2 eta_schedule values must all be finite");
        }
        if self.eta_schedule.iter().any(|eta| *eta < 0.0) {
            bail!("DY2 eta_schedule values must not be negative");
        }
        for window in self.eta_schedule.windows(2) {
            if window[1] >= window[0] {
                bail!("DY2 eta_schedule must decrease strictly toward zero");
            }
        }
        let final_eta = *self
            .eta_schedule
            .last()
            .expect("the schedule was checked to be nonempty");
        if final_eta != 0.0 {
            bail!(
                "DY2 eta_schedule must end at exactly zero so the reported roots are undamped, \
                 but it ends at {final_eta:.3e}"
            );
        }
        Ok(())
    }
}
