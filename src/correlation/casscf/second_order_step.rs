//! The interface for orbital strategies that own their iterate.
//!
//! [`super::orbital_step::OrbitalStep`] returns only a direction, and the
//! line-search driver decides how far to go. That contract cannot express
//! the strategies that cut the macro-iteration count:
//!
//! * a trust-region method must see the Hessian (through products), be told
//!   the radius, and report the energy change its model predicts, so the
//!   driver can compare it with what actually happened;
//! * OpenMolcas's super-CI accepts every step and lets the energy rise on an
//!   iteration, shrinking the next step instead, which a line search forbids.
//!
//! Strategies behind this trait are driven by
//! [`super::driver_trust_region`]. The line-search driver and its three
//! solvers are untouched.

use anyhow::Result;
use ndarray::Array2;

use super::rdm::ActiveSpaceRdms;
use super::rotation_space::RotationSpace;

/// `H x` for the orbital Hessian at the current point.
pub type HessianProduct<'a> = dyn FnMut(&[f64]) -> Result<Vec<f64>> + 'a;

/// What a strategy is told at the current orbitals.
pub struct StepRequest<'a> {
    /// Packed orbital gradient.
    pub gradient: &'a [f64],
    /// Analytic Hessian diagonal, **not** floored; strategies that need a
    /// positive preconditioner guard it themselves, since the sign is the
    /// information a level-shifted solver needs.
    pub diagonal: &'a [f64],
    /// Current trust radius, in the norm the strategy says it uses.
    pub radius: f64,
    /// Context the Hessian-product strategies ignore and the super-CI needs.
    pub context: StepContext<'a>,
}

/// The active-space state at the current orbitals.
pub struct StepContext<'a> {
    pub space: &'a RotationSpace,
    pub inactive: &'a [usize],
    pub active: &'a [usize],
    /// `F^I + F^A`, MO basis.
    pub combined_fock: &'a Array2<f64>,
    pub rdms: &'a ActiveSpaceRdms,
    /// Energy at the current orbitals.
    pub energy: f64,
}

/// How the driver should treat a proposed step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceptancePolicy {
    /// Compare actual with predicted energy change; reject and shrink the
    /// radius when the model fails.
    TrustRegion,
    /// Take the step whatever the energy does.
    Unconditional,
}

/// A proposed step and the quadratic model's view of it.
pub struct Proposal {
    pub step: Vec<f64>,
    /// `g . s`.
    pub gradient_along_step: f64,
    /// `s . H s`; zero for strategies without a Hessian model.
    pub curvature_along_step: f64,
    /// Whether the step was limited by the trust radius. The radius only
    /// grows after a successful step that was.
    pub on_boundary: bool,
    pub policy: AcceptancePolicy,
}

impl Proposal {
    /// Model energy change after scaling the step by `alpha`.
    pub fn predicted(&self, alpha: f64) -> f64 {
        alpha * self.gradient_along_step + 0.5 * alpha * alpha * self.curvature_along_step
    }
}

/// A rule for proposing a step at the current point.
pub trait SecondOrderStep {
    /// Propose a step. May be called several times at the same point with a
    /// smaller radius after a rejection; implementations should reuse what
    /// they built (Hessian products) rather than rebuilding it.
    fn propose(
        &mut self,
        request: &StepRequest,
        hessian: &mut HessianProduct,
    ) -> Result<Proposal>;

    /// The driver moved to a new point; anything tied to the old one is stale.
    fn new_point(&mut self) {}

    /// The step taken and the gradient change it produced, after acceptance.
    fn record(&mut self, _step: &[f64], _gradient_change: &[f64]) {}

    /// The energy change of an accepted step, for strategies that react to it.
    fn outcome(&mut self, _energy_change: f64) {}

    /// Name for the convergence banner.
    fn name(&self) -> &'static str;
}
