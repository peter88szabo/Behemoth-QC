//! Settings of a multireference AC calculation.

use super::acn::AcnOptions;
use super::pair_space::PairScreening;

/// What to compute and how the response space is screened.
#[derive(Debug, Clone)]
pub struct AcOptions {
    /// Which near-null metric pairs leave the response space. Default: GammCor's
    /// defaults (`ThrSelAct = 1e-8` relative active-active, `ThrQInact = 1e-4`,
    /// `ThrQVirt = 1e-7`), so results compare with the published AC literature.
    /// AC0 can depend on this at the 0.1 mEh level (N2 CAS(6,6)/cc-pVDZ:
    /// 0.31 mEh between `ThrQInact` 1e-2 and a bare metric bound); the
    /// screening and the number of dropped pairs are always reported.
    pub screening: PairScreening,
    /// Compute AC0 (the linearised integrand, analytically).
    pub ac0: bool,
    /// Compute ACn / AC1n to this order and frequency grid (`None`: skip).
    pub acn: Option<AcnOptions>,
    /// Compute ffAC0 (Tucholska, Guo, Pernal, JPCL 2024): phAC0 with its
    /// class-IIIa (vo)(aa) term replaced by the particle-particle one
    /// (`ffac0`). Needs `ac0`; costs a few GEMMs on top of it.
    pub ffac0: bool,
    /// Use the spin-orbital formulation even for a singlet root. Non-singlet roots always use it;
    /// for singlets it gives the spin-free energies (a validation switch).
    pub spin_orbital: bool,
    /// Absolute tolerance (Eh) on both final increments and the estimated
    /// geometric remainder, tested separately for ACn and AC1n.
    pub order_tolerance: f64,
    /// 0 silent, 1 summary and timings, 2 also the per-order and per-sector tables.
    pub verbosity: u8,
    /// Refuse to start when the estimated dense pair-space memory exceeds this.
    pub max_memory_mb: usize,
    /// Number of the lowest inactive orbitals (per spin) left out of the
    /// correlation: every ERPA pair touching one of them is skipped, as
    /// GammCor's `IFlCore = 0` with `NCORE = N`. They stay in the reference
    /// (energy, Fock operator, densities). Library default 0 (all-electron,
    /// GammCor's default `IFlCore = 1`); the input route defaults to the
    /// chemical core (`ac_frozen_core = auto`).
    pub frozen_core: usize,
}

impl Default for AcOptions {
    fn default() -> Self {
        Self {
            screening: PairScreening::gammcor(1.0e-8, 1.0e-4, 1.0e-7),
            ac0: true,
            acn: Some(AcnOptions::default()),
            ffac0: false,
            spin_orbital: false,
            order_tolerance: 1.0e-6,
            verbosity: 1,
            max_memory_mb: 8000,
            frozen_core: 0,
        }
    }
}
