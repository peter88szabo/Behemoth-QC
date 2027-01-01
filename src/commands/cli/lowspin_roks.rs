//! CLI-facing tuning surface for `--method lowspin-roks`.
//!
//! One dedicated flag per tunable, mirroring `AbInitioScfOverrides`'s
//! `Option<T>`-per-field pattern in `mod.rs`: unset means "use the selected
//! engine's own default," not zero. `min_trust_radius` in particular exists
//! here because the SGM/BFGS engines' library defaults were tuned on a
//! noise-free surrogate and needed a smaller floor on a real molecule (see
//! `src/correlation/dft/lowspin_roks/IMPLEMENTATION_AND_VALIDATION_REPORT.md`)
//! -- exactly the kind of per-run tuning a CLI flag exists for.

use anyhow::{bail, Result};

use behemoth::correlation::dft::lowspin_roks::{RoksSolver, StateTracking};

#[derive(Debug, Clone, Default)]
pub(crate) struct LowspinRoksOverrides {
    pub(crate) max_iterations: Option<usize>,
    pub(crate) gradient_tolerance: Option<f64>,
    /// Shared with SGM and GFDIIS (both have a `Delta = ||g||^2` criterion
    /// checked in addition to `gradient_tolerance`); BFGS has no analogous
    /// field, so this is a no-op when `--roks-solver bfgs` is selected.
    pub(crate) square_gradient_tolerance: Option<f64>,

    pub(crate) sgm_finite_difference_step: Option<f64>,
    pub(crate) sgm_initial_trust_radius: Option<f64>,
    pub(crate) sgm_max_trust_radius: Option<f64>,
    pub(crate) sgm_min_trust_radius: Option<f64>,

    pub(crate) gfdiis_diis_history: Option<usize>,
    pub(crate) gfdiis_level_shift_closed_open: Option<f64>,
    pub(crate) gfdiis_level_shift_open_virtual: Option<f64>,
    pub(crate) gfdiis_level_shift_open_open: Option<f64>,
    pub(crate) gfdiis_shift_removal_gradient_threshold: Option<f64>,
    pub(crate) gfdiis_state_tracking: Option<StateTracking>,

    pub(crate) bfgs_initial_trust_radius: Option<f64>,
    pub(crate) bfgs_max_trust_radius: Option<f64>,
    pub(crate) bfgs_min_trust_radius: Option<f64>,
    pub(crate) bfgs_sufficient_decrease: Option<f64>,
    pub(crate) bfgs_curvature_floor: Option<f64>,
    pub(crate) bfgs_minimum_occupied_subspace_overlap: Option<f64>,
}

pub(crate) fn parse_roks_solver(value: &str) -> Result<RoksSolver> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "sgm" => Ok(RoksSolver::Sgm),
        "gfdiis" => Ok(RoksSolver::Gfdiis),
        "bfgs" => Ok(RoksSolver::Bfgs),
        other => bail!("unsupported --roks-solver `{other}`; use sgm, gfdiis, or bfgs"),
    }
}

pub(crate) fn parse_roks_state_tracking(value: &str) -> Result<StateTracking> {
    match value.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "imom" => Ok(StateTracking::Imom),
        "mom" => Ok(StateTracking::Mom),
        other => bail!("unsupported --roks-gfdiis-state-tracking `{other}`; use imom or mom"),
    }
}

/// Validates only the values the user actually supplied; an unset (`None`)
/// field is always valid since it falls back to the engine's own default.
pub(crate) fn validate_lowspin_roks_overrides(overrides: &LowspinRoksOverrides) -> Result<()> {
    if overrides.max_iterations == Some(0) {
        bail!("--roks-max-iterations must be at least 1");
    }
    for (value, flag) in [
        (overrides.gradient_tolerance, "--roks-gradient-tolerance"),
        (
            overrides.square_gradient_tolerance,
            "--roks-square-gradient-tolerance",
        ),
        (
            overrides.sgm_finite_difference_step,
            "--roks-sgm-finite-difference-step",
        ),
        (
            overrides.sgm_initial_trust_radius,
            "--roks-sgm-initial-trust-radius",
        ),
        (
            overrides.sgm_max_trust_radius,
            "--roks-sgm-max-trust-radius",
        ),
        (
            overrides.sgm_min_trust_radius,
            "--roks-sgm-min-trust-radius",
        ),
        (
            overrides.bfgs_initial_trust_radius,
            "--roks-bfgs-initial-trust-radius",
        ),
        (
            overrides.bfgs_max_trust_radius,
            "--roks-bfgs-max-trust-radius",
        ),
        (
            overrides.bfgs_min_trust_radius,
            "--roks-bfgs-min-trust-radius",
        ),
    ] {
        if value.is_some_and(|v| !(v > 0.0)) {
            bail!("{flag} must be positive");
        }
    }
    if overrides.gfdiis_diis_history == Some(0) {
        bail!("--roks-gfdiis-diis-history must be at least 1");
    }
    for (value, flag) in [
        (
            overrides.gfdiis_level_shift_closed_open,
            "--roks-gfdiis-level-shift-closed-open",
        ),
        (
            overrides.gfdiis_level_shift_open_virtual,
            "--roks-gfdiis-level-shift-open-virtual",
        ),
        (
            overrides.gfdiis_level_shift_open_open,
            "--roks-gfdiis-level-shift-open-open",
        ),
        (
            overrides.gfdiis_shift_removal_gradient_threshold,
            "--roks-gfdiis-shift-removal-gradient-threshold",
        ),
        (
            overrides.bfgs_curvature_floor,
            "--roks-bfgs-curvature-floor",
        ),
    ] {
        if value.is_some_and(|v| !v.is_finite() || v < 0.0) {
            bail!("{flag} must be finite and non-negative");
        }
    }
    if overrides
        .bfgs_sufficient_decrease
        .is_some_and(|v| !(v > 0.0 && v < 1.0))
    {
        bail!("--roks-bfgs-sufficient-decrease must be between 0 and 1");
    }
    if overrides
        .bfgs_minimum_occupied_subspace_overlap
        .is_some_and(|v| !(0.0..=1.0).contains(&v))
    {
        bail!("--roks-bfgs-minimum-occupied-subspace-overlap must be between 0 and 1");
    }
    Ok(())
}
