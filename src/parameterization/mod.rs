//! xTB parameter-fitting scaffolding.
//!
//! This module maps dimensionless optimizer variables onto cloned `XtbParams`,
//! evaluates deterministic fitting losses, and keeps optimizer plumbing outside
//! the Hamiltonian implementation.

pub mod active_parameters;
pub mod bobyqa;
pub mod dataset;
pub mod loss;
pub mod objective;

pub use active_parameters::{
    build_params_from_u, ActiveParam, AtomicParamName, Element, GlobalParamName, PairParamName,
    ParameterTransform, ScaledActiveParam,
};
pub use bobyqa::{run_bobyqa_fit, BobyqaSettings, FitResult};
pub use dataset::{
    EnergyResult, FitStructure, ForceBlock, PathPoint, ReactionCase, ReactionFamily, ReferenceData,
};
pub use loss::{robust_loss, CaseLossReport, EnergyEvaluator, LossWeights};
pub use objective::{objective_value, FitContext, FitSettings};

pub const CHO_PARAMETERIZATION_SEED_JSON: &str =
    "parameters/xtb/gfn1_cho_parameterization_seed.json";

pub const CHONCLS_PARAMETERIZATION_SEED_JSON: &str =
    "parameters/xtb/gfn1_choncls_parameterization_seed.json";
