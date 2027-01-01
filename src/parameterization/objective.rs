use anyhow::Result;

use crate::hamiltonian::xtb_hamiltonian::XtbParams;

use super::active_parameters::{build_params_from_u, ScaledActiveParam};
use super::dataset::ReactionCase;
use super::loss::{evaluate_total_loss, EnergyEvaluator, LossWeights};

#[derive(Debug, Clone)]
pub struct FitSettings {
    pub fail_penalty: f64,
    pub sigma_barrier: f64,
    pub sigma_reaction: f64,
    pub sigma_path: f64,
    pub sigma_force: f64,
    pub sigma_gradient: f64,
    pub robust_delta: f64,
    pub lambda_prior: f64,
    pub use_parallel: bool,
}

impl Default for FitSettings {
    fn default() -> Self {
        Self {
            fail_penalty: 1.0e8,
            sigma_barrier: 1.0,
            sigma_reaction: 2.0,
            sigma_path: 2.0,
            sigma_force: 1.0e-3,
            sigma_gradient: 1.0e-3,
            robust_delta: 2.0,
            lambda_prior: 1.0,
            use_parallel: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FitContext {
    pub grimme_params: XtbParams,
    pub active_map: Vec<ScaledActiveParam>,
    pub database: Vec<ReactionCase>,
    pub weights: LossWeights,
    pub settings: FitSettings,
    pub eval_counter: usize,
    pub best_loss: f64,
    pub best_u: Vec<f64>,
}

impl FitContext {
    pub fn new(
        grimme_params: XtbParams,
        active_map: Vec<ScaledActiveParam>,
        database: Vec<ReactionCase>,
    ) -> Self {
        let n = active_map.len();
        Self {
            grimme_params,
            active_map,
            database,
            weights: LossWeights::default(),
            settings: FitSettings::default(),
            eval_counter: 0,
            best_loss: f64::INFINITY,
            best_u: vec![0.0; n],
        }
    }

    pub fn initial_u(&self) -> Vec<f64> {
        vec![0.0; self.active_map.len()]
    }
}

pub fn objective_value<E: EnergyEvaluator>(
    ctx: &mut FitContext,
    evaluator: &E,
    u: &[f64],
) -> Result<f64> {
    ctx.eval_counter += 1;
    let params = build_params_from_u(&ctx.grimme_params, &ctx.active_map, u)?;
    let loss = evaluate_total_loss(&params, ctx, evaluator, u);
    let finite_loss = if loss.is_finite() {
        loss
    } else {
        ctx.settings.fail_penalty
    };

    if finite_loss < ctx.best_loss {
        ctx.best_loss = finite_loss;
        ctx.best_u = u.to_vec();
    }

    Ok(finite_loss)
}
