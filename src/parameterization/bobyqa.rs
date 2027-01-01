use anyhow::{anyhow, bail, Result};
use nlopt::{Algorithm, Nlopt, Target};

use super::loss::EnergyEvaluator;
use super::objective::{objective_value, FitContext};

#[derive(Debug, Clone, PartialEq)]
pub struct BobyqaSettings {
    pub lower_bounds: Vec<f64>,
    pub upper_bounds: Vec<f64>,
    pub initial_step: Vec<f64>,
    pub xtol_rel: f64,
    pub ftol_rel: f64,
    pub maxeval: usize,
}

impl BobyqaSettings {
    pub fn scaled_defaults(n: usize) -> Self {
        Self {
            lower_bounds: vec![-1.0; n],
            upper_bounds: vec![1.0; n],
            initial_step: vec![0.10; n],
            xtol_rel: 1.0e-3,
            ftol_rel: 1.0e-4,
            maxeval: 200 + 20 * n,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitResult {
    pub best_loss: f64,
    pub best_u: Vec<f64>,
    pub evaluations: usize,
    pub status: String,
}

struct BobyqaUserData<E> {
    ctx: *mut FitContext,
    evaluator: *const E,
}

fn nlopt_objective<E: EnergyEvaluator>(
    u: &[f64],
    _gradient: Option<&mut [f64]>,
    data: &mut BobyqaUserData<E>,
) -> f64 {
    // NLopt calls this synchronously while run_bobyqa_fit owns both pointers.
    let (ctx, evaluator) = unsafe { (&mut *data.ctx, &*data.evaluator) };
    objective_value(ctx, evaluator, u).unwrap_or(ctx.settings.fail_penalty)
}

fn nlopt_result<T>(result: std::result::Result<T, nlopt::FailState>, action: &str) -> Result<T> {
    result.map_err(|err| anyhow!("{action}: {err:?}"))
}

/// BOBYQA entry point for the C/H/O parameterization project.
pub fn run_bobyqa_fit<E: EnergyEvaluator>(
    ctx: &mut FitContext,
    evaluator: &E,
    settings: &BobyqaSettings,
) -> Result<FitResult> {
    let n = ctx.active_map.len();
    validate_settings(n, settings)?;

    let mut u = ctx.initial_u();
    let user_data = BobyqaUserData {
        ctx: ctx as *mut FitContext,
        evaluator: evaluator as *const E,
    };
    let mut opt = Nlopt::new(
        Algorithm::Bobyqa,
        n,
        nlopt_objective::<E>,
        Target::Minimize,
        user_data,
    );

    nlopt_result(
        opt.set_lower_bounds(&settings.lower_bounds),
        "failed to set BOBYQA lower bounds",
    )?;
    nlopt_result(
        opt.set_upper_bounds(&settings.upper_bounds),
        "failed to set BOBYQA upper bounds",
    )?;
    nlopt_result(
        opt.set_initial_step(&settings.initial_step),
        "failed to set BOBYQA initial step",
    )?;
    nlopt_result(
        opt.set_xtol_rel(settings.xtol_rel),
        "failed to set BOBYQA xtol_rel",
    )?;
    nlopt_result(
        opt.set_ftol_rel(settings.ftol_rel),
        "failed to set BOBYQA ftol_rel",
    )?;
    nlopt_result(
        opt.set_maxeval(settings.maxeval as u32),
        "failed to set BOBYQA maxeval",
    )?;

    let status = match opt.optimize(&mut u) {
        Ok((status, _fmin)) => format!("{status:?}"),
        Err((status, _fval)) => format!("{status:?}"),
    };

    Ok(FitResult {
        best_loss: ctx.best_loss,
        best_u: ctx.best_u.clone(),
        evaluations: ctx.eval_counter,
        status,
    })
}

fn validate_settings(n: usize, settings: &BobyqaSettings) -> Result<()> {
    if settings.lower_bounds.len() != n
        || settings.upper_bounds.len() != n
        || settings.initial_step.len() != n
    {
        bail!("BOBYQA settings vector lengths must match active dimension {n}");
    }
    for i in 0..n {
        if settings.lower_bounds[i] > settings.upper_bounds[i] {
            bail!("lower bound exceeds upper bound for variable {i}");
        }
        if settings.initial_step[i] <= 0.0 {
            bail!("initial step must be positive for variable {i}");
        }
    }
    Ok(())
}
