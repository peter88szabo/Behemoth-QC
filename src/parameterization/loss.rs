use crate::hamiltonian::xtb_hamiltonian::XtbParams;

use super::dataset::{EnergyResult, FitStructure, ReactionCase, ReactionFamily};
use super::objective::FitContext;

const HARTREE_TO_KCAL_MOL: f64 = 627.509474;

pub trait EnergyEvaluator {
    fn single_point(
        &self,
        structure: &FitStructure,
        params: &XtbParams,
    ) -> anyhow::Result<EnergyResult>;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LossWeights {
    pub barrier: f64,
    pub reaction: f64,
    pub path: f64,
    pub force: f64,
    pub stationarity: f64,
    pub prior: f64,
}

impl Default for LossWeights {
    fn default() -> Self {
        Self {
            barrier: 1.0,
            reaction: 0.35,
            path: 0.0,
            force: 0.0,
            stationarity: 0.0,
            prior: 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CaseLossReport {
    pub id: String,
    pub family: ReactionFamily,
    pub barrier_loss: f64,
    pub reaction_loss: f64,
    pub path_loss: f64,
    pub force_loss: f64,
    pub stationarity_loss: f64,
    pub fail_loss: f64,
    pub total: f64,
}

pub fn robust_loss(r: f64, delta: f64) -> f64 {
    let a = r.abs();
    if a <= delta {
        r * r
    } else {
        2.0 * delta * a - delta * delta
    }
}

pub fn evaluate_case<E: EnergyEvaluator>(
    case: &ReactionCase,
    params: &XtbParams,
    ctx: &FitContext,
    evaluator: &E,
) -> CaseLossReport {
    let mut report = CaseLossReport {
        id: case.id.clone(),
        family: case.family,
        barrier_loss: 0.0,
        reaction_loss: 0.0,
        path_loss: 0.0,
        force_loss: 0.0,
        stationarity_loss: 0.0,
        fail_loss: 0.0,
        total: 0.0,
    };

    report.barrier_loss = ctx.weights.barrier * case_barrier_loss(case, params, ctx, evaluator);
    report.reaction_loss = ctx.weights.reaction * case_reaction_loss(case, params, ctx, evaluator);
    report.path_loss = ctx.weights.path * case_path_loss(case, params, ctx, evaluator);

    report.total = report.barrier_loss
        + report.reaction_loss
        + report.path_loss
        + report.force_loss
        + report.stationarity_loss
        + report.fail_loss;
    report
}

pub fn evaluate_total_loss<E: EnergyEvaluator>(
    params: &XtbParams,
    ctx: &FitContext,
    evaluator: &E,
    u: &[f64],
) -> f64 {
    let case_loss = ctx
        .database
        .iter()
        .map(|case| evaluate_case(case, params, ctx, evaluator).total)
        .sum::<f64>();
    case_loss + ctx.settings.lambda_prior * ctx.weights.prior * grimme_prior_loss(ctx, u)
}

pub fn grimme_prior_loss(ctx: &FitContext, u: &[f64]) -> f64 {
    ctx.active_map
        .iter()
        .zip(u.iter())
        .map(|(active, &x)| active.prior_weight * x * x)
        .sum()
}

fn case_barrier_loss<E: EnergyEvaluator>(
    case: &ReactionCase,
    params: &XtbParams,
    ctx: &FitContext,
    evaluator: &E,
) -> f64 {
    let Some(reference) = case.reference.barrier_kcal else {
        return 0.0;
    };
    let Some(ts) = case.ts.as_ref() else {
        return ctx.settings.fail_penalty;
    };
    let Some(e_ts) = finite_energy(ts, params, evaluator) else {
        return ctx.settings.fail_penalty;
    };
    let Some(e_reactants) = sum_energies(&case.reactants, params, evaluator) else {
        return ctx.settings.fail_penalty;
    };

    let predicted = (e_ts - e_reactants) * HARTREE_TO_KCAL_MOL;
    let residual = (predicted - reference) / ctx.settings.sigma_barrier;
    case.weight * robust_loss(residual, ctx.settings.robust_delta)
}

fn case_reaction_loss<E: EnergyEvaluator>(
    case: &ReactionCase,
    params: &XtbParams,
    ctx: &FitContext,
    evaluator: &E,
) -> f64 {
    let Some(reference) = case.reference.reaction_energy_kcal else {
        return 0.0;
    };
    let Some(e_products) = sum_energies(&case.products, params, evaluator) else {
        return ctx.settings.fail_penalty;
    };
    let Some(e_reactants) = sum_energies(&case.reactants, params, evaluator) else {
        return ctx.settings.fail_penalty;
    };

    let predicted = (e_products - e_reactants) * HARTREE_TO_KCAL_MOL;
    let residual = (predicted - reference) / ctx.settings.sigma_reaction;
    case.weight * robust_loss(residual, ctx.settings.robust_delta)
}

fn case_path_loss<E: EnergyEvaluator>(
    case: &ReactionCase,
    params: &XtbParams,
    ctx: &FitContext,
    evaluator: &E,
) -> f64 {
    if case.path_points.is_empty() {
        return 0.0;
    }
    let Some(e_reactants) = sum_energies(&case.reactants, params, evaluator) else {
        return ctx.settings.fail_penalty;
    };

    let mut total = 0.0;
    let mut n = 0usize;
    for point in &case.path_points {
        let Some(reference) = point.reference_delta_kcal else {
            continue;
        };
        let Some(e_point) = finite_energy(&point.structure, params, evaluator) else {
            return ctx.settings.fail_penalty;
        };
        let predicted = (e_point - e_reactants) * HARTREE_TO_KCAL_MOL;
        let residual = (predicted - reference) / ctx.settings.sigma_path;
        total += point.weight * robust_loss(residual, ctx.settings.robust_delta);
        n += 1;
    }

    if n == 0 {
        0.0
    } else {
        case.weight * total / n as f64
    }
}

fn sum_energies<E: EnergyEvaluator>(
    structures: &[FitStructure],
    params: &XtbParams,
    evaluator: &E,
) -> Option<f64> {
    let mut total = 0.0;
    for structure in structures {
        total += finite_energy(structure, params, evaluator)?;
    }
    Some(total)
}

fn finite_energy<E: EnergyEvaluator>(
    structure: &FitStructure,
    params: &XtbParams,
    evaluator: &E,
) -> Option<f64> {
    let result = evaluator.single_point(structure, params).ok()?;
    if result.converged && result.energy_hartree.is_finite() {
        Some(result.energy_hartree)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::robust_loss;

    #[test]
    fn huber_like_loss_is_quadratic_then_linear() {
        assert!((robust_loss(1.5, 2.0) - 2.25).abs() < 1.0e-12);
        assert!((robust_loss(3.0, 2.0) - 8.0).abs() < 1.0e-12);
    }
}
