//! Class (0), `S_ij,rs`: two core holes, two virtual particles. MP2-like; no
//! active densities.
//!
//! `N = 4 w_ij w_rs [(ri|sj)^2 + (rj|si)^2 - (ri|sj)(rj|si)]`, `Q = 0`,
//! `E = -N / (eps_r + eps_s - eps_i - eps_j)`.

use anyhow::{ensure, Result};
use rayon::prelude::*;

use super::active_products::ActiveTensors;
use super::context::{add_parts, pair_weight, ClassParts, NevptContext};

pub fn energy(ctx: &NevptContext) -> f64 {
    evaluate(ctx, &[]).0
}

/// Squared matrix element in Eh squared, including the spin sum and the
/// multiplicity for the two ordered pairs. Shared by PC and SC.
#[inline]
fn pair_norm(ctx: &NevptContext, i: usize, j: usize, r: usize, s: usize) -> f64 {
    let x = ctx.ph(r, s, i, j);
    let y = ctx.ph(r, s, j, i);
    4.0 * pair_weight(i, j) * pair_weight(r, s) * (x * x + y * y - x * y)
}

/// This PC class has no active metric. Its denominators are pure orbital
/// gaps in Eh, so it needs the same pole check as the seven active classes
/// even though it bypasses their generalized eigenproblem.
pub(super) fn pc_energy(ctx: &NevptContext) -> Result<f64> {
    let values = ctx.core.par_iter().enumerate().map(|(ii, &i)| -> Result<f64> {
        let mut energy = 0.0;
        for &j in &ctx.core[ii..] {
            for (rr, &r) in ctx.virtuals.iter().enumerate() {
                for &s in &ctx.virtuals[rr..] {
                    let gap = super::pc_space::checked_gap(ctx.eps[r] + ctx.eps[s], -ctx.eps[i] - ctx.eps[j])?;
                    energy -= pair_norm(ctx, i, j, r, s) / gap;
                }
            }
        }
        Ok(energy)
    });
    let energy = values.sum::<Result<f64>>()?;
    ensure!(energy.is_finite(), "non-finite PC-NEVPT2 Sijrs energy");
    Ok(energy)
}

/// The energy and the coupling to each bra: the perturber of an MP2-like pair
/// carries no active operator, so its transition norm is `<bra|ket> N`.
pub fn evaluate(ctx: &NevptContext, bras: &[&ActiveTensors]) -> ClassParts {
    let core = &ctx.core;
    let virt = &ctx.virtuals;
    (0..core.len())
        .into_par_iter()
        .map(|ii| {
            let i = core[ii];
            let mut e = 0.0;
            let mut c = vec![0.0; bras.len()];
            for &j in &core[ii..] {
                for (rr, &r) in virt.iter().enumerate() {
                    for &s in &virt[rr..] {
                        let norm = pair_norm(ctx, i, j, r, s);
                        let term = -norm / (ctx.eps[r] + ctx.eps[s] - ctx.eps[i] - ctx.eps[j]);
                        e += term;
                        for (target, bra) in c.iter_mut().zip(bras) {
                            *target += bra.overlap * term;
                        }
                    }
                }
            }
            (e, c)
        })
        .reduce(|| (0.0, vec![0.0; bras.len()]), add_parts)
}
