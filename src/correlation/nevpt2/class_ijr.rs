//! Class (+1), `S_ij,r`: two core holes, one virtual particle.
//!
//! `x_a = (rj|ai)`, `y_a = (ri|aj)`; the (-1) pattern with the hole density
//! `gamma~ = 2 - gamma^T` and
//! `K'_xa = sum_c F^I_ca gamma~_cx + sum_cde <cd|ea> <E~_xd E_ce>`,
//! `<E~_xd E_ce> = 2 d_xd gamma_ce - <E_dx E_ce>`.

use rayon::prelude::*;

use super::active_products::ActiveTensors;
use super::context::{add_parts, pair_weight, ClassParts, NevptContext};

pub fn k_prime_matrix(ctx: &NevptContext) -> Vec<f64> {
    let n = ctx.n;
    let t = &ctx.tensors;
    let mut k = vec![0.0; n * n];
    for x in 0..n {
        for a in 0..n {
            let mut value = 0.0;
            for c in 0..n {
                value += ctx.kf[c * n + a] * t.r1t[t.i2(c, x)];
                for d in 0..n {
                    for e in 0..n {
                        let ete = if x == d { 2.0 * t.gamma[t.i2(c, e)] } else { 0.0 } - t.t2[t.i4(d, x, c, e)];
                        value += ctx.pa[((c * n + d) * n + e) * n + a] * ete;
                    }
                }
            }
            k[x * n + a] = value;
        }
    }
    k
}

pub fn energy(ctx: &NevptContext) -> f64 {
    evaluate(ctx, &[]).0
}

/// The energy and the coupling to each bra (transition hole `gamma~`).
pub fn evaluate(ctx: &NevptContext, bras: &[&ActiveTensors]) -> ClassParts {
    let n = ctx.n;
    let k = k_prime_matrix(ctx);
    let hole = &ctx.tensors.r1t;
    let core = &ctx.core;
    (0..core.len())
        .into_par_iter()
        .map(|ii| {
            let i = core[ii];
            let mut e = 0.0;
            let mut c = vec![0.0; bras.len()];
            let mut x = vec![0.0; n];
            let mut y = vec![0.0; n];
            for &j in &core[ii..] {
                for &r in &ctx.virtuals {
                    for a in 0..n {
                        x[a] = ctx.ph(r, ctx.active[a], j, i);
                        y[a] = ctx.ph(r, ctx.active[a], i, j);
                    }
                    let form = |m: &[f64]| {
                        2.0 * (ctx.bilinear(&x, m, &x) + ctx.bilinear(&y, m, &y))
                            - ctx.bilinear(&x, m, &y)
                            - ctx.bilinear(&y, m, &x)
                    };
                    let w = pair_weight(i, j);
                    let (norm, commutator, delta) = (w * form(hole), w * form(&k), ctx.eps[r] - ctx.eps[i] - ctx.eps[j]);
                    e += ctx.energy(norm, commutator, delta);
                    for (target, bra) in c.iter_mut().zip(bras) {
                        *target += ctx.coupling(w * form(&bra.r1t), norm, commutator, delta);
                    }
                }
            }
            (e, c)
        })
        .reduce(|| (0.0, vec![0.0; bras.len()]), add_parts)
}
