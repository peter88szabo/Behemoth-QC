//! Class (-1), `S_rs,i`: one core hole, two virtual particles, one active
//! electron removed from the active space's point of view.
//!
//! `x_a = (ri|sa)`, `y_a = (si|ra)`;
//! `N = w_rs [2(x.g.x + y.g.y) - x.g.y - y.g.x]` with `g = gamma`,
//! `Q` the same with `K_xa = -sum_c F^I_ac gamma_xc - sum_cde <ca|ed> Gamma'_xcde`.

use rayon::prelude::*;

use super::active_products::ActiveTensors;
use super::context::{add_parts, pair_weight, ClassParts, NevptContext};

pub fn k_matrix(ctx: &NevptContext) -> Vec<f64> {
    let n = ctx.n;
    let t = &ctx.tensors;
    let mut k = vec![0.0; n * n];
    for x in 0..n {
        for a in 0..n {
            let mut value = 0.0;
            for c in 0..n {
                value -= ctx.kf[a * n + c] * t.gamma[t.i2(x, c)];
                for d in 0..n {
                    for e in 0..n {
                        value -= ctx.pa[((c * n + a) * n + e) * n + d] * t.r2p[t.i4(x, c, d, e)];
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

/// The energy and the coupling to each bra (transition `gamma` in the norm).
pub fn evaluate(ctx: &NevptContext, bras: &[&ActiveTensors]) -> ClassParts {
    let n = ctx.n;
    let k = k_matrix(ctx);
    let gamma = &ctx.tensors.gamma;
    let virt = &ctx.virtuals;
    ctx.core
        .par_iter()
        .map(|&i| {
            let mut e = 0.0;
            let mut c = vec![0.0; bras.len()];
            let mut x = vec![0.0; n];
            let mut y = vec![0.0; n];
            for (rr, &r) in virt.iter().enumerate() {
                for &s in &virt[rr..] {
                    for a in 0..n {
                        x[a] = ctx.ph(r, s, i, ctx.active[a]);
                        y[a] = ctx.ph(s, r, i, ctx.active[a]);
                    }
                    let form = |m: &[f64]| {
                        2.0 * (ctx.bilinear(&x, m, &x) + ctx.bilinear(&y, m, &y))
                            - ctx.bilinear(&x, m, &y)
                            - ctx.bilinear(&y, m, &x)
                    };
                    let w = pair_weight(r, s);
                    let (norm, commutator, delta) = (w * form(gamma), w * form(&k), ctx.eps[r] + ctx.eps[s] - ctx.eps[i]);
                    e += ctx.energy(norm, commutator, delta);
                    for (target, bra) in c.iter_mut().zip(bras) {
                        *target += ctx.coupling(w * form(&bra.gamma), norm, commutator, delta);
                    }
                }
            }
            (e, c)
        })
        .reduce(|| (0.0, vec![0.0; bras.len()]), add_parts)
}
