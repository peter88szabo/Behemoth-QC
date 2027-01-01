//! Class (+2), `S_ij`: two core holes filled in the active space.
//!
//! `X_xy = (y i | x j)`; `N = w_ij sum X_xy X_ab R2~_xyab` (hole 2-RDM), `Q`
//! with the corrected Koopmans matrix (Angeli 2002 A9 is wrong as printed):
//! `K2'_xyab = sum_c [f~_ca R2~_xycb + f~_cb R2~_xyac] - sum_cd (ca|bd) R2~_xycd
//!             - sum_cde [(cb|de) R3~_xyeacd + (ca|de) R3~_xyecbd]`,
//! `f~_cp = F^I_cp + sum_d [2(cp|dd) - (cd|dp)]`.

use rayon::prelude::*;

use super::active_products::ActiveTensors;
use super::context::{add_parts, pair_weight, ClassParts, NevptContext};

pub fn k2_prime_matrix(ctx: &NevptContext) -> Vec<f64> {
    let n = ctx.n;
    let t = &ctx.tensors;
    let ga = |a: usize, b: usize, c: usize, d: usize| ctx.ga[((a * n + b) * n + c) * n + d];
    let mut ftil = vec![0.0; n * n];
    for c in 0..n {
        for p in 0..n {
            let mut value = ctx.kf[c * n + p];
            for d in 0..n {
                value += 2.0 * ga(c, p, d, d) - ga(c, d, d, p);
            }
            ftil[c * n + p] = value;
        }
    }
    let mut k = vec![0.0; n * n * n * n];
    for x in 0..n {
        for y in 0..n {
            for a in 0..n {
                for b in 0..n {
                    let mut value = 0.0;
                    for c in 0..n {
                        value += ftil[c * n + a] * t.r2t[t.i4(x, y, c, b)];
                        value += ftil[c * n + b] * t.r2t[t.i4(x, y, a, c)];
                        for d in 0..n {
                            value -= ga(c, a, b, d) * t.r2t[t.i4(x, y, c, d)];
                            for e in 0..n {
                                value -= ga(c, b, d, e) * t.r3t[t.i6(x, y, e, a, c, d)];
                                value -= ga(c, a, d, e) * t.r3t[t.i6(x, y, e, c, b, d)];
                            }
                        }
                    }
                    k[t.i4(x, y, a, b)] = value;
                }
            }
        }
    }
    k
}

pub fn energy(ctx: &NevptContext) -> f64 {
    evaluate(ctx, &[]).0
}

/// The energy and the coupling to each bra (transition `r2t` in the norm).
pub fn evaluate(ctx: &NevptContext, bras: &[&ActiveTensors]) -> ClassParts {
    let n = ctx.n;
    let k = k2_prime_matrix(ctx);
    let t = &ctx.tensors;
    let core = &ctx.core;
    (0..core.len())
        .into_par_iter()
        .map(|ii| {
            let i = core[ii];
            let mut e = 0.0;
            let mut c = vec![0.0; bras.len()];
            let mut transition = vec![0.0; bras.len()];
            let mut xm = vec![0.0; n * n];
            for &j in &core[ii..] {
                for x in 0..n {
                    for y in 0..n {
                        xm[x * n + y] = ctx.eri(ctx.active[y], i, ctx.active[x], j);
                    }
                }
                let (mut norm, mut commutator) = (0.0, 0.0);
                transition.iter_mut().for_each(|value| *value = 0.0);
                for xy in 0..n * n {
                    for ab in 0..n * n {
                        let weight = xm[xy] * xm[ab];
                        norm += weight * t.r2t[xy * n * n + ab];
                        commutator += weight * k[xy * n * n + ab];
                        for (target, bra) in transition.iter_mut().zip(bras) {
                            *target += weight * bra.r2t[xy * n * n + ab];
                        }
                    }
                }
                let w = pair_weight(i, j);
                e += ctx.energy(w * norm, w * commutator, -ctx.eps[i] - ctx.eps[j]);
                for (target, value) in c.iter_mut().zip(&transition) {
                    *target += ctx.coupling(w * value, w * norm, w * commutator, -ctx.eps[i] - ctx.eps[j]);
                }
            }
            (e, c)
        })
        .reduce(|| (0.0, vec![0.0; bras.len()]), add_parts)
}
