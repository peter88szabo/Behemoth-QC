//! Class (-2), `S_rs`: two virtual particles taken from the active space.
//!
//! `X_xy = (r y | s x)`; `N = w_rs sum X_xy X_ab Gamma'_xyab`, `Q` with the
//! corrected Koopmans matrix (Angeli 2002 A7 is wrong as printed):
//! `K2_xyab = - sum_d [F^I_ad Gam_xdyb + F^I_bd Gam_xayd]
//!            - sum_def [(ad|ef) Gam3_xdybef + (bd|ef) Gam3_xaydef] - sum_ef (ae|bf) Gam_xeyf`.

use rayon::prelude::*;

use super::active_products::ActiveTensors;
use super::context::{add_parts, pair_weight, ClassParts, NevptContext};

pub fn k2_matrix(ctx: &NevptContext) -> Vec<f64> {
    let n = ctx.n;
    let t = &ctx.tensors;
    let ga = |a: usize, b: usize, c: usize, d: usize| ctx.ga[((a * n + b) * n + c) * n + d];
    let mut k = vec![0.0; n * n * n * n];
    for x in 0..n {
        for y in 0..n {
            for a in 0..n {
                for b in 0..n {
                    let mut value = 0.0;
                    for d in 0..n {
                        value -= ctx.kf[a * n + d] * t.gam[t.i4(x, d, y, b)];
                        value -= ctx.kf[b * n + d] * t.gam[t.i4(x, a, y, d)];
                        for e in 0..n {
                            for f in 0..n {
                                value -= ga(a, d, e, f) * t.gam3[t.i6(x, d, y, b, e, f)];
                                value -= ga(b, d, e, f) * t.gam3[t.i6(x, a, y, d, e, f)];
                            }
                        }
                    }
                    for e in 0..n {
                        for f in 0..n {
                            value -= ga(a, e, b, f) * t.gam[t.i4(x, e, y, f)];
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

/// The energy and the coupling to each bra (transition `r2p` in the norm).
pub fn evaluate(ctx: &NevptContext, bras: &[&ActiveTensors]) -> ClassParts {
    let n = ctx.n;
    let k = k2_matrix(ctx);
    let t = &ctx.tensors;
    let virt = &ctx.virtuals;
    (0..virt.len())
        .into_par_iter()
        .map(|rr| {
            let r = virt[rr];
            let mut e = 0.0;
            let mut c = vec![0.0; bras.len()];
            let mut transition = vec![0.0; bras.len()];
            let mut xm = vec![0.0; n * n];
            for &s in &virt[rr..] {
                for x in 0..n {
                    for y in 0..n {
                        xm[x * n + y] = ctx.eri(r, ctx.active[y], s, ctx.active[x]);
                    }
                }
                let (mut norm, mut commutator) = (0.0, 0.0);
                transition.iter_mut().for_each(|value| *value = 0.0);
                for xy in 0..n * n {
                    for ab in 0..n * n {
                        let weight = xm[xy] * xm[ab];
                        norm += weight * t.r2p[xy * n * n + ab];
                        commutator += weight * k[xy * n * n + ab];
                        for (target, bra) in transition.iter_mut().zip(bras) {
                            *target += weight * bra.r2p[xy * n * n + ab];
                        }
                    }
                }
                let w = pair_weight(r, s);
                e += ctx.energy(w * norm, w * commutator, ctx.eps[r] + ctx.eps[s]);
                for (target, value) in c.iter_mut().zip(&transition) {
                    *target += ctx.coupling(w * value, w * norm, w * commutator, ctx.eps[r] + ctx.eps[s]);
                }
            }
            (e, c)
        })
        .reduce(|| (0.0, vec![0.0; bras.len()]), add_parts)
}
