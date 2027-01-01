//! Class (0)', `S_i,r`: one core hole and one virtual particle with an active
//! excitation (Angeli 2002 eqs. 8, 16, A11-A14).
//!
//! `X_xy = (ri|xy)`, `Y_xy = (ry|xi)`, `h = F^I_ri`,
//! `W = 2 X(x)X - X(x)Y - Y(x)X`;
//! `N = sum W S + sum Y(x)Y EbEt + tr(Y) (Y.gamma^T) + 2h sum (2X-Y) gamma^T + 2h^2`,
//! `Q = sum W A12 + sum Y(x)Y D13` (the one-body `h` does not enter `Q`).

use rayon::prelude::*;

use super::active_products::ActiveTensors;
use super::context::{add_parts, ClassParts, NevptContext};

pub(super) struct Matrices {
    pub(super) a12: Vec<f64>,
    pub(super) d13: Vec<f64>,
}

pub(super) fn build(ctx: &NevptContext) -> Matrices {
    let n = ctx.n;
    let t = &ctx.tensors;
    let d = |a: usize, b: usize| if a == b { 1.0 } else { 0.0 };
    let r1 = |a: usize, b: usize| t.gamma[t.i2(a, b)];
    let t2 = |a: usize, b: usize, c: usize, e: usize| t.t2[t.i4(a, b, c, e)];
    let t3 = |a: usize, b: usize, c: usize, e: usize, f: usize, g: usize| t.t3[t.i6(a, b, c, e, f, g)];
    let pa = |a: usize, b: usize, c: usize, e: usize| ctx.pa[((a * n + b) * n + c) * n + e];
    let hba = |a: usize, b: usize| ctx.hba[a * n + b];
    // <E~_pq E_rs>, <E_ce E~_pq E_rs>, <E~_pq E_rs E_tu>
    let ete = |p: usize, q: usize, r: usize, s: usize| 2.0 * d(p, q) * r1(r, s) - t2(q, p, r, s);
    let eete = |c: usize, e: usize, p: usize, q: usize, r: usize, s: usize| {
        2.0 * d(p, q) * t2(c, e, r, s) - t3(c, e, q, p, r, s)
    };
    let etee = |p: usize, q: usize, r: usize, s: usize, u: usize, v: usize| {
        2.0 * d(p, q) * t2(r, s, u, v) - t3(q, p, r, s, u, v)
    };
    let index = |x: usize, y: usize, a: usize, b: usize| ((x * n + y) * n + a) * n + b;
    let entries: Vec<(usize, f64, f64)> = (0..n * n * n * n)
        .into_par_iter()
        .map(|flat| {
            let (x, y, a, b) = (flat / (n * n * n), (flat / (n * n)) % n, (flat / n) % n, flat % n);
            // A12
            let mut a12 = 0.0;
            for c in 0..n {
                a12 += hba(c, a) * t2(y, x, c, b) - hba(b, c) * t2(y, x, a, c);
                for dd in 0..n {
                    for e in 0..n {
                        a12 += 0.5 * pa(c, dd, e, a) * (t3(y, x, c, e, dd, b) + t3(y, x, dd, b, c, e));
                        a12 -= 0.5 * pa(b, c, e, dd) * (t3(y, x, a, e, c, dd) + t3(y, x, c, dd, a, e));
                    }
                }
            }
            // D13
            let mut d13 = 0.0;
            for c in 0..n {
                d13 += -hba(b, c) * ete(x, a, y, c) - d(y, x) * hba(b, c) * r1(c, a)
                    + hba(c, a) * ete(x, c, y, b)
                    + d(y, x) * hba(c, a) * r1(b, c);
            }
            let mut minus = 0.0;
            let mut plus = 0.0;
            for c in 0..n {
                for e in 0..n {
                    for dd in 0..n {
                        let g1 = pa(c, b, e, dd);
                        minus += g1 * (eete(c, e, x, a, y, dd) + etee(x, a, y, dd, c, e));
                        minus += d(y, x) * g1 * (t2(c, e, a, dd) + t2(a, dd, c, e));
                        let g2 = pa(c, dd, e, a);
                        plus += g2 * (eete(c, e, x, dd, y, b) + etee(x, dd, y, b, c, e));
                        plus += d(y, x) * g2 * (t2(c, e, dd, b) + t2(dd, b, c, e));
                    }
                }
            }
            for e in 0..n {
                for dd in 0..n {
                    minus += pa(x, b, e, dd) * ete(e, a, y, dd);
                    plus += pa(x, dd, e, a) * ete(e, dd, y, b);
                }
            }
            for c in 0..n {
                for dd in 0..n {
                    minus -= pa(c, b, y, dd) * ete(x, a, c, dd);
                    plus -= pa(c, dd, y, a) * ete(x, dd, c, b);
                }
            }
            d13 += 0.5 * (plus - minus);
            (index(x, y, a, b), a12, d13)
        })
        .collect();
    let mut a12 = vec![0.0; n * n * n * n];
    let mut d13 = vec![0.0; n * n * n * n];
    for (i, a, dd) in entries {
        a12[i] = a;
        d13[i] = dd;
    }
    Matrices { a12, d13 }
}

pub fn energy(ctx: &NevptContext) -> f64 {
    evaluate(ctx, &[]).0
}

/// `S[x,y,a,b] = <E_yx E_ab>` and `EbEt[x,y,a,b] = 2 d_xa gamma_yb - <E_yb E_ax>`
/// of a state's (or a transition's) densities.
pub(super) fn norm_tensors(t: &ActiveTensors) -> (Vec<f64>, Vec<f64>) {
    let n = t.n;
    let n4 = n * n * n * n;
    let mut s = vec![0.0; n4];
    let mut ebet = vec![0.0; n4];
    for x in 0..n {
        for y in 0..n {
            for a in 0..n {
                for b in 0..n {
                    let i = t.i4(x, y, a, b);
                    s[i] = t.t2[t.i4(y, x, a, b)];
                    ebet[i] = if x == a { 2.0 * t.gamma[t.i2(y, b)] } else { 0.0 } - t.t2[t.i4(y, b, a, x)];
                }
            }
        }
    }
    (s, ebet)
}

/// The energy and the coupling to each bra: the norm with transition
/// densities, its constant `2 h^2` term times `<bra|ket>`.
pub fn evaluate(ctx: &NevptContext, bras: &[&ActiveTensors]) -> ClassParts {
    let n = ctx.n;
    let m = build(ctx);
    let t = &ctx.tensors;
    let (s, ebet) = norm_tensors(t);
    let bra_tensors: Vec<(Vec<f64>, Vec<f64>)> = bras.iter().map(|bra| norm_tensors(bra)).collect();
    ctx.core
        .par_iter()
        .map(|&i| {
            let mut e = 0.0;
            let mut c = vec![0.0; bras.len()];
            let mut transition = vec![0.0; bras.len()];
            let mut xm = vec![0.0; n * n];
            let mut ym = vec![0.0; n * n];
            for &r in &ctx.virtuals {
                for x in 0..n {
                    for y in 0..n {
                        xm[x * n + y] = ctx.eri(r, i, ctx.active[x], ctx.active[y]);
                        ym[x * n + y] = ctx.eri(r, ctx.active[y], ctx.active[x], i);
                    }
                }
                let h = ctx.fi[(r, i)];
                let (mut norm, mut commutator) = (0.0, 0.0);
                transition.iter_mut().for_each(|value| *value = 0.0);
                for xy in 0..n * n {
                    for ab in 0..n * n {
                        let w = 2.0 * xm[xy] * xm[ab] - xm[xy] * ym[ab] - ym[xy] * xm[ab];
                        let yy = ym[xy] * ym[ab];
                        norm += w * s[xy * n * n + ab] + yy * ebet[xy * n * n + ab];
                        commutator += w * m.a12[xy * n * n + ab] + yy * m.d13[xy * n * n + ab];
                        for (target, (bs, be)) in transition.iter_mut().zip(&bra_tensors) {
                            *target += w * bs[xy * n * n + ab] + yy * be[xy * n * n + ab];
                        }
                    }
                }
                let trace_y: f64 = (0..n).map(|a| ym[a * n + a]).sum();
                let mut y_gamma = 0.0;
                let mut xy_gamma = 0.0;
                for x in 0..n {
                    for y in 0..n {
                        let g = t.gamma[t.i2(y, x)];
                        y_gamma += ym[x * n + y] * g;
                        xy_gamma += (2.0 * xm[x * n + y] - ym[x * n + y]) * g;
                    }
                }
                norm += trace_y * y_gamma + 2.0 * xy_gamma * h + 2.0 * h * h;
                let delta = ctx.eps[r] - ctx.eps[i];
                e += ctx.energy(norm, commutator, delta);
                for ((target, value), bra) in c.iter_mut().zip(&transition).zip(bras) {
                    let (mut y_gamma, mut xy_gamma) = (0.0, 0.0);
                    for x in 0..n {
                        for y in 0..n {
                            let g = bra.gamma[bra.i2(y, x)];
                            y_gamma += ym[x * n + y] * g;
                            xy_gamma += (2.0 * xm[x * n + y] - ym[x * n + y]) * g;
                        }
                    }
                    let norm_bra = value + trace_y * y_gamma + 2.0 * xy_gamma * h + 2.0 * h * h * bra.overlap;
                    *target += ctx.coupling(norm_bra, norm, commutator, delta);
                }
            }
            (e, c)
        })
        .reduce(|| (0.0, vec![0.0; bras.len()]), add_parts)
}
