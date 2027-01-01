//! PC-NEVPT2 class (0)', `S_i,r` (Angeli 2002 sec. IV F): the `2 n^2`
//! functions `Phi_xy = E_ri E_xy Psi` and `Phi'_xy = E_xi E_ry Psi`.
//!
//! `V_ir Psi = sum X'_xy Phi_xy + sum Y_xy Phi'_xy` with `X_xy = (ri|xy)`,
//! `Y_xy = (ry|xi)` and the one-body `F^I_ri E_ri Psi` folded into the first
//! set, `E_ri Psi = (1/N_act) sum_x Phi_xx`: `X' = X + (F^I_ri / N_act) 1`.
//! The overlap and Dyall matrices are the SC class's quadratic forms written
//! as matrices,
//!
//! ```text
//! M = [[2 S, -S], [-S, EbEt + Delta]],   K = [[2 A12, -A12], [-A12, D13]]
//! S[xy,ab] = <E_yx E_ab>,  EbEt[xy,ab] = 2 d_xa gamma_yb - <E_yb E_ax>,  Delta[xy,ab] = d_ab gamma_yx
//! ```
//!
//! (`Delta` is the part of `<Phi'|Phi'>` the SC code writes as
//! `tr(Y) (Y . gamma^T)`).

use anyhow::Result;
use ndarray::Array2;
use rayon::prelude::*;

use super::class_ir::{build, norm_tensors};
use super::context::NevptContext;
use super::pc_space::{ClassPair, ContractedSpace};

/// Sum this class over its external indices, returning both contractions in
/// Eh and the rank of the common active metric. Propagate any failed mode.
pub fn energy(ctx: &NevptContext, threshold: f64) -> Result<ClassPair> {
    let n = ctx.n;
    let n2 = n * n;
    let t = &ctx.tensors;
    let matrices = build(ctx);
    let (s, ebet) = norm_tensors(t);
    let mut metric = Array2::<f64>::zeros((2 * n2, 2 * n2));
    let mut koopmans = Array2::<f64>::zeros((2 * n2, 2 * n2));
    for xy in 0..n2 {
        let (x, y) = (xy / n, xy % n);
        for ab in 0..n2 {
            let (a, b) = (ab / n, ab % n);
            let flat = xy * n2 + ab;
            let delta = if a == b { t.gamma[t.i2(y, x)] } else { 0.0 };
            metric[(xy, ab)] = 2.0 * s[flat];
            metric[(xy, n2 + ab)] = -s[flat];
            metric[(n2 + xy, ab)] = -s[flat];
            metric[(n2 + xy, n2 + ab)] = ebet[flat] + delta;
            koopmans[(xy, ab)] = 2.0 * matrices.a12[flat];
            koopmans[(xy, n2 + ab)] = -matrices.a12[flat];
            koopmans[(n2 + xy, ab)] = -matrices.a12[flat];
            koopmans[(n2 + xy, n2 + ab)] = matrices.d13[flat];
        }
    }
    let space = ContractedSpace::new(&metric, &koopmans, threshold)?;
    let electrons: f64 = (0..n).map(|a| t.gamma[t.i2(a, a)]).sum();
    space.sum_class(ctx
        .core
        .par_iter()
        .map(|&i| {
            let (mut e, mut coefficients) = (ClassPair::default(), vec![0.0; 2 * n2]);
            for &r in &ctx.virtuals {
                let h = ctx.fi[(r, i)];
                for x in 0..n {
                    for y in 0..n {
                        coefficients[x * n + y] = ctx.eri(r, i, ctx.active[x], ctx.active[y]);
                        coefficients[n2 + x * n + y] = ctx.eri(r, ctx.active[y], ctx.active[x], i);
                    }
                    if electrons > 0.5 {
                        coefficients[x * n + x] += h / electrons;
                    }
                }
                let delta = ctx.eps[r] - ctx.eps[i];
                e.pc += space.energy(&coefficients, delta)?;
                e.sc += space.sc_energy(&coefficients, delta)?;
            }
            Ok(e)
        }))
}
