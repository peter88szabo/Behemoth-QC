//! PC-NEVPT2 class (-1), `S_rs,i` (Angeli 2002 sec. IV B): the functions
//! `E_ri E_sa Psi` and `E_si E_ra Psi` for every active `a`, overlap
//! `[[2,-1],[-1,2]] (x) gamma` and the SC class's Koopmans matrix `K`. For
//! `r = s` the two coincide. Linear dependencies are cut on the eigenvalues of
//! `gamma` itself, for every label (Angeli's `qdnevpt.F`).

use anyhow::Result;
use rayon::prelude::*;

use super::class_rsi::k_matrix;
use super::context::{pair_weight, NevptContext};
use super::pc_space::{square, ClassPair, ContractedSpace};

/// Sum this class over its external indices, returning both contractions in
/// Eh and the rank of the common active metric. Propagate any failed mode.
pub fn energy(ctx: &NevptContext, threshold: f64) -> Result<ClassPair> {
    let n = ctx.n;
    let metric = square(&ctx.tensors.gamma);
    let koopmans = square(&k_matrix(ctx));
    let space = ContractedSpace::new(&metric, &koopmans, threshold)?;
    let virt = &ctx.virtuals;
    space.sum_class(ctx
        .core
        .par_iter()
        .map(|&i| {
            let (mut e, mut x, mut y) = (ClassPair::default(), vec![0.0; n], vec![0.0; n]);
            for (rr, &r) in virt.iter().enumerate() {
                for &s in &virt[rr..] {
                    for a in 0..n {
                        x[a] = ctx.ph(r, s, i, ctx.active[a]);
                        y[a] = ctx.ph(s, r, i, ctx.active[a]);
                    }
                    let (w, delta) = (pair_weight(r, s), ctx.eps[r] + ctx.eps[s] - ctx.eps[i]);
                    e.pc += w * space.spin_coupled_energy(&x, &y, delta)?;
                    e.sc += w * space.spin_coupled_sc_energy(&x, &y, delta)?;
                }
            }
            Ok(e)
        }))
}
