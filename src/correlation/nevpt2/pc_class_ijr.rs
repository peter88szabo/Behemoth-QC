//! PC-NEVPT2 class (+1), `S_ij,r` (Angeli 2002 sec. IV C): the functions
//! `E_rj E_ai Psi` and `E_ri E_aj Psi` for every active `a`, overlap
//! `[[2,-1],[-1,2]] (x) gamma~` (hole density) and the SC class's Koopmans
//! matrix `K'`. For `i = j` the two coincide. Linear dependencies are cut on
//! the eigenvalues of `gamma~` itself, for every label (Angeli's `qdnevpt.F`).

use anyhow::Result;
use rayon::prelude::*;

use super::class_ijr::k_prime_matrix;
use super::context::{pair_weight, NevptContext};
use super::pc_space::{square, ClassPair, ContractedSpace};

/// Sum this class over its external indices, returning both contractions in
/// Eh and the rank of the common active metric. Propagate any failed mode.
pub fn energy(ctx: &NevptContext, threshold: f64) -> Result<ClassPair> {
    let n = ctx.n;
    let metric = square(&ctx.tensors.r1t);
    let koopmans = square(&k_prime_matrix(ctx));
    let space = ContractedSpace::new(&metric, &koopmans, threshold)?;
    let core = &ctx.core;
    space.sum_class((0..core.len())
        .into_par_iter()
        .map(|ii| {
            let i = core[ii];
            let (mut e, mut x, mut y) = (ClassPair::default(), vec![0.0; n], vec![0.0; n]);
            for &j in &core[ii..] {
                for &r in &ctx.virtuals {
                    for a in 0..n {
                        x[a] = ctx.ph(r, ctx.active[a], j, i);
                        y[a] = ctx.ph(r, ctx.active[a], i, j);
                    }
                    let (w, delta) = (pair_weight(i, j), ctx.eps[r] - ctx.eps[i] - ctx.eps[j]);
                    e.pc += w * space.spin_coupled_energy(&x, &y, delta)?;
                    e.sc += w * space.spin_coupled_sc_energy(&x, &y, delta)?;
                }
            }
            Ok(e)
        }))
}
