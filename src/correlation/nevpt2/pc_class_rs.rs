//! PC-NEVPT2 class (-2), `S_rs` (Angeli 2002 sec. IV D): the functions
//! `E_rb E_sa Psi` for every active pair, overlap the two-particle density
//! `Gamma'` and the SC class's Koopmans matrix `K2`. For `r = s` only the
//! symmetric pairs exist (overlap `Gamma' + Gamma'P`, twice `Gamma'` on them).
//!
//! Linear dependencies: ORCA 6.1.1 (FIC-NEVPT2) cuts this class as if its
//! functions were the pair combinations `Phi_ab +- Phi_ba`, whose overlap
//! `Gamma +- Gamma P` has twice the eigenvalues of the plain metric; for the
//! coincident labels that is the overlap of the functions that exist. Cutting
//! the plain metric at the full threshold instead dropped a 7.1e-7 eigenvalue
//! ORCA keeps (NH2 doublet root 2: 1.2e-7 Eh in this class, against 2e-10).

use anyhow::Result;
use rayon::prelude::*;

use super::class_rs::k2_matrix;
use super::context::{pair_weight, NevptContext};
use super::pc_space::{square, ClassPair, ContractedSpace};

/// Sum this class over its external indices, returning both contractions in
/// Eh and the rank of the common active metric. Propagate any failed mode.
pub fn energy(ctx: &NevptContext, threshold: f64) -> Result<ClassPair> {
    let n = ctx.n;
    let metric = square(&ctx.tensors.r2p);
    let koopmans = square(&k2_matrix(ctx));
    // The pair functions taken as their symmetric and antisymmetric
    // combinations, whose overlap is twice this metric: the cut is at half the
    // threshold here (see the module notes).
    let space = ContractedSpace::new(&metric, &koopmans, 0.5 * threshold)?;
    let virt = &ctx.virtuals;
    space.sum_class((0..virt.len())
        .into_par_iter()
        .map(|rr| {
            let r = virt[rr];
            let (mut e, mut t) = (ClassPair::default(), vec![0.0; n * n]);
            for &s in &virt[rr..] {
                for x in 0..n {
                    for y in 0..n {
                        t[x * n + y] = ctx.eri(r, ctx.active[y], s, ctx.active[x]);
                    }
                }
                let (w, delta) = (pair_weight(r, s), ctx.eps[r] + ctx.eps[s]);
                e.pc += w * space.energy(&t, delta)?;
                e.sc += w * space.sc_energy(&t, delta)?;
            }
            Ok(e)
        }))
}
