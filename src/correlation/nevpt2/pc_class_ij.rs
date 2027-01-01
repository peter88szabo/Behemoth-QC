//! PC-NEVPT2 class (+2), `S_ij` (Angeli 2002 sec. IV E): the functions
//! `E_ai E_bj Psi` for every active pair, overlap the two-hole density and
//! the SC class's Koopmans matrix `K2'`; for `i = j` only the symmetric pairs
//! exist, as in the (-2) class.
//!
//! Linear dependencies: ORCA 6.1.1 (FIC-NEVPT2) cuts this class as if its
//! functions were the pair combinations `Phi_ab +- Phi_ba`, whose overlap
//! `Gamma +- Gamma P` has twice the eigenvalues of the plain metric; for the
//! coincident labels that is the overlap of the functions that exist. Cutting
//! the plain metric at the full threshold instead dropped a 7.1e-7 eigenvalue
//! ORCA keeps (NH2 doublet root 2: 1.2e-7 Eh in this class, against 2e-10).

use anyhow::Result;
use rayon::prelude::*;

use super::class_ij::k2_prime_matrix;
use super::context::{pair_weight, NevptContext};
use super::pc_space::{square, ClassPair, ContractedSpace};

/// Sum this class over its external indices, returning both contractions in
/// Eh and the rank of the common active metric. Propagate any failed mode.
pub fn energy(ctx: &NevptContext, threshold: f64) -> Result<ClassPair> {
    let n = ctx.n;
    let metric = square(&ctx.tensors.r2t);
    let koopmans = square(&k2_prime_matrix(ctx));
    // The pair functions taken as their symmetric and antisymmetric
    // combinations, whose overlap is twice this metric: the cut is at half the
    // threshold here (see the module notes).
    let space = ContractedSpace::new(&metric, &koopmans, 0.5 * threshold)?;
    let core = &ctx.core;
    space.sum_class((0..core.len())
        .into_par_iter()
        .map(|ii| {
            let i = core[ii];
            let (mut e, mut t) = (ClassPair::default(), vec![0.0; n * n]);
            for &j in &core[ii..] {
                for x in 0..n {
                    for y in 0..n {
                        t[x * n + y] = ctx.eri(ctx.active[y], i, ctx.active[x], j);
                    }
                }
                let (w, delta) = (pair_weight(i, j), -ctx.eps[i] - ctx.eps[j]);
                e.pc += w * space.energy(&t, delta)?;
                e.sc += w * space.sc_energy(&t, delta)?;
            }
            Ok(e)
        }))
}
