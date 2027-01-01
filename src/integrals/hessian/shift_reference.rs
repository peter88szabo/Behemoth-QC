//! Slow independent check on the OS second derivatives.
//!
//! The reference visits unnormalized primitive Hermite integrals using
//! McMurchie-Davidson. Differentiate one AO by 2 alpha g(l+1) - l g(l-1)
//! and apply the identity again **using the shifted power**. Evaluate all
//! four roles explicitly, including the last one reconstructed by the
//! production engine. This path is for tests only.

use crate::integrals::eri_mcmurchie::{
    primitive_norm, ContractedGaussian, EriScratch, HermitePair, MAX_L,
};
use crate::integrals::eri_mcmurchie_primitive::eri_prim_hermite_with_kernel;
use crate::integrals::range_separated::CoulombKernel;

/// Values in hartree and their centre derivatives in Cartesian bohr.
/// Shifting twice on the same axis requires two extra Hermite powers.
pub(super) fn shifted_eri(
    ao: [ContractedGaussian<'_>; 4],
    kernel: CoulombKernel,
) -> (f64, [f64; 12], [[f64; 12]; 12]) {
    let l = ao.map(|a| *a.angular);
    assert!(l
        .iter()
        .all(|a| a.iter().sum::<isize>() as usize + 2 <= MAX_L));
    let mut scratch = EriScratch::new();
    let mut value = 0.;
    let mut g = [0.; 12];
    let mut h = [[0.; 12]; 12];
    for i in 0..ao[0].exponents.len() {
        for j in 0..ao[1].exponents.len() {
            for k in 0..ao[2].exponents.len() {
                for m in 0..ao[3].exponents.len() {
                    let ix = [i, j, k, m];
                    let e = std::array::from_fn::<_, 4, _>(|a| ao[a].exponents[ix[a]]);
                    let w = (0..4)
                        .map(|a| primitive_norm(e[a], &l[a]) * ao[a].coefficients[ix[a]])
                        .product::<f64>();
                    let mut eri = |angular: [[isize; 3]; 4]| {
                        let pair = |a: usize| {
                            HermitePair::new(
                                &angular[a],
                                &angular[a + 1],
                                e[a],
                                e[a + 1],
                                ao[a].center,
                                ao[a + 1].center,
                            )
                        };
                        eri_prim_hermite_with_kernel(&mut scratch, &pair(0), &pair(2), kernel)
                    };
                    let shift = |angular: [[isize; 3]; 4], d: usize| {
                        let mut up = angular;
                        let mut down = angular;
                        up[d / 3][d % 3] += 1;
                        down[d / 3][d % 3] -= 1;
                        [
                            (up, 2.0 * e[d / 3]),
                            (down, -(angular[d / 3][d % 3] as f64)),
                        ]
                    };
                    value += w * eri(l);
                    for a in 0..12 {
                        for (la, da) in shift(l, a) {
                            if da == 0.0 {
                                continue;
                            }
                            g[a] += w * da * eri(la);
                            for b in 0..=a {
                                for (lb, db) in shift(la, b) {
                                    if db != 0.0 {
                                        h[a][b] += w * da * db * eri(lb);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for i in 0..12 {
        for j in 0..i {
            h[j][i] = h[i][j];
        }
    }
    (value, g, h)
}
