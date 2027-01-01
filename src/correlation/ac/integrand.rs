//! The adiabatic-connection integrand `W(alpha)` from the covariance `G`.
//!
//! # Formula (guide eqs. 4.7-4.8)
//!
//! With the scaled Coulomb matrix over pairs `I = (p,q)`, `J = (r,s)`
//!
//! ```text
//! g_IJ = sqrt(m_I m_J) (pq|rs)
//! W(alpha) = Tr{ (G^alpha - G^0) g }'                         (subtracted form)
//!          = sum'_IJ [ g_IJ G^alpha_IJ
//!                     - delta_IJ {n_p (1-n_q) + n_q (1-n_p)} (pq|pq) ]   (unsubtracted form)
//! ```
//!
//! The **energy prime** removes only the terms with both `I` and `J` in the
//! active-active sector: that correlation is already in the CAS. (This is a
//! different exclusion from the metric null space, which removes pairs from the
//! response space altogether -- see `pair_space`.)
//!
//! The two forms are equal exactly when the alpha = 0 ERPA reproduces the
//! reference's own 2-RDM in every primed sector. For a correct implementation
//! on a converged CASSCF the unsubtracted form therefore vanishes at alpha = 0
//! -- a gate on the Dyall construction, the RDM completion, the metric and the
//! backward amplitudes all at once (guide section 10.2, "zero-coupling limit").
//! Production code uses the subtracted form, which is better conditioned.

use ndarray::{Array2, Array4};

use super::pair_space::{PairSpace, Sector};
use super::reference::AcReference;

/// `g_IJ = sqrt(m_I m_J) (pq|rs)` from dense MO integrals (development path).
pub fn pair_coulomb_dense(pairs: &PairSpace, integrals: &Array4<f64>) -> Array2<f64> {
    let n = pairs.len();
    Array2::from_shape_fn((n, n), |(i, j)| {
        let (left, right) = (pairs.pairs[i], pairs.pairs[j]);
        (left.metric * right.metric).sqrt() * integrals[(left.p, left.q, right.p, right.q)]
    })
}

/// `true` when the (I, J) term is inside the CAS and therefore primed out.
#[inline]
pub fn primed_out(pairs: &PairSpace, i: usize, j: usize) -> bool {
    pairs.pairs[i].sector == Sector::Aa && pairs.pairs[j].sector == Sector::Aa
}

/// `Tr{ (G - G0) g }'`.
pub fn integrand(pairs: &PairSpace, pair_coulomb: &Array2<f64>, covariance: &Array2<f64>, covariance_zero: &Array2<f64>) -> f64 {
    let n = pairs.len();
    let mut total = 0.0;
    for i in 0..n {
        for j in 0..n {
            if !primed_out(pairs, i, j) {
                total += pair_coulomb[(i, j)] * (covariance[(i, j)] - covariance_zero[(i, j)]);
            }
        }
    }
    total
}

/// The unsubtracted form: `sum' [g G - delta {n_p(1-n_q) + n_q(1-n_p)} (pq|pq)]`.
pub fn unsubtracted_integrand(
    reference: &AcReference,
    pairs: &PairSpace,
    pair_coulomb: &Array2<f64>,
    integrals: &Array4<f64>,
    covariance: &Array2<f64>,
) -> f64 {
    let n = pairs.len();
    let occupation = &reference.occupations;
    let mut total = 0.0;
    for i in 0..n {
        for j in 0..n {
            if !primed_out(pairs, i, j) {
                total += pair_coulomb[(i, j)] * covariance[(i, j)];
            }
        }
        if !primed_out(pairs, i, i) {
            let pair = pairs.pairs[i];
            let (np, nq) = (occupation[pair.p], occupation[pair.q]);
            total -= (np * (1.0 - nq) + nq * (1.0 - np)) * integrals[(pair.p, pair.q, pair.p, pair.q)];
        }
    }
    total
}
