//! Four-centre ADC(2) interaction in a closed-shell active space.
//!
//! Only (pq|jb) and (ij|ab) enter strict second order [Schirmer,
//! Phys. Rev. A 26, 2395 (1982), Eq. (53)]. In the conventional
//! calculation the right-hand index of the first block already is a
//! particle-hole pair. Multiplication by a square, dense identity in
//! the full packed-pair space would introduce artificial O(N^6) work.
//! Gather once and apply the exact transpose to the derivative weights.

use crate::correlation::cc2::{
    equations::{pair, Leg, Space},
    plan::{Id, Panels, Plan, FIXED},
};
use ndarray::Array2;

/// Plan labels of the (pq|jb) interaction blocks and the distinct
/// exchange array X_ia,jb = (ij|ab). The latter is needed only for roots.
#[derive(Clone, Copy)]
pub(in crate::correlation) struct Direct {
    pub leg: Leg,
    pub exchange: Option<Id>,
}

/// Extract columns jb in the same occupied-major order as r_ia.
/// The input G has active, lower-triangular labels on both axes.
/// Every stored value is an ERI or its directional derivative.
fn particle_holes(s: Space, g: &Array2<f64>) -> Array2<f64> {
    let q = s.m();
    debug_assert_eq!(s.k, q);
    let columns: Vec<_> = (0..q).map(|jb| pair(jb / s.v, s.o + jb % s.v)).collect();
    g.select(ndarray::Axis(1), &columns)
}

/// Pair labels associated with the row-major position (ia,jb) in X.
fn exchange_indices(s: Space, ia: usize, jb: usize) -> (usize, usize) {
    (
        pair(ia / s.v, jb / s.v),
        pair(s.o + ia % s.v, s.o + jb % s.v),
    )
}

/// Read the exchange matrix for the CIS part of the secular operator.
fn exchange(s: Space, g: &Array2<f64>) -> Vec<f64> {
    let q = s.m();
    (0..q * q)
        .map(|k| g[exchange_indices(s, k / q, k % q)])
        .collect()
}

impl Direct {
    /// Record the primitive leaves at the central geometry. The ADC
    /// equation graph uses these arrays without any integral factorization.
    pub fn record(s: Space, p: &mut Plan, g: &Array2<f64>, excited: bool) -> Self {
        let leg = s.input(p, &particle_holes(s, g));
        let exchange = excited.then(|| p.input(exchange(s, g), FIXED));
        Self { leg, exchange }
    }

    /// Seed the same leaves with the relaxed variation of packed MO ERIs.
    pub fn insert(self, s: Space, d: &mut Panels, g: &Array2<f64>) {
        let [ov, vv, oo] = s.blocks(&particle_holes(s, g));
        d[self.leg.ov] = ov;
        d[self.leg.vv] = vv;
        d[self.leg.oo] = oo;
        if let Some(id) = self.exchange {
            d[id] = exchange(s, g);
        }
    }

    /// Transpose of the two gathers, accumulating repeated diagonal
    /// and off-diagonal labels without assuming any additional symmetry.
    /// The common RHF Lagrangian symmetrizes the two pair indices once.
    pub fn collect(self, s: Space, bar: &Panels) -> Array2<f64> {
        let q = s.m();
        let ov = s.collect(self.leg, bar);
        let mut result = Array2::zeros((ov.nrows(), ov.nrows()));
        for jb in 0..q {
            let col = pair(jb / s.v, s.o + jb % s.v);
            result.column_mut(col).assign(&ov.column(jb));
        }
        if let Some(id) = self.exchange {
            for (k, &z) in bar[id].iter().enumerate() {
                result[exchange_indices(s, k / q, k % q)] += z;
            }
        }
        result
    }
}
