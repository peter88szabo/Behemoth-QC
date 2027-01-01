//! Undressed four-index blocks stored once, for the rank-free residual.
//!
//! With these, every T1-dressed integral the iterations need is the
//! undressed block plus small contractions with `t1` (`residual_stored.rs`),
//! so the iterations no longer run over the factor index, whose length is
//! about 18 times the basis for Cholesky vectors at 1e-10.

use ndarray::Array2;

use super::residual::mm;

pub(super) struct StoredBlocks {
    /// `(me|bc)`, `[SC, (b,c)]` with `b, c` of spin `s`.
    pub ovvv: [Array2<f64>; 2],
    /// `(me|kj)`, `[SC, (k,j)]` with `k, j` of spin `s`.
    pub ovoo: [Array2<f64>; 2],
    /// `ovvv[s]` transposed, `[(b,c), SC]`.
    pub vvov: [Array2<f64>; 2],
    /// `ovoo[s]` transposed, `[(k,j), SC]`.
    pub ooov: [Array2<f64>; 2],
    /// `(ki|lj)`, `[(k,i) of spin s, (l,j) of spin u]`.
    pub oooo: [[Array2<f64>; 2]; 2],
    /// `(ki|bd)`, `[(k,i) of spin s, (b,d) of spin u]`.
    pub oovv: [[Array2<f64>; 2]; 2],
}

impl StoredBlocks {
    /// Doubles held for correlated `o`, `v` of both spins.
    pub fn doubles(o: [usize; 2], v: [usize; 2]) -> usize {
        let sc = o[0] * v[0] + o[1] * v[1];
        let mut total = 2 * sc * (v[0] * v[0] + v[1] * v[1] + o[0] * o[0] + o[1] * o[1]);
        for s in 0..2 {
            for u in 0..2 {
                total += o[s] * o[s] * (o[u] * o[u] + v[u] * v[u]);
            }
        }
        total
    }

    /// From the undressed factors `[Q, SC]`, `[Q, (k,i)]` and `[Q, (b,d)]`
    /// (correlated orbitals).
    pub fn new(b_sc: &Array2<f64>, b_oo: &[Array2<f64>; 2], b_vv: &[Array2<f64>; 2]) -> Self {
        let ovvv = [0, 1].map(|s| mm(true, b_sc, false, &b_vv[s]));
        let ovoo = [0, 1].map(|s| mm(true, b_sc, false, &b_oo[s]));
        // The transposed layouts by transposition, not by a second product.
        let vvov = [0, 1].map(|s| ovvv[s].t().as_standard_layout().into_owned());
        let ooov = [0, 1].map(|s| ovoo[s].t().as_standard_layout().into_owned());
        Self {
            ovvv,
            ovoo,
            vvov,
            ooov,
            oooo: [0, 1].map(|s| [0, 1].map(|u| mm(true, &b_oo[s], false, &b_oo[u]))),
            oovv: [0, 1].map(|s| [0, 1].map(|u| mm(true, &b_oo[s], false, &b_vv[u]))),
        }
    }
}
