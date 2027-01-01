// Adapted for Behemoth-QC from PyBEST by the PyBEST Development Team.
// Copyright (C) 2016-- The PyBEST Development Team. Upstream GPL-3.0-or-later.
// The original geminals module was written by Katharina Boguslawski.

//! Diagonal of the pCCD orbital Hessian, from the response densities.
//!
//! Port of PyBEST's `OOGeminals.compute_orbital_hessian`
//! (`geminals/oogeminals.py`), the Hessian its trust-region Newton step
//! divides by. With `G = Gamma_pqpq` and `A = (Gamma_ppqq + Gamma_ppqq^T)/2`,
//! both with zeroed diagonals, `gamma` the per-spin occupations, `h` the
//! (inactive-Fock) one-electron matrix and PyBEST's integral names
//! (`gppqq = <pp|qq>`, `gpqpq = <pq|pq>`, `lpqpq = 2 gpqpq - gppqq`):
//!
//! ```text
//! H = 4 (L G + G L) - 4 c_a - 4 c_b + 4 (A K + K A) - 4 d_a - 4 d_b
//!   + 8 J o G - 8 K o G - 16 K o G - 8 J o A - 8 K o A
//!   + 8 K_ab (gamma_a + gamma_b) + 4 J_ab (gamma_a + gamma_b)
//!   + 4 (h_aa gamma_b + gamma_a h_bb) - 4 (h_aa gamma_a + h_bb gamma_b)
//!   - 4 (J_aa gamma_a + J_bb gamma_b)
//! c_a = sum_b L_ab G_ab,   d_a = sum_b K_ab A_ab
//! ```
//!
//! with `L = lpqpq`, `K = gppqq`, `J = gpqpq`, matrix products written `L G`
//! and elementwise ones `o`. Element `(p, q)` is `d^2 E / d kappa_pq^2` for one
//! rotation parameter per pair, the same normalisation as the gradient in
//! `orbital_gradient.rs` (a sign convention on `kappa` does not change a
//! second derivative). It is checked against finite differences of the
//! converged energy in `trust_region_tests.rs`.
//!
//! Returned raw, neither made positive nor shifted: the sign is information
//! the optimiser uses.

use ndarray::Array2;

use super::integral_set::PccdIntegralSet;
use super::rdm::PccdDensityMatrices;

pub(super) fn diagonal_orbital_hessian(integrals: &PccdIntegralSet, densities: &PccdDensityMatrices) -> Array2<f64> {
    let n = integrals.orbitals();
    let one = &integrals.one_electron;
    let l = integrals.lpqpq();
    let k = &integrals.gppqq;
    let j = &integrals.gpqpq;
    let gamma = &densities.one_particle;
    let mut g = densities.pqpq.clone();
    let mut a = (&densities.ppqq + &densities.ppqq.t()) * 0.5;
    for p in 0..n {
        g[(p, p)] = 0.0;
        a[(p, p)] = 0.0;
    }
    let c: Vec<f64> = (0..n).map(|p| (0..n).map(|q| l[(p, q)] * g[(p, q)]).sum()).collect();
    let d: Vec<f64> = (0..n).map(|p| (0..n).map(|q| k[(p, q)] * a[(p, q)]).sum()).collect();
    let lg = l.dot(&g);
    let gl = g.dot(&l);
    let ak = a.dot(k);
    let ka = k.dot(&a);
    Array2::from_shape_fn((n, n), |(p, q)| {
        4.0 * (lg[(p, q)] + gl[(p, q)]) - 4.0 * (c[p] + c[q]) + 4.0 * (ak[(p, q)] + ka[(p, q)]) - 4.0 * (d[p] + d[q])
            + 8.0 * j[(p, q)] * g[(p, q)]
            - 8.0 * k[(p, q)] * g[(p, q)]
            - 16.0 * k[(p, q)] * g[(p, q)]
            - 8.0 * j[(p, q)] * a[(p, q)]
            - 8.0 * k[(p, q)] * a[(p, q)]
            + 8.0 * k[(p, q)] * (gamma[p] + gamma[q])
            + 4.0 * (one[(p, p)] * gamma[q] + gamma[p] * one[(q, q)])
            - 4.0 * (one[(p, p)] * gamma[p] + gamma[q] * one[(q, q)])
            + 4.0 * j[(p, q)] * (gamma[p] + gamma[q])
            - 4.0 * (j[(p, p)] * gamma[p] + j[(q, q)] * gamma[q])
    })
}
