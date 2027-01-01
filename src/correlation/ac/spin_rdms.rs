//! Spin-resolved active 1- and 2-RDMs of a CI vector (any `M_s`).
//!
//! The CASSCF code keeps spin-summed densities only; the spin-orbital AC
//! (any multiplicity) needs them per spin block. With the spin-conserving
//! single excitations `e^s_pq = a+_{p s} a_{q s}` (which stay inside the CI
//! determinant list) and `Phi_(s,r,u) = e^s_ru Psi`:
//!
//! ```text
//! gamma^s_pq        = <Psi| e^s_pq |Psi>                      = Psi . Phi_(s,p,q)
//! Gamma^(st)_pqru   = <e^s_pq e^t_ru> - delta_st delta_qr gamma^s_pu
//!                   = Phi_(s,q,p) . Phi_(t,r,u) - delta_st delta_qr gamma^s_pu
//!                   = <a+_{p s} a+_{r t} a_{u t} a_{q s}>      (Behemoth convention per block)
//! ```
//!
//! so all four blocks come from one GEMM `Phi^T Phi` (`2 n^2 x N_det x 2 n^2`).
//! The spin-summed `Gamma = sum_st Gamma^(st)` is the CASSCF's own (tested).
//! [`SpinResolvedRdms::spin_orbital`] assembles the dense spin-orbital 2-RDM,
//! including the spin-flip index patterns.

use std::collections::HashMap;

use anyhow::{ensure, Result};
use ndarray::parallel::prelude::*;
use ndarray::{Array2, Array4, Axis};

use crate::correlation::xtb_correlation_methods::casci::determinant::apply_operator_string;
use crate::correlation::xtb_correlation_methods::casci::Determinant;
use crate::numeric::tensor_contractions::row_major_matrix_product_left_transposed;

/// `one[s][(p,q)] = <a+_{p s} a_{q s}>`;
/// `two[s][t][(p,q,r,u)] = <a+_{p s} a+_{r t} a_{u t} a_{q s}>` (0 = alpha, 1 = beta).
#[derive(Debug, Clone)]
pub struct SpinResolvedRdms {
    pub one: [Array2<f64>; 2],
    pub two: [[Array4<f64>; 2]; 2],
}

impl SpinResolvedRdms {
    /// Transforms both spin blocks to new orbitals, `W[s]` (n x n, columns =
    /// new orbitals in the old basis): `gamma' = W^T gamma W`, and every index
    /// of a block rotated with the matrix of its spin.
    pub fn rotated(&self, w: &[Array2<f64>; 2]) -> Self {
        let one = [w[0].t().dot(&self.one[0]).dot(&w[0]), w[1].t().dot(&self.one[1]).dot(&w[1])];
        let rotate = |g: &Array4<f64>, a: &Array2<f64>, b: &Array2<f64>| -> Array4<f64> {
            // indices (p,q) carry spin s (matrix a), (r,u) spin t (matrix b)
            let n = a.nrows();
            let mut current = g.clone();
            for (axis, m) in [(0, a), (1, a), (2, b), (3, b)] {
                let mut next = Array4::<f64>::zeros((n, n, n, n));
                for ((i, j, k, l), value) in next.indexed_iter_mut() {
                    let mut sum = 0.0;
                    for x in 0..n {
                        let (idx, new) = match axis {
                            0 => ((x, j, k, l), i),
                            1 => ((i, x, k, l), j),
                            2 => ((i, j, x, l), k),
                            _ => ((i, j, k, x), l),
                        };
                        sum += m[(x, new)] * current[idx];
                    }
                    *value = sum;
                }
                current = next;
            }
            current
        };
        let two = [
            [rotate(&self.two[0][0], &w[0], &w[0]), rotate(&self.two[0][1], &w[0], &w[1])],
            [rotate(&self.two[1][0], &w[1], &w[0]), rotate(&self.two[1][1], &w[1], &w[1])],
        ];
        Self { one, two }
    }

    /// The dense spin-orbital 2-RDM over `2n` spin orbitals (`p` alpha, `n + p`
    /// beta), Behemoth convention `G_PQRS = <a+_P a+_R a_S a_Q>`:
    /// spin-conserving pairs `(P,Q)`, `(R,S)` from the blocks, and the
    /// spin-flip pattern `<a+_{p s} a+_{r t} a_{u s} a_{q t}> = -Gamma^(st)_{p u r q}`
    /// for `s != t`.
    pub fn spin_orbital(&self) -> Array4<f64> {
        let n = self.one[0].nrows();
        let m = 2 * n;
        let mut out = Array4::<f64>::zeros((m, m, m, m));
        for s in 0..2 {
            for t in 0..2 {
                for p in 0..n {
                    for q in 0..n {
                        for r in 0..n {
                            for u in 0..n {
                                let value = self.two[s][t][(p, q, r, u)];
                                out[(s * n + p, s * n + q, t * n + r, t * n + u)] = value;
                                if s != t {
                                    // <a+_{p s} a+_{r t} a_{q s}?..> spin-flip arrangement
                                    out[(s * n + p, t * n + u, t * n + r, s * n + q)] = -value;
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Spin-orbital `gamma` (`2n x 2n`, block diagonal).
    pub fn spin_orbital_one(&self) -> Array2<f64> {
        let n = self.one[0].nrows();
        let mut out = Array2::<f64>::zeros((2 * n, 2 * n));
        for s in 0..2 {
            for p in 0..n {
                for q in 0..n {
                    out[(s * n + p, s * n + q)] = self.one[s][(p, q)];
                }
            }
        }
        out
    }
}

/// The spin-resolved active densities of `ci` over `determinants` (`n_orb`
/// active orbitals).
pub fn spin_resolved_rdms(determinants: &[Determinant], n_orb: usize, ci: &[f64]) -> Result<SpinResolvedRdms> {
    ensure!(determinants.len() == ci.len(), "{} determinants, {} CI coefficients", determinants.len(), ci.len());
    let n_det = determinants.len();
    let index: HashMap<Determinant, usize> = determinants.iter().enumerate().map(|(k, d)| (*d, k)).collect();
    let columns = 2 * n_orb * n_orb;
    // Phi[det, (s, r, u)] = (e^s_ru Psi)[det]
    let mut phi = Array2::<f64>::zeros((n_det, columns));
    let mut by_column = Array2::<f64>::zeros((columns, n_det));
    by_column.axis_iter_mut(Axis(0)).into_par_iter().enumerate().for_each(|(col, mut row)| {
        let (s, r, u) = (col / (n_orb * n_orb), (col / n_orb) % n_orb, col % n_orb);
        let (create, annihilate) = (s * n_orb + r, s * n_orb + u);
        for (k, &det) in determinants.iter().enumerate() {
            let c = ci[k];
            if c == 0.0 {
                continue;
            }
            if let Some(applied) = apply_operator_string(det, n_orb, &[create], &[annihilate]) {
                if let Some(&target) = index.get(&applied.determinant) {
                    row[target] += f64::from(applied.phase) * c;
                }
            }
        }
    });
    phi.assign(&by_column.t());
    drop(by_column);

    let mut one = [Array2::<f64>::zeros((n_orb, n_orb)), Array2::<f64>::zeros((n_orb, n_orb))];
    for s in 0..2 {
        for p in 0..n_orb {
            for q in 0..n_orb {
                let col = s * n_orb * n_orb + p * n_orb + q;
                one[s][(p, q)] = (0..n_det).map(|k| ci[k] * phi[(k, col)]).sum();
            }
        }
    }
    // G = Phi^T Phi
    let phi = phi.as_standard_layout().into_owned();
    let mut gram = vec![0.0; columns * columns];
    row_major_matrix_product_left_transposed(n_det, columns, columns, phi.as_slice().unwrap(), phi.as_slice().unwrap(), &mut gram);
    let col = |s: usize, r: usize, u: usize| s * n_orb * n_orb + r * n_orb + u;
    let mut two: [[Array4<f64>; 2]; 2] = Default::default();
    for s in 0..2 {
        for t in 0..2 {
            let mut block = Array4::<f64>::zeros((n_orb, n_orb, n_orb, n_orb));
            for ((p, q, r, u), value) in block.indexed_iter_mut() {
                let mut v = gram[col(s, q, p) * columns + col(t, r, u)];
                if s == t && q == r {
                    v -= one[s][(p, u)];
                }
                *value = v;
            }
            two[s][t] = block;
        }
    }
    Ok(SpinResolvedRdms { one, two })
}
