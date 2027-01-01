//! The two ring intermediates and their applications: four `o^3 v^3` GEMMs.
//!
//! PySCF's closed-shell formulation (`ccsd.py`) folds every ring and
//! exchange-ring diagram into a direct ring `W_direct` (its `wVOov`, applied
//! to `2 t - t^T`) and an exchange ring `W_exch` (its `wVooV`, applied to `t`
//! in two index pairings at once). Both are stored `[v, o, o, v]` so that
//! each build and each application is a single matrix product over a
//! combined `(k, c)` index.

use ndarray::{Array2, Array4};

use super::integrals::{axes, CcsdIntegrals};
use rayon::prelude::*;

use super::tensor_ops::{add_permuted, flat, flat_mut, gemm, permuted, permuted_scaled};

/// `tau[k,c,j,x] += alpha t_j^c t_k^x`, contiguous in `x`.
fn add_t1_product(tau: &mut Array4<f64>, alpha: f64, t1: &Array2<f64>) {
    let (_, nc, nj, nx) = tau.dim();
    let v = t1.ncols();
    let t1s = t1.as_slice().expect("standard layout");
    flat_mut(tau).par_chunks_mut(nc * nj * nx).enumerate().for_each(|(k, slab)| {
        let t1_k = &t1s[k * v..k * v + nx];
        for c in 0..nc {
            for j in 0..nj {
                let factor = alpha * t1s[j * v + c];
                let line = &mut slab[(c * nj + j) * nx..(c * nj + j + 1) * nx];
                line.iter_mut().zip(t1_k).for_each(|(slot, &x)| *slot += factor * x);
            }
        }
    });
}

/// `W_exch[b,i,j,a] += sum_kc (kb|ic) (t_jk^ca / 2 + t_j^c t_k^a)`.
pub(super) fn grow_exchange_ring(
    ints: &CcsdIntegrals,
    t1: &Array2<f64>,
    t2: &Array4<f64>,
    w_exchange: &mut Array4<f64>,
) {
    let (o, v) = (ints.nocc, ints.nvir);
    let mut tau = permuted_scaled(t2, 0.5, axes("kcja", "jkca"));
    add_t1_product(&mut tau, 1.0, t1);
    gemm(false, false, v * o, o * v, o * v, 1.0, flat(&ints.ring_exchange), flat(&tau), 1.0, flat_mut(w_exchange));
}

/// `tmp[j,a,i,b] = sum_kc t_jk^ca W_exch[c,k,i,b]`;
/// `r2h[i,j,a,b] += tmp[j,a,i,b] + tmp[i,a,j,b] / 2`.
pub(super) fn apply_exchange_ring(t2: &Array4<f64>, w_exchange: &Array4<f64>, r2h: &mut Array4<f64>) {
    let (o, _, v, _) = t2.dim();
    let t = permuted(t2, axes("jack", "jkca"));
    let mut tmp = Array4::<f64>::zeros((o, v, o, v));
    gemm(false, false, o * v, o * v, v * o, 1.0, flat(&t), flat(w_exchange), 0.0, flat_mut(&mut tmp));
    add_permuted(r2h, 1.0, &tmp, axes("ijab", "jaib"));
    add_permuted(r2h, 0.5, &tmp, axes("ijab", "iajb"));
}

/// `W_direct[a,i,j,b] += (ai|jb) + 1/2 sum_kc [(ai|kc) - (ak|ic)/2]
/// (2 t_jk^bc - t_kj^bc - 2 t_j^c t_k^b)`.
pub(super) fn grow_direct_ring(
    ints: &CcsdIntegrals,
    t1: &Array2<f64>,
    t2: &Array4<f64>,
    w_direct: &mut Array4<f64>,
) {
    let (o, v) = (ints.nocc, ints.nvir);
    add_permuted(w_direct, 1.0, &ints.ovov, axes("aijb", "iajb"));
    let mut tau = permuted_scaled(t2, 2.0, axes("kcjb", "jkbc"));
    add_permuted(&mut tau, -1.0, t2, axes("kcjb", "kjbc"));
    add_t1_product(&mut tau, -2.0, t1);
    gemm(false, false, v * o, o * v, o * v, 0.5, flat(&ints.ring_coulomb), flat(&tau), 1.0, flat_mut(w_direct));
}

/// `r2h[i,j,a,b] += sum_kc (2 t_ki^ca - t_ik^ca) W_direct[c,k,j,b]`.
pub(super) fn apply_direct_ring(t2: &Array4<f64>, w_direct: &Array4<f64>, r2h: &mut Array4<f64>) {
    let (o, _, v, _) = t2.dim();
    // 2 t_ki^ca = 2 t_ik^ac
    let mut theta = permuted_scaled(t2, 2.0, axes("iack", "ikac"));
    add_permuted(&mut theta, -1.0, t2, axes("iack", "ikca"));
    let mut out = Array4::<f64>::zeros((o, v, o, v));
    gemm(false, false, o * v, o * v, v * o, 1.0, flat(&theta), flat(w_direct), 0.0, flat_mut(&mut out));
    add_permuted(r2h, 1.0, &out, axes("ijab", "iajb"));
}
