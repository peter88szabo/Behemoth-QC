// Based on PySCF ccsd.py.
// Copyright 2014-2021 The PySCF Developers. All Rights Reserved.
// Behemoth-QC translated and adapted this code to Rust.
// For the upstream Apache License, Version 2.0, see LICENSES/Apache-2.0.txt.

//! The non-ring CCSD terms and intermediates.
//!
//! Ported term by term from PySCF's production closed-shell CCSD
//! (`pyscf/cc/ccsd.py`, `update_amps` and `_add_ovvv_`), which accumulates
//! only half of the doubles residual, `r2h`, and symmetrises
//! `r2 = r2h + r2h(ji,ba)` once at the end. The Fock-like intermediates carry
//! the Fock diagonal moved to the denominators, so the update is
//! `t_new = r / (e_occ - e_vir)`. Each function's comment gives the formula in
//! chemists' notation; the GEMM groupings are in the code.

use ndarray::{s, Array2, Array4, Axis};
use rayon::prelude::*;

use super::integrals::{axes, CcsdIntegrals};
use super::tensor_ops::{add_permuted, add_scaled, build4, flat, flat_mut, gemm, permuted, View2, View4};

/// Contiguous storage of a standard-layout matrix.
pub(super) fn flat2(matrix: &Array2<f64>) -> &[f64] {
    matrix.as_slice().expect("CCSD matrices are standard layout")
}

pub(super) fn flat2_mut(matrix: &mut Array2<f64>) -> &mut [f64] {
    matrix.as_slice_mut().expect("CCSD matrices are standard layout")
}

/// `tau_ij^ab = t_ij^ab + scale t_i^a t_j^b`.
pub(super) fn form_tau(t1: &Array2<f64>, t2: &Array4<f64>, scale: f64) -> Array4<f64> {
    // A copy of t2 plus a rank-1 update per (i, j) row: contiguous in b and
    // vectorisable, where an indexed element-by-element build was not.
    let (o, _, v, _) = t2.dim();
    let t1s = flat2(t1);
    let source = flat(t2);
    let mut tau = Array4::<f64>::zeros(t2.dim());
    flat_mut(&mut tau).par_chunks_mut(v * v).enumerate().for_each(|(ij, block)| {
        let (i, j) = (ij / o, ij % o);
        let t1_j = &t1s[j * v..(j + 1) * v];
        let rows = &source[ij * v * v..(ij + 1) * v * v];
        for (a, (line, t2_line)) in block.chunks_mut(v).zip(rows.chunks(v)).enumerate() {
            let factor = scale * t1s[i * v + a];
            for ((slot, &t), &x) in line.iter_mut().zip(t2_line).zip(t1_j) {
                *slot = t + factor * x;
            }
        }
    });
    tau
}

/// Fock-like intermediates `foo`, `fvv` (diagonal removed) and `fov`.
pub(super) struct FockIntermediates {
    pub foo: Array2<f64>,
    pub fvv: Array2<f64>,
    pub fov: Array2<f64>,
}

/// `foo = f_oo - e_o + f_ov t1^T / 2`, `fvv = f_vv - e_v - t1^T f_ov / 2`.
pub(super) fn form_fock_intermediates(ints: &CcsdIntegrals, t1: &Array2<f64>) -> FockIntermediates {
    let mut foo = ints.foo.clone();
    let mut fvv = ints.fvv.clone();
    for (i, e) in ints.e_occ.iter().enumerate() {
        foo[[i, i]] -= e;
    }
    for (a, e) in ints.e_vir.iter().enumerate() {
        fvv[[a, a]] -= e;
    }
    foo.scaled_add(0.5, &ints.fov.dot(&t1.t()));
    fvv.scaled_add(-0.5, &t1.t().dot(&ints.fov));
    FockIntermediates { foo, fvv, fov: ints.fov.clone() }
}

/// Exchange-ring start, `W[x,i,j,y] = -sum_c t_j^c (ic|xy)` (PySCF `wVooV`).
pub(super) fn exchange_ring_from_ovvv(ints: &CcsdIntegrals, t1: &Array2<f64>) -> Array4<f64> {
    let (o, v) = (ints.nocc, ints.nvir);
    // X[j, (i,x,y)] = t1[j, c] vovv[c, (i,x,y)]
    let mut x = Array4::<f64>::zeros((o, o, v, v));
    gemm(false, false, o, o * v * v, v, -1.0, flat2(t1), flat(&ints.vovv), 0.0, flat_mut(&mut x));
    permuted(&x, axes("xijy", "jixy"))
}

/// `fvv[a,b] += 2 sum_kc t_k^c (kc|ab) - sum_kc t_k^c (kb|ca)`.
pub(super) fn add_ovvv_fock_terms(ints: &CcsdIntegrals, t1: &Array2<f64>, fvv: &mut Array2<f64>) {
    let (o, v) = (ints.nocc, ints.nvir);
    let t1_ck = t1.t().as_standard_layout().into_owned();
    gemm(false, false, 1, v * v, v * o, 2.0, flat2(&t1_ck), flat(&ints.vovv), 1.0, flat2_mut(fvv));
    // X[b, a] = sum_(k,c) t1[k,c] vovv[b,k,c,a]
    let mut x = Array2::<f64>::zeros((v, v));
    x.axis_iter_mut(Axis(0)).into_par_iter().enumerate().for_each(|(b, mut row)| {
        let slab = ints.vovv.index_axis(Axis(0), b);
        for k in 0..o {
            for c in 0..v {
                row.scaled_add(t1[[k, c]], &slab.slice(s![k, c, ..]));
            }
        }
    });
    *fvv -= &x.t();
}

/// `r2h[i,j,a,b] -= sum_k t_k^a Y[i,j,k,b]`, `Y[i,j,k,b] = sum_cd tau_ij^cd (kc|bd)`.
///
/// The t1 dressing of the ladder (PySCF's non-direct `vvvo` loop), done as
/// one `o^3 v^3` GEMM instead of a loop over `i`.
pub(super) fn add_ovvv_tau_term(
    ints: &CcsdIntegrals,
    t1: &Array2<f64>,
    tau: &Array4<f64>,
    r2h: &mut Array4<f64>,
) {
    let (o, v) = (ints.nocc, ints.nvir);
    let mut y = Array4::<f64>::zeros((o, o, o, v));
    gemm(false, false, o * o, o * v, v * v, 1.0, flat(tau), flat(&ints.vvov), 0.0, flat_mut(&mut y));
    let y_k = permuted(&y, axes("kijb", "ijkb"));
    // Z[a, (i,j,b)] = t1[k,a] Y[k, (i,j,b)]
    let mut z = Array4::<f64>::zeros((v, o, o, v));
    gemm(true, false, v, o * o * v, o, 1.0, flat2(t1), flat(&y_k), 0.0, flat_mut(&mut z));
    add_permuted(r2h, -1.0, &z, axes("ijab", "aijb"));
}

/// Direct-ring start, `W[b,i,j,a] = sum_c (ib|ac) t_j^c` (PySCF `wVOov`).
pub(super) fn direct_ring_from_ovvv(ints: &CcsdIntegrals, t1: &Array2<f64>) -> Array4<f64> {
    let (o, v) = (ints.nocc, ints.nvir);
    // X[(b,i,a), j] = vovv[(b,i,a), c] t1[j, c]
    let mut x = Array4::<f64>::zeros((v, o, v, o));
    gemm(false, true, v * o * v, o, v, 1.0, flat(&ints.vovv), flat2(t1), 0.0, flat_mut(&mut x));
    permuted(&x, axes("bija", "biaj"))
}

/// `r1[i,a] += sum_jbc (2 t_ji^cb - t_ij^cb) (jc|ba)`.
pub(super) fn add_ovvv_singles_term(ints: &CcsdIntegrals, t2: &Array4<f64>, r1: &mut Array2<f64>) {
    let (o, v) = (ints.nocc, ints.nvir);
    let t2v = View4::new(t2);
    let theta = build4((o, v, o, v), |i, c, j, b| 2.0 * t2v.at(j, i, c, b) - t2v.at(i, j, c, b));
    gemm(false, false, o, v, v * o * v, 1.0, flat(&theta), flat(&ints.vovv), 1.0, flat2_mut(r1));
}

/// `W[i,j,k,l] = (ik|jl) + P sum_a t_l^a (ja|ik) + sum_ab tau_ij^ab (ak|lb)`.
///
/// The t1 part is `tmp[l,k,j,i] + tmp[k,l,i,j]` with
/// `tmp[l,k,j,i] = sum_a t_l^a (ja|ik)`.
pub(super) fn form_woooo(ints: &CcsdIntegrals, t1: &Array2<f64>, tau: &Array4<f64>) -> Array4<f64> {
    let (o, v) = (ints.nocc, ints.nvir);
    let mut w = ints.oooo_ikjl.clone();
    // X[l, (j,i,k)] = t1[l, a] vooo[a, (j,i,k)]
    let mut x = Array4::<f64>::zeros((o, o, o, o));
    gemm(false, false, o, o * o * o, v, 1.0, flat2(t1), flat(&ints.vooo), 0.0, flat_mut(&mut x));
    add_permuted(&mut w, 1.0, &x, axes("lkji", "ljik"));
    add_permuted(&mut w, 1.0, &x, axes("lkji", "kijl"));
    gemm(false, true, o * o, o * o, v * v, 1.0, flat(tau), flat(&ints.exchange), 1.0, flat_mut(&mut w));
    w
}

/// The `ovoo` terms of the main block.
///
/// ```text
/// foo[i,j]        += 2 sum_kc t_k^c (kc|ji) - sum_kc t_k^c (ic|jk)
/// W_direct[b,j,i,a] -= sum_k (jb|ik) t_k^a,  then r2h[i,j,a,b] += W_direct[a,i,j,b]
/// W_exch[b,i,j,a]   += sum_k (kb|ij) t_k^a
/// ```
pub(super) fn add_ovoo_terms(
    ints: &CcsdIntegrals,
    t1: &Array2<f64>,
    foo: &mut Array2<f64>,
    w_direct: &mut Array4<f64>,
    w_exchange: &mut Array4<f64>,
    r2h: &mut Array4<f64>,
) {
    let (o, v) = (ints.nocc, ints.nvir);
    let mut x = Array2::<f64>::zeros((o, o));
    gemm(false, false, 1, o * o, o * v, 2.0, flat2(t1), flat(&ints.ovoo), 0.0, flat2_mut(&mut x));
    *foo += &x.t();
    for i in 0..o {
        for j in 0..o {
            let mut sum = 0.0;
            for c in 0..v {
                for k in 0..o {
                    sum += ints.ovoo[[i, c, j, k]] * t1[[k, c]];
                }
            }
            foo[[i, j]] -= sum;
        }
    }

    let mut x = Array4::<f64>::zeros((o, v, o, v));
    gemm(false, false, o * v * o, v, o, 1.0, flat(&ints.ovoo), flat2(t1), 0.0, flat_mut(&mut x));
    add_permuted(w_direct, -1.0, &x, axes("bjia", "jbia"));
    add_permuted(r2h, 1.0, w_direct, axes("ijab", "aijb"));

    let mut x = Array4::<f64>::zeros((v, v, o, o));
    gemm(true, false, v, v * o * o, o, 1.0, flat2(t1), flat(&ints.ovoo), 0.0, flat_mut(&mut x));
    add_permuted(w_exchange, 1.0, &x, axes("bija", "abij"));
}

/// The `oovv`/`ovov` terms of the main block, in PySCF's order.
///
/// ```text
/// r1[i,a]        -= sum_jb t_j^b (ji|ab)
/// W_exch[a,i,j,b] -= (ij|ab);  W_direct += W_exch / 2
/// r2h            += (ia|jb) / 2
/// r1[i,a]        += 2 sum_jb t_j^b (ia|jb)
/// fov[i,a]       += 2 sum_kc t_k^c (ia|kc) - sum_kc t_k^c (ka|ic)
/// ```
pub(super) fn add_oovv_terms(
    ints: &CcsdIntegrals,
    t1: &Array2<f64>,
    r1: &mut Array2<f64>,
    fov: &mut Array2<f64>,
    w_direct: &mut Array4<f64>,
    w_exchange: &mut Array4<f64>,
    r2h: &mut Array4<f64>,
) {
    let (o, v) = (ints.nocc, ints.nvir);
    r1.axis_iter_mut(Axis(0)).into_par_iter().enumerate().for_each(|(i, mut row)| {
        for j in 0..o {
            for a in 0..v {
                let integrals = ints.oovv.slice(s![j, i, a, ..]);
                row[a] -= integrals.dot(&t1.row(j));
            }
        }
    });
    add_permuted(w_exchange, -1.0, &ints.oovv, axes("aijb", "ijab"));
    add_scaled(w_direct, 0.5, w_exchange);
    add_scaled(r2h, 0.5, &ints.exchange);

    let mut x = Array2::<f64>::zeros((o, v));
    gemm(false, false, o * v, 1, o * v, 1.0, flat(&ints.ovov), flat2(t1), 0.0, flat2_mut(&mut x));
    r1.scaled_add(2.0, &x);
    fov.scaled_add(2.0, &x);
    fov.axis_iter_mut(Axis(0)).into_par_iter().enumerate().for_each(|(i, mut row)| {
        for k in 0..o {
            for a in 0..v {
                let integrals = ints.exchange.slice(s![k, i, a, ..]);
                row[a] -= integrals.dot(&t1.row(k));
            }
        }
    });
}

/// `r2h[x,y,b,a] -= sum_k t_k^a [sum_c t_x^c (ky|bc) + sum_c (xb|kc) t_y^c]`.
pub(super) fn add_t1_t1_terms(ints: &CcsdIntegrals, t1: &Array2<f64>, r2h: &mut Array4<f64>) {
    let (o, v) = (ints.nocc, ints.nvir);
    let mut x1 = Array4::<f64>::zeros((o, o, o, v));
    gemm(false, true, o, o * o * v, v, 1.0, flat2(t1), flat(&ints.oovv), 0.0, flat_mut(&mut x1));
    let mut x2 = Array4::<f64>::zeros((o, v, o, o));
    gemm(false, true, o * v * o, o, v, 1.0, flat(&ints.ovov), flat2(t1), 0.0, flat_mut(&mut x2));
    let mut tmp = permuted(&x1, axes("xybk", "xkyb"));
    add_permuted(&mut tmp, 1.0, &x2, axes("xybk", "xbky"));
    gemm(false, false, o * o * v, v, o, -1.0, flat(&tmp), flat2(t1), 1.0, flat_mut(r2h));
}

/// `fvv[a,b] -= sum_ijc theta[i,j,c,a] (ic|jb)`, `foo[i,j] += sum_kab (ia|kb) theta[j,k,a,b]`,
/// with `theta[x,y,c,a] = 2 tau~_xy^ca - tau~_yx^ca`, `tau~ = t2 + t1 t1 / 2`.
pub(super) fn add_theta_fock_terms(
    ints: &CcsdIntegrals,
    t1: &Array2<f64>,
    t2: &Array4<f64>,
    foo: &mut Array2<f64>,
    fvv: &mut Array2<f64>,
) {
    let (o, v) = (ints.nocc, ints.nvir);
    let t2v = View4::new(t2);
    let t1v = View2::new(t1);
    let theta = build4((o, o, v, v), |i, j, c, a| {
        2.0 * (t2v.at(i, j, c, a) + 0.5 * t1v.at(i, c) * t1v.at(j, a))
            - (t2v.at(j, i, c, a) + 0.5 * t1v.at(j, c) * t1v.at(i, a))
    });
    gemm(true, false, v, v, o * o * v, -1.0, flat(&theta), flat(&ints.exchange), 1.0, flat2_mut(fvv));
    gemm(false, true, o, o, o * v * v, 1.0, flat(&ints.exchange), flat(&theta), 1.0, flat2_mut(foo));
}

/// `r1[i,a] += sum_jb fov[j,b] theta[i,j,b,a] - sum_jbk (jb|ki) theta[k,j,b,a]`,
/// with `theta[x,y,b,a] = 2 t_yx^ba - t_xy^ba`.
pub(super) fn add_closing_singles_terms(
    ints: &CcsdIntegrals,
    t2: &Array4<f64>,
    fov: &Array2<f64>,
    r1: &mut Array2<f64>,
) {
    let (o, v) = (ints.nocc, ints.nvir);
    let t2v = View4::new(t2);
    let theta = build4((o, o, v, v), |x, y, b, a| 2.0 * t2v.at(y, x, b, a) - t2v.at(x, y, b, a));
    r1.axis_iter_mut(Axis(0)).into_par_iter().enumerate().for_each(|(i, mut row)| {
        for j in 0..o {
            for b in 0..v {
                row.scaled_add(fov[[j, b]], &theta.slice(s![i, j, b, ..]));
            }
        }
    });
    gemm(true, false, o, v, o * o * v, -1.0, flat(&ints.ovoo_kjbi), flat(&theta), 1.0, flat2_mut(r1));
}

/// The Fock-like closing terms.
///
/// ```text
/// ft_ij = foo + fov t1^T / 2,   ft_ab = fvv - t1^T fov / 2
/// r2h[i,j,a,b] += sum_c t_ij^ac ft_ab[b,c] - sum_k ft_ij[k,i] t_kj^ab
/// r1           += t1 fvv^T - foo^T t1
/// ```
pub(super) fn add_fock_closing_terms(
    t1: &Array2<f64>,
    t2: &Array4<f64>,
    fock: &FockIntermediates,
    r1: &mut Array2<f64>,
    r2h: &mut Array4<f64>,
) {
    let (o, _, v, _) = t2.dim();
    let mut ft_ij = fock.foo.clone();
    ft_ij.scaled_add(0.5, &fock.fov.dot(&t1.t()));
    let mut ft_ab = fock.fvv.clone();
    ft_ab.scaled_add(-0.5, &t1.t().dot(&fock.fov));
    gemm(false, true, o * o * v, v, v, 1.0, flat(t2), flat2(&ft_ab), 1.0, flat_mut(r2h));
    gemm(true, false, o, o * v * v, o, -1.0, flat2(&ft_ij), flat(t2), 1.0, flat_mut(r2h));
    *r1 += &t1.dot(&fock.fvv.t());
    *r1 -= &fock.foo.t().dot(t1);
}
