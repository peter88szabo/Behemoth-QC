//! One CCSD amplitude update: the residual assembled term by term.
//!
//! The order follows PySCF's `ccsd.update_amps`, because the two ring
//! intermediates are grown in place and several terms read them at a
//! particular stage (`r2h += W_direct` before `W_direct += W_exch / 2`, for
//! instance). Each call is one named piece; the formulas are in
//! `intermediates.rs` and `rings.rs`.

use std::time::Instant;

use ndarray::{Array2, Array4, Axis};
use rayon::prelude::*;

use super::integrals::CcsdIntegrals;
use super::intermediates::*;
use super::rings::{apply_direct_ring, apply_exchange_ring, grow_direct_ring, grow_exchange_ring};
use super::tensor_ops::{flat, flat_mut, gemm};
use super::timings::CcsdTimings;

fn lap(clock: &mut Instant) -> f64 {
    let elapsed = clock.elapsed().as_secs_f64();
    *clock = Instant::now();
    elapsed
}

/// Jacobi update `t_new = r / (e_occ - e_vir)` from the current amplitudes.
pub(super) fn update_amplitudes(
    ints: &CcsdIntegrals,
    t1: &Array2<f64>,
    t2: &Array4<f64>,
    timings: &mut CcsdTimings,
) -> (Array2<f64>, Array4<f64>) {
    let (o, v) = (ints.nocc, ints.nvir);
    let mut clock = Instant::now();

    let tau = form_tau(t1, t2, 1.0);
    let ladder = ints.ladder.apply(&tau);
    timings.ladder += lap(&mut clock);

    let mut r1 = ints.fov.clone();
    let mut r2h = Array4::<f64>::zeros((o, o, v, v));
    let mut fock = form_fock_intermediates(ints, t1);
    let mut w_exchange = exchange_ring_from_ovvv(ints, t1);
    add_ovvv_fock_terms(ints, t1, &mut fock.fvv);
    timings.other_terms += lap(&mut clock);

    add_ovvv_tau_term(ints, t1, &tau, &mut r2h);
    timings.ring_terms += lap(&mut clock);

    let mut w_direct = direct_ring_from_ovvv(ints, t1);
    add_ovvv_singles_term(ints, t2, &mut r1);
    let woooo = form_woooo(ints, t1, &tau);
    add_ovoo_terms(ints, t1, &mut fock.foo, &mut w_direct, &mut w_exchange, &mut r2h);
    add_oovv_terms(ints, t1, &mut r1, &mut fock.fov, &mut w_direct, &mut w_exchange, &mut r2h);
    add_t1_t1_terms(ints, t1, &mut r2h);
    add_theta_fock_terms(ints, t1, t2, &mut fock.foo, &mut fock.fvv);
    timings.other_terms += lap(&mut clock);

    grow_exchange_ring(ints, t1, t2, &mut w_exchange);
    apply_exchange_ring(t2, &w_exchange, &mut r2h);
    grow_direct_ring(ints, t1, t2, &mut w_direct);
    apply_direct_ring(t2, &w_direct, &mut r2h);
    timings.ring_terms += lap(&mut clock);

    add_closing_singles_terms(ints, t2, &fock.fov, &mut r1);
    gemm(false, false, o * o, v * v, o * o, 0.5, flat(&woooo), flat(&tau), 1.0, flat_mut(&mut r2h));
    add_fock_closing_terms(t1, t2, &fock, &mut r1, &mut r2h);
    let updated = divide_by_denominators(ints, r1, &r2h, &ladder);
    timings.other_terms += lap(&mut clock);
    updated
}

/// `t1 = r1 / D_ia`, `t2 = (r2h + r2h(ji,ba) + L) / D_ijab`.
fn divide_by_denominators(
    ints: &CcsdIntegrals,
    mut r1: Array2<f64>,
    r2h: &Array4<f64>,
    ladder: &Array4<f64>,
) -> (Array2<f64>, Array4<f64>) {
    let (o, v) = (ints.nocc, ints.nvir);
    let (e_o, e_v) = (&ints.e_occ, &ints.e_vir);
    for i in 0..o {
        for a in 0..v {
            r1[[i, a]] /= e_o[i] - e_v[a];
        }
    }
    let mut t2 = Array4::<f64>::zeros((o, o, v, v));
    t2.axis_iter_mut(Axis(0)).into_par_iter().enumerate().for_each(|(i, mut slab)| {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let residual = r2h[[i, j, a, b]] + r2h[[j, i, b, a]] + ladder[[i, j, a, b]];
                    slab[[j, a, b]] = residual / (e_o[i] + e_o[j] - e_v[a] - e_v[b]);
                }
            }
        }
    });
    (r1, t2)
}
