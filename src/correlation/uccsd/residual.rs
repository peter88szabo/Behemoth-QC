//! The UCCSD residual `<mu| exp(-T) H exp(T) |0>` in the T1-dressed form.
//!
//! With `H~ = exp(-T1) H exp(T1)` the singles disappear into the integrals
//! (`factors.rs`), and the equations are those of Stanton and Gauss (JCP 94,
//! 4334 (1991)) at `T1 = 0` with dressed `f~` and `<pq||rs>~`; dressed
//! quantities are not Hermitian, so every integral keeps its creation indices
//! on the left (`<ab||ij>~`, `f~_ai`). The doubles quadratic term is kept
//! whole in `W_mnij` (factor 1/2), so the ladder needs no quadratic part:
//!
//! ```text
//! Y_s[Q, m a]  = sum_(n f) B_ov[Q, n f] t_mn^af               (both spins of n f)
//! F_ae = f~_ae - sum_Qm B[Q,me] Y[Q,ma]     F_mi = f~_mi + sum_Qe B[Q,me] Y[Q,ie]
//! W_mnij = <mn||ij>~ + 1/2 sum_ef t_ij^ef <mn||ef>
//! W_mbej = <mb||ej>~ - 1/2 sum_nf t_jn^fb <mn||ef>
//! O1_ia  = f~_ai + sum_me t_im^ae f~_me + sum_Qe B~[Q,ae] Y[Q,ie] - sum_Qm B~[Q,mi] Y[Q,ma]
//! O2     = <ab||ij>~ + P(ab) t_ij^ae F_be - P(ij) t_im^ab F_mj + 1/2 t_mn^ab W_mnij
//!          + 1/2 t_ij^ef <ab||ef>~ + P(ij) P(ab) t_im^ae W_mbej
//! ```
//!
//! The ring term runs on compound pair spaces, in which it keeps its
//! spin-orbital form `W = D + 1/2 Q t`, `R = t W`: the spin-conserving space
//! SC = (i a)_alpha + (i a)_beta and the spin-flip spaces F1 = (i_alpha a_beta),
//! F2 = (i_beta a_alpha). Every block of these matrices is dense, so one GEMM
//! chain on SC and two short ones on F1/F2 give all ring contributions.

use anyhow::Result;
use ndarray::{concatenate, s, Array2, Array4, ArrayBase, Axis, Data, Ix2};
use rayon::prelude::*;

use super::amplitudes::{Amplitudes, CompoundCoulomb};
use super::factors::{block, block_swapped, dress_matrix, two_electron_fock, SpinFactors};
use super::ladder::{block_rows, ladder, ladder_by_pairs, ladder_flops};
use super::reference::OpenShellReference;
use super::spaces::SpinSpace;
use super::stored_blocks::StoredBlocks;
use super::stored_ladder::{stored_doubles, StoredLadder};
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::numeric::tensor_contractions::row_major_gemm;

/// `op(a) op(b)`; `a` and `b` may be owned arrays or views (a view in
/// standard layout is used in place, without a copy).
pub(super) fn mm<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(ta: bool, a: &ArrayBase<S1, Ix2>, tb: bool, b: &ArrayBase<S2, Ix2>) -> Array2<f64> {
    let (m, k) = if ta { (a.ncols(), a.nrows()) } else { a.dim() };
    let n = if tb { b.nrows() } else { b.ncols() };
    let mut c = Array2::<f64>::zeros((m, n));
    mm_into(1.0, ta, a, tb, b, 0.0, &mut c);
    debug_assert_eq!(if tb { b.ncols() } else { b.nrows() }, k);
    c
}

/// `c = alpha op(a) op(b) + beta c`.
pub(super) fn mm_into<S1: Data<Elem = f64>, S2: Data<Elem = f64>>(
    alpha: f64,
    ta: bool,
    a: &ArrayBase<S1, Ix2>,
    tb: bool,
    b: &ArrayBase<S2, Ix2>,
    beta: f64,
    c: &mut Array2<f64>,
) {
    let (m, k) = if ta { (a.ncols(), a.nrows()) } else { a.dim() };
    let n = if tb { b.nrows() } else { b.ncols() };
    assert_eq!(c.dim(), (m, n));
    if m == 0 || n == 0 {
        return;
    }
    let (lda, ldb) = (a.ncols(), b.ncols());
    let (a, b) = (a.as_standard_layout(), b.as_standard_layout());
    row_major_gemm(
        ta,
        tb,
        m,
        n,
        k,
        alpha,
        a.as_slice().expect("standard layout"),
        lda,
        b.as_slice().expect("standard layout"),
        ldb,
        beta,
        c.as_slice_mut().expect("standard layout"),
        n,
    );
}

/// Everything that stays fixed during the iterations.
pub(super) struct Constants {
    pub spaces: [SpinSpace; 2],
    pub factors: SpinFactors,
    /// Reference Fock matrices over the correlated orbitals, occupied first.
    pub fock_active: [Array2<f64>; 2],
    /// `f^s - G^s[B]` over all MOs: the one-electron operator the dressing
    /// transforms, so that the dressed Fock equals the reference Fock at
    /// `t1 = 0` even when `B` only approximates the integrals (RI).
    pub h_eff: [Array2<f64>; 2],
    /// `B_ov` of both spins side by side, `[Q, SC]`.
    pub b_sc: Array2<f64>,
    /// `B_ov^s[Q, (m,e)]`.
    pub b_ov: [Array2<f64>; 2],
    /// `B_ov^s` as `[m, (Q, e)]`.
    pub b_ov_mqe: [Array2<f64>; 2],
    /// `(me|nf)` over SC.
    pub coulomb: Array2<f64>,
    /// `<mn||ef>` over SC x SC, F2 x F1 and F1 x F2.
    pub q_sc: Array2<f64>,
    pub q_f2f1: Array2<f64>,
    pub q_f1f2: Array2<f64>,
    /// The undressed ladder stored once, when it fits `max_memory_mb`;
    /// otherwise the ladder is rebuilt from the dressed factors (`ladder.rs`).
    pub stored_ladder: Option<StoredLadder>,
    /// Undressed four-index blocks for the rank-free residual
    /// (`residual_stored.rs`), stored together with the ladder.
    pub stored_blocks: Option<StoredBlocks>,
    /// Iterate with the rank-free residual: the blocks are stored and the
    /// factor rank exceeds `RANK_FREE_RATIO` times the orbitals.
    pub rank_free: bool,
    pub max_memory_mb: usize,
}

/// Factor rank, in units of the number of orbitals, above which the
/// rank-free residual is faster than the factor-based one. Measured on
/// phenyl/cc-pVDZ (one process, alternating): RI (rank 4x) factor-based
/// 1.80-2.05 s per residual against 2.16-2.33 s rank-free; Cholesky 1e-10
/// (rank 19x) 3.5-3.8 s against 2.4-3.0 s; linear crossover near 7x.
const RANK_FREE_RATIO: usize = 6;

impl Constants {
    pub fn new(reference: &OpenShellReference, factors: &CholeskyFactors, frozen: usize, max_memory_mb: usize) -> Result<Self> {
        let nmo = reference.coefficients[0].ncols();
        let spaces = [0, 1].map(|s| SpinSpace { nmo, nocc: reference.electrons[s], frozen });
        let factors = SpinFactors::new(factors, &reference.coefficients)?;
        let fock_mo = [0, 1].map(|s| {
            let c = &reference.coefficients[s];
            c.t().dot(&reference.fock_ao[s]).dot(c)
        });
        let g = two_electron_fock(&factors.full, &spaces);
        let h_eff = [&fock_mo[0] - &g[0], &fock_mo[1] - &g[1]];
        let fock_active = [0, 1].map(|s| fock_mo[s].slice(s![frozen.., frozen..]).to_owned());
        let b_ov = [0, 1].map(|s| block(&factors.full[s], nmo, spaces[s].occ(), spaces[s].vir()));
        let b_sc = concatenate![Axis(1), b_ov[0].view(), b_ov[1].view()];
        let b_ov_mqe = [0, 1].map(|s| to_mqe(&b_ov[s], spaces[s].o(), spaces[s].v()));
        let coulomb = mm(true, &b_sc, false, &b_sc);
        let (o, v) = ([spaces[0].o(), spaces[1].o()], [spaces[0].v(), spaces[1].v()]);
        let off = [0, o[0] * v[0]];
        // <mn||ef>: Coulomb everywhere, exchange (mf|ne) in the same-spin blocks.
        let mut q_sc = coulomb.clone();
        for sp in 0..2 {
            let (os, vs) = (o[sp], v[sp]);
            for m in 0..os {
                for e in 0..vs {
                    for n in 0..os {
                        for f in 0..vs {
                            q_sc[[off[sp] + m * vs + e, off[sp] + n * vs + f]] -= coulomb[[off[sp] + m * vs + f, off[sp] + n * vs + e]];
                        }
                    }
                }
            }
        }
        // <Mn||eF> = -(MF|ne): rows (M e) in F2, columns (n F) in F1.
        let q_f2f1 = Array2::from_shape_fn((o[1] * v[0], o[0] * v[1]), |(r, c)| {
            let (big_m, e) = (r / v[0], r % v[0]);
            let (n, big_f) = (c / v[1], c % v[1]);
            -coulomb[[off[1] + big_m * v[1] + big_f, off[0] + n * v[0] + e]]
        });
        // <mN||Ef> = -(mf|NE): rows (m E) in F1, columns (N f) in F2.
        let q_f1f2 = Array2::from_shape_fn((o[0] * v[1], o[1] * v[0]), |(r, c)| {
            let (m, big_e) = (r / v[1], r % v[1]);
            let (big_n, f) = (c / v[0], c % v[0]);
            -coulomb[[off[0] + m * v[0] + f, off[1] + big_n * v[1] + big_e]]
        });
        let stored_mb = (stored_doubles(o, v) + StoredBlocks::doubles(o, v)) * 8 / 1_000_000;
        let held_mb = (2 * factors.full[0].len() + b_sc.len() + 4 * coulomb.len()) * 8 / 1_000_000;
        // The iterations need the amplitude work arrays and at least a short
        // DIIS history next to the blocks (`ITERATION_WORK_COPIES`,
        // `MIN_DIIS_DEPTH` in the driver).
        let iteration_mb = (super::driver::ITERATION_WORK_COPIES + 2 * super::driver::MIN_DIIS_DEPTH)
            * super::driver::amplitude_doubles(o, v)
            * 8
            / 1_000_000;
        let (stored_ladder, stored_blocks) = if held_mb + stored_mb + iteration_mb < max_memory_mb {
            let b_vv = [0, 1].map(|s| block(&factors.full[s], nmo, spaces[s].vir(), spaces[s].vir()));
            let b_oo = [0, 1].map(|s| block(&factors.full[s], nmo, spaces[s].occ(), spaces[s].occ()));
            let blocks = StoredBlocks::new(&b_sc, &b_oo, &b_vv);
            (Some(StoredLadder::new(&b_vv, &blocks.ovvv, o, v)), Some(blocks))
        } else {
            (None, None)
        };
        let rank_free = stored_blocks.is_some() && factors.rank > RANK_FREE_RATIO * nmo;
        Ok(Self {
            spaces,
            factors,
            fock_active,
            h_eff,
            b_sc,
            b_ov,
            b_ov_mqe,
            coulomb,
            q_sc,
            q_f2f1,
            q_f1f2,
            stored_ladder,
            rank_free,
            stored_blocks,
            max_memory_mb,
        })
    }

    pub fn o(&self) -> [usize; 2] {
        [self.spaces[0].o(), self.spaces[1].o()]
    }

    pub fn v(&self) -> [usize; 2] {
        [self.spaces[0].v(), self.spaces[1].v()]
    }

    /// Doubles held for the whole iteration: factors, Coulomb blocks and,
    /// when stored, the ladder and the integral blocks.
    pub fn held_doubles(&self) -> usize {
        let (o, v) = (self.o(), self.v());
        let mut held = self.factors.full[0].len() + self.factors.full[1].len() + self.b_sc.len();
        held += (0..2).map(|s| self.b_ov[s].len() + self.b_ov_mqe[s].len() + self.h_eff[s].len()).sum::<usize>();
        held += self.coulomb.len() + self.q_sc.len() + self.q_f2f1.len() + self.q_f1f2.len();
        if self.stored_ladder.is_some() {
            held += super::stored_ladder::stored_doubles(o, v);
        }
        if self.stored_blocks.is_some() {
            held += super::stored_blocks::StoredBlocks::doubles(o, v);
        }
        held
    }

    pub fn compound_coulomb(&self) -> CompoundCoulomb<'_> {
        CompoundCoulomb { o: self.o(), v: self.v(), matrix: &self.coulomb }
    }
}

/// `[Q, (m, e)]` as `[m, (Q, e)]`.
fn to_mqe(source: &Array2<f64>, o: usize, v: usize) -> Array2<f64> {
    let rank = source.nrows();
    Array2::from_shape_fn((o, rank * v), |(m, qe)| source[[qe / v.max(1), m * v + qe % v.max(1)]])
}

/// Seconds spent in the stages of one residual, accumulated by the driver.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ResidualTimes {
    pub dressing: f64,
    pub singles_and_fock: f64,
    pub hole_hole: f64,
    pub ladder: f64,
    pub rings: f64,
}

/// The residual for amplitudes `t`.
pub(super) fn residual(c: &Constants, t: &Amplitudes, times: &mut ResidualTimes) -> Amplitudes {
    use std::time::Instant;
    let (o, v) = (c.o(), c.v());
    let nmo = c.spaces[0].nmo;
    let sc = o[0] * v[0] + o[1] * v[1];
    let off = [0, o[0] * v[0]];
    let mut out = Amplitudes::zeros(o, v);

    // Dressing and the dressed Fock matrix.
    let clock = Instant::now();
    let dressed = c.factors.dressed(&c.spaces, [&t.t1[0], &t.t1[1]]);
    let fock = dressed_fock(c, &dressed, t);
    let (occ, vir) = ([c.spaces[0].occ(), c.spaces[1].occ()], [c.spaces[0].vir(), c.spaces[1].vir()]);
    let foo = [0, 1].map(|s| fock[s].slice(s![occ[s].clone(), occ[s].clone()]).to_owned());
    let fov = [0, 1].map(|s| fock[s].slice(s![occ[s].clone(), vir[s].clone()]).to_owned());
    let fvo = [0, 1].map(|s| fock[s].slice(s![vir[s].clone(), occ[s].clone()]).to_owned());
    let fvv = [0, 1].map(|s| fock[s].slice(s![vir[s].clone(), vir[s].clone()]).to_owned());
    let oo = [0, 1].map(|s| block(&dressed[s], nmo, occ[s].clone(), occ[s].clone())); // [Q,(m,i)]
    let vo_swapped = [0, 1].map(|s| block_swapped(&dressed[s], nmo, vir[s].clone(), occ[s].clone())); // [Q,(i,a)]
    let vv = [0, 1].map(|s| block(&dressed[s], nmo, vir[s].clone(), vir[s].clone())); // [Q,(a,e)]
    let vv_swapped = [0, 1].map(|s| block_swapped(&dressed[s], nmo, vir[s].clone(), vir[s].clone())); // [Q,(f,b)]
    drop(dressed);
    times.dressing += clock.elapsed().as_secs_f64();

    // Compound amplitude matrices.
    let clock = Instant::now();
    let t_sc = compound_sc(t, o, v);
    let t_f1f2 = Array2::from_shape_fn((o[0] * v[1], o[1] * v[0]), |(r, col)| {
        let (i, big_b) = (r / v[1], r % v[1]);
        let (big_m, e) = (col / v[0], col % v[0]);
        -t.t2ab[[i, big_m, e, big_b]]
    });
    let t_f2f1 = Array2::from_shape_fn((o[1] * v[0], o[0] * v[1]), |(r, col)| {
        let (big_j, a) = (r / v[0], r % v[0]);
        let (m, big_e) = (col / v[1], col % v[1]);
        -t.t2ab[[m, big_j, a, big_e]]
    });

    // Y, F and the singles.
    let y_sc = mm(false, &c.b_sc, true, &t_sc); // [Q, SC]
    let rank = c.b_sc.nrows();
    let y = [0, 1].map(|s| y_sc.slice(s![.., off[s]..off[s] + o[s] * v[s]]).to_owned()); // [Q,(m,a)]
    let y_iqe = [0, 1].map(|s| to_mqe(&y[s], o[s], v[s])); // [i,(Q,e)]
    let f_vv = [0, 1].map(|s| {
        let mut f = fvv[s].clone();
        let yq = y[s].clone().into_shape((rank * o[s], v[s])).expect("shape");
        let bq = c.b_ov[s].clone().into_shape((rank * o[s], v[s])).expect("shape");
        mm_into(-1.0, true, &yq, false, &bq, 1.0, &mut f);
        f
    });
    let f_oo = [0, 1].map(|s| {
        let mut f = foo[s].clone();
        mm_into(1.0, false, &c.b_ov_mqe[s], true, &y_iqe[s], 1.0, &mut f);
        f
    });
    let fov_sc: Vec<f64> = fov[0].iter().chain(fov[1].iter()).copied().collect();
    let t_fov = t_sc.dot(&ndarray::Array1::from(fov_sc));
    for sp in 0..2 {
        let vv_aqe = to_mqe(&vv[sp], v[sp], v[sp]); // [a,(Q,e)]
        let particle = mm(false, &vv_aqe, true, &y_iqe[sp]); // [a, i]
        let oo_q = oo[sp].clone().into_shape((rank * o[sp], o[sp])).expect("shape"); // [(Q,m), i]
        let yq = y[sp].clone().into_shape((rank * o[sp], v[sp])).expect("shape"); // [(Q,m), a]
        let hole = mm(true, &oo_q, false, &yq); // [i, a]
        for i in 0..o[sp] {
            for a in 0..v[sp] {
                out.t1[sp][[i, a]] = fvo[sp][[a, i]] + t_fov[off[sp] + i * v[sp] + a] + particle[[a, i]] - hole[[i, a]];
            }
        }
    }
    times.singles_and_fock += clock.elapsed().as_secs_f64();

    // Driving terms <ab||ij>~ and the hole-hole terms.
    let clock = Instant::now();
    let vo_sc = concatenate![Axis(1), vo_swapped[0].view(), vo_swapped[1].view()];
    let driving = mm(true, &vo_sc, false, &vo_sc); // (ai|bj)~ as [(ia),(jb)]
    add_same_spin_antisymmetrised(&mut out.t2aa, &driving, 0, o[0], v[0]);
    add_same_spin_antisymmetrised(&mut out.t2bb, &driving, off[1], o[1], v[1]);
    out.t2ab.indexed_iter_mut().for_each(|((i, j, a, b), x)| *x += driving[[i * v[0] + a, off[1] + j * v[1] + b]]);
    // F terms.
    add_fock_terms_same_spin(&mut out.t2aa, &t.t2aa, &f_vv[0], &f_oo[0]);
    add_fock_terms_same_spin(&mut out.t2bb, &t.t2bb, &f_vv[1], &f_oo[1]);
    add_fock_terms_mixed(&mut out.t2ab, &t.t2ab, &f_vv, &f_oo);
    // W_mnij; z = sum_ef t_ij^ef (me|nf) also serves the ladder corrections.
    let mut z = Vec::with_capacity(3);
    for (sp, target, amps) in [(0usize, &mut out.t2aa, &t.t2aa), (1, &mut out.t2bb, &t.t2bb)] {
        let (w, zs) = hole_hole(&oo[sp], &oo[sp], &c.coulomb, off[sp], off[sp], amps, o[sp], o[sp], v[sp], v[sp], true);
        add_hole_hole(target, &w, amps, 0.5);
        z.push(zs);
    }
    let (w_ab, z_ab) = hole_hole(&oo[0], &oo[1], &c.coulomb, off[0], off[1], &t.t2ab, o[0], o[1], v[0], v[1], false);
    add_hole_hole(&mut out.t2ab, &w_ab, &t.t2ab, 1.0);
    z.push(z_ab);
    times.hole_hole += clock.elapsed().as_secs_f64();

    // Ladder.
    let clock = Instant::now();
    match &c.stored_ladder {
        Some(stored) => {
            out.t2aa += &stored.same_spin(0, &t.t2aa, &t.t1[0], &z[0]);
            out.t2bb += &stored.same_spin(1, &t.t2bb, &t.t1[1], &z[1]);
            out.t2ab += &stored.opposite_spin(&t.t2ab, &t.t1, &z[2]);
        }
        None => {
            // Whichever route needs fewer flops (`ladder_flops`): rebuilding
            // `(ae|bf)~` per block, or contracting pair by pair.
            let rank = vv[0].nrows();
            for (sp, up, target, amps) in [(0usize, 0usize, &mut out.t2aa, &t.t2aa), (1, 1, &mut out.t2bb, &t.t2bb), (0, 1, &mut out.t2ab, &t.t2ab)] {
                let same_spin = sp == up;
                let (block_cost, pair_cost) = ladder_flops(o[sp], o[up], v[sp], v[up], rank, same_spin);
                *target += &if pair_cost < block_cost {
                    ladder_by_pairs(amps, &vv[sp], &vv[up], same_spin)
                } else {
                    ladder(amps, &vv[sp], &vv_swapped[up], block_rows(v[sp], v[up], c.max_memory_mb))
                };
            }
        }
    }
    times.ladder += clock.elapsed().as_secs_f64();

    // Rings on the compound spaces.
    let clock = Instant::now();
    let mut d_sc = mm(true, &c.b_sc, false, &vo_sc); // (me|bj)~ as [(me),(jb)]
    for sp in 0..2 {
        // -(mj|be)~ in the same-spin blocks.
        let exchange = mm(true, &oo[sp], false, &vv[sp]); // [(m,j),(b,e)]
        let (os, vs) = (o[sp], v[sp]);
        for m in 0..os {
            for e in 0..vs {
                for j in 0..os {
                    for b in 0..vs {
                        d_sc[[off[sp] + m * vs + e, off[sp] + j * vs + b]] -= exchange[[m * os + j, b * vs + e]];
                    }
                }
            }
        }
    }
    let mut w_sc = d_sc;
    mm_into(0.5, false, &c.q_sc, false, &t_sc, 1.0, &mut w_sc);
    let r_sc = mm(false, &t_sc, false, &w_sc);
    // F2 x F2: -(MJ|ae)~ ;  F1 x F1: -(mi|BE)~.
    let g_f2 = mm(true, &oo[1], false, &vv[0]); // [(M,J),(a,e)]
    let mut w_f2 = Array2::from_shape_fn((o[1] * v[0], o[1] * v[0]), |(r, col)| {
        let (big_m, e) = (r / v[0], r % v[0]);
        let (big_j, a) = (col / v[0], col % v[0]);
        -g_f2[[big_m * o[1] + big_j, a * v[0] + e]]
    });
    mm_into(0.5, false, &c.q_f2f1, false, &t_f1f2, 1.0, &mut w_f2);
    let r_f1f2 = mm(false, &t_f1f2, false, &w_f2); // [(iB),(Ja)]
    let g_f1 = mm(true, &oo[0], false, &vv[1]); // [(m,i),(B,E)]
    let mut w_f1 = Array2::from_shape_fn((o[0] * v[1], o[0] * v[1]), |(r, col)| {
        let (m, big_e) = (r / v[1], r % v[1]);
        let (i, big_b) = (col / v[1], col % v[1]);
        -g_f1[[m * o[0] + i, big_b * v[1] + big_e]]
    });
    mm_into(0.5, false, &c.q_f1f2, false, &t_f2f1, 1.0, &mut w_f1);
    let r_f2f1 = mm(false, &t_f2f1, false, &w_f1); // [(Ja),(iB)]
    add_rings_same_spin(&mut out.t2aa, &r_sc, 0, o[0], v[0]);
    add_rings_same_spin(&mut out.t2bb, &r_sc, off[1], o[1], v[1]);
    out.t2ab.indexed_iter_mut().for_each(|((i, j, a, b), x)| {
        let (ia, jb) = (i * v[0] + a, off[1] + j * v[1] + b);
        *x += r_sc[[ia, jb]] - r_f2f1[[j * v[0] + a, i * v[1] + b]] - r_f1f2[[i * v[1] + b, j * v[0] + a]] + r_sc[[jb, ia]];
    });
    times.rings += clock.elapsed().as_secs_f64();
    let _ = sc;
    out
}

/// The Fock matrices of the dressed Hamiltonian over all MOs:
/// `(1 - T) h_eff (1 + T) + G[B~]` from the dressed factors.
pub(super) fn dressed_fock(c: &Constants, dressed: &[Vec<f64>; 2], t: &Amplitudes) -> [Array2<f64>; 2] {
    let g = two_electron_fock(dressed, &c.spaces);
    [0, 1].map(|s| {
        let mut h = c.h_eff[s].clone();
        let mut scratch = Vec::new();
        dress_matrix(h.as_slice_mut().unwrap(), &c.spaces[s], t.t1[s].as_slice().unwrap(), &mut scratch);
        h + &g[s]
    })
}

/// `t[(ia),(me)] = t_im^ae` over SC: blocks `t2aa`, `t2ab`, its transpose, `t2bb`.
pub(super) fn compound_sc(t: &Amplitudes, o: [usize; 2], v: [usize; 2]) -> Array2<f64> {
    let off = [0, o[0] * v[0]];
    let sc = off[1] + o[1] * v[1];
    let mut out = Array2::<f64>::zeros((sc, sc));
    out.axis_iter_mut(Axis(0)).into_par_iter().enumerate().for_each(|(row, mut line)| {
        let (s, local) = if row < off[1] { (0, row) } else { (1, row - off[1]) };
        let (i, a) = (local / v[s], local % v[s]);
        for m in 0..o[0] {
            for e in 0..v[0] {
                line[m * v[0] + e] = if s == 0 { t.t2aa[[i, m, a, e]] } else { t.t2ab[[m, i, e, a]] };
            }
        }
        for m in 0..o[1] {
            for e in 0..v[1] {
                line[off[1] + m * v[1] + e] = if s == 0 { t.t2ab[[i, m, a, e]] } else { t.t2bb[[i, m, a, e]] };
            }
        }
    });
    out
}

/// `target[i,j,a,b] += x[(ia),(jb)] - x[(ja),(ib)]` for a same-spin block at
/// compound offset `off` (the driving term `(ai|bj) - (aj|bi)`).
pub(super) fn add_same_spin_antisymmetrised(target: &mut Array4<f64>, x: &Array2<f64>, off: usize, _o: usize, v: usize) {
    target.indexed_iter_mut().for_each(|((i, j, a, b), value)| {
        *value += x[[off + i * v + a, off + j * v + b]] - x[[off + j * v + a, off + i * v + b]];
    });
}

/// `P(ij) P(ab) R_ij^ab` with `R_ij^ab = r[(ia),(jb)]`.
pub(super) fn add_rings_same_spin(target: &mut Array4<f64>, r: &Array2<f64>, off: usize, _o: usize, v: usize) {
    target.indexed_iter_mut().for_each(|((i, j, a, b), value)| {
        let at = |p: usize, x: usize, q: usize, y: usize| r[[off + p * v + x, off + q * v + y]];
        *value += at(i, a, j, b) - at(j, a, i, b) - at(i, b, j, a) + at(j, b, i, a);
    });
}

/// `P(ab) sum_e t_ij^ae F_be - P(ij) sum_m t_im^ab F_mj`, same spin.
pub(super) fn add_fock_terms_same_spin(target: &mut Array4<f64>, t: &Array4<f64>, f_vv: &Array2<f64>, f_oo: &Array2<f64>) {
    let (o, _, v, _) = t.dim();
    let particle = mm(false, &t.clone().into_shape((o * o * v, v)).unwrap(), true, f_vv); // [(i,j,a), b]
    let particle = particle.into_shape((o, o, v, v)).unwrap();
    let t_m = crate::correlation::ccsd::permuted(t, crate::correlation::ccsd::axes("mijb", "imjb")); // t[i,m,a,b] -> [m, i, a, b]
    let hole = mm(true, f_oo, false, &t_m.into_shape((o, o * v * v)).unwrap()); // [j, (i,a,b)]
    let hole = hole.into_shape((o, o, v, v)).unwrap(); // [j, i, a, b]
    target.indexed_iter_mut().for_each(|((i, j, a, b), value)| {
        *value += particle[[i, j, a, b]] - particle[[i, j, b, a]] - hole[[j, i, a, b]] + hole[[i, j, a, b]];
    });
}

/// The Fock terms of the alpha-beta block:
/// `sum_E t_iJ^aE F_BE + sum_e t_iJ^eB F_ae - sum_M t_iM^aB F_MJ - sum_m t_mJ^aB F_mi`.
pub(super) fn add_fock_terms_mixed(target: &mut Array4<f64>, t: &Array4<f64>, f_vv: &[Array2<f64>; 2], f_oo: &[Array2<f64>; 2]) {
    let (oa, ob, va, vb) = t.dim();
    let p_beta = mm(false, &t.clone().into_shape((oa * ob * va, vb)).unwrap(), true, &f_vv[1]).into_shape((oa, ob, va, vb)).unwrap();
    let t_e = crate::correlation::ccsd::permuted(t, crate::correlation::ccsd::axes("iJBe", "iJeB")); // [i,J,B,e]
    let p_alpha = mm(false, &t_e.into_shape((oa * ob * vb, va)).unwrap(), true, &f_vv[0]).into_shape((oa, ob, vb, va)).unwrap(); // [i,J,B,a]
    let t_m = crate::correlation::ccsd::permuted(t, crate::correlation::ccsd::axes("MiaB", "iMaB")); // [M,i,a,B]
    let h_beta = mm(true, &f_oo[1], false, &t_m.into_shape((ob, oa * va * vb)).unwrap()).into_shape((ob, oa, va, vb)).unwrap(); // [J,i,a,B]
    let h_alpha = mm(true, &f_oo[0], false, &t.clone().into_shape((oa, ob * va * vb)).unwrap()).into_shape((oa, ob, va, vb)).unwrap(); // [i,J,a,B]
    target.indexed_iter_mut().for_each(|((i, j, a, b), value)| {
        *value += p_beta[[i, j, a, b]] + p_alpha[[i, j, b, a]] - h_beta[[j, i, a, b]] - h_alpha[[i, j, a, b]];
    });
}

/// `W[(m,n),(i,j)] = (mi|nj)~ [- (mj|ni)~] + sum_ef t_ij^ef (me|nf)` (the
/// exchange and the factor 1/2 * 2 of the antisymmetrised quadratic term for
/// a same-spin block, `same_spin`).
#[allow(clippy::too_many_arguments)]
fn hole_hole(
    oo_left: &Array2<f64>,
    oo_right: &Array2<f64>,
    coulomb: &Array2<f64>,
    off_left: usize,
    off_right: usize,
    t: &Array4<f64>,
    o1: usize,
    o2: usize,
    v1: usize,
    v2: usize,
    same_spin: bool,
) -> (Array2<f64>, Array2<f64>) {
    let gram = mm(true, oo_left, false, oo_right); // [(m,i),(n,j)]
    // (me|nf) as [(m,n),(e,f)].
    let c_mnef = Array2::from_shape_fn((o1 * o2, v1 * v2), |(mn, ef)| {
        let (m, n) = (mn / o2, mn % o2);
        let (e, f) = (ef / v2, ef % v2);
        coulomb[[off_left + m * v1 + e, off_right + n * v2 + f]]
    });
    let t2 = t.clone().into_shape((o1 * o2, v1 * v2)).unwrap();
    let z = mm(false, &c_mnef, true, &t2); // [(m,n),(i,j)]
    let mut w = z.clone();
    w.indexed_iter_mut().for_each(|((mn, ij), value)| {
        let (m, n) = (mn / o2, mn % o2);
        let (i, j) = (ij / o2, ij % o2);
        *value += gram[[m * o1 + i, n * o2 + j]];
        if same_spin {
            *value -= gram[[m * o1 + j, n * o2 + i]];
        }
    });
    (w, z)
}

/// `target[i,j,a,b] += scale sum_mn t_mn^ab W[(m,n),(i,j)]`.
pub(super) fn add_hole_hole(target: &mut Array4<f64>, w: &Array2<f64>, t: &Array4<f64>, scale: f64) {
    let (o1, o2, v1, v2) = t.dim();
    let t2 = t.clone().into_shape((o1 * o2, v1 * v2)).unwrap();
    let mut flat = target.view_mut().into_shape((o1 * o2, v1 * v2)).unwrap().to_owned();
    mm_into(scale, true, w, false, &t2, 1.0, &mut flat);
    target.assign(&flat.into_shape((o1, o2, v1, v2)).unwrap());
}
