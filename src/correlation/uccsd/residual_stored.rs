//! The UCCSD residual on stored undressed blocks: no sum over the factor
//! index in the iterations.
//!
//! Same equations as `residual.rs`. Every T1-dressed integral is written as
//! the undressed block plus contractions with `t1`: a virtual creator `a`
//! becomes `a - t_k^a k`, an occupied annihilator `i` becomes
//! `i + c t_i^c`. For the driving term
//!
//! ```text
//! (ai|bj)~ = H_VO[(ia),(jb)] + sum_c H_VV'[(ac),(jb)] t_i^c
//!          - sum_k t_k^a ( H_OO[(ki),(jb)] + sum_c H_OV'[(kc),(jb)] t_i^c )
//! ```
//!
//! where `H_X` carry the right pair `(bj)` dressed (fully for VO and OO, its
//! creator only for VV' and OV'). The four pieces with both `i` and `j`
//! virtual-dressed are `sum_cd t_i^c t_j^d (ac|bd)~`, which is the ladder
//! applied to `t1 x t1`: the ladder runs on `tau' = t2 + t1 x t1` instead.
//! `H_VO` is the dressed ring block `(me|bj)~` itself. The singles and the F
//! intermediates contract `t` with `(ov|ov)`, `(ov|vv)` and `(ov|oo)`. Only
//! the dressed Fock matrix (`rank * n^2 * o`) still uses the factors.

use ndarray::{s, Array2, Array4};
use rayon::prelude::*;

use super::amplitudes::Amplitudes;
use super::residual::{
    add_fock_terms_mixed, add_fock_terms_same_spin, add_hole_hole, add_rings_same_spin, add_same_spin_antisymmetrised,
    compound_sc, dressed_fock, mm, mm_into, Constants, ResidualTimes,
};
use super::stored_blocks::StoredBlocks;
use super::stored_ladder::StoredLadder;

/// `[rows, cols]` filled by `f(r, c)`, rows in parallel.
fn fill(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f64 + Sync) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((rows, cols));
    if rows * cols > 0 {
        out.as_slice_mut().unwrap().par_chunks_mut(cols).enumerate().for_each(|(r, line)| {
            for (col, x) in line.iter_mut().enumerate() {
                *x = f(r, col);
            }
        });
    }
    out
}

/// Sizes and compound offsets.
struct Dims {
    o: [usize; 2],
    v: [usize; 2],
    off: [usize; 2],
    sc: usize,
}

impl Dims {
    fn sc_index(&self, s: usize, i: usize, a: usize) -> usize {
        self.off[s] + i * self.v[s] + a
    }
}

/// `(me|bj)~` for every `(me)` in SC and `(j,b)` of spin `u`: the right pair
/// dressed, `(me|bj) + (me|bd) t_j^d - t_l^b [(me|lj) + (me|ld) t_j^d]`.
fn dressed_right_coulomb(d: &Dims, k: &Array2<f64>, blocks: &StoredBlocks, t1: &Array2<f64>, u: usize) -> Array2<f64> {
    let (o, v, sc) = (d.o[u], d.v[u], d.sc);
    let cols = d.off[u]..d.off[u] + o * v;
    // (me|bd) t_j^d -> [(me), b, j]
    let ovvv = blocks.ovvv[u].view().into_shape((sc * v, v)).unwrap();
    let term2 = mm(false, &ovvv, true, t1); // [(me,b), j]
    // U[(me),(l,j)] = (me|lj) + (me|ld) t_j^d
    let k_block = k.slice(s![.., cols.clone()]).to_owned().into_shape((sc * o, v)).unwrap(); // [(me,l), d]
    let u_part = mm(false, &k_block, true, t1).into_shape((sc, o * o)).unwrap() + &blocks.ovoo[u]; // [(me),(l,j)]
    // -t_l^b U[(me), l, j] -> [b, (me, j)]
    let u_l = fill(o, sc * o, |l, mej| u_part[[mej / o, l * o + mej % o]]);
    let term3 = mm(true, &u_l, false, t1); // [(me, j), b]
    fill(sc, o * v, |me, jb| {
        let (j, b) = (jb / v, jb % v);
        k[[me, cols.start + jb]] + term2[[me * v + b, j]] - term3[[me * o + j, b]]
    })
}

/// `(mj|be)~` with `(m,j)` of spin `s` and `(b,e)` of spin `u`, as `[(m,j),(b,e)]`.
fn dressed_exchange(d: &Dims, k: &Array2<f64>, blocks: &StoredBlocks, t1: &[Array2<f64>; 2], s: usize, u: usize) -> Array2<f64> {
    let (os, vs, ou, vu) = (d.o[s], d.v[s], d.o[u], d.v[u]);
    // A: sum_c (mc|be) t_j^c, (mc|be) = ovvv[u] rows (m,c) of spin s.
    let rows_s = d.off[s]..d.off[s] + os * vs;
    let ovvv_s = blocks.ovvv[u].slice(s![rows_s.clone(), ..]); // [(m,c), (b,e)]
    let a_c = fill(vs, os * vu * vu, |c, mbe| ovvv_s[[(mbe / (vu * vu)) * vs + c, mbe % (vu * vu)]]);
    let term_a = mm(false, &t1[s], false, &a_c); // [j, (m, be)]
    // I[(m,j),(k,e)] = (ke|mj) + sum_c (mc|ke) t_j^c
    let rows_u = d.off[u]..d.off[u] + ou * vu;
    let k_mc_ke = k.slice(s![rows_s.clone(), rows_u.clone()]); // [(m,c), (k,e)]
    let k_c = fill(vs, os * ou * vu, |c, mke| k_mc_ke[[(mke / (ou * vu)) * vs + c, mke % (ou * vu)]]);
    let tk = mm(false, &t1[s], false, &k_c); // [j, (m, ke)]
    let ovoo_ke = blocks.ovoo[s].slice(s![rows_u, ..]); // [(k,e), (m,j)]
    let ooov_ke = blocks.ooov[s].slice(s![.., d.off[u]..d.off[u] + ou * vu]); // [(m,j), (k,e)]
    let inner = fill(os * os, ou * vu, |mj, ke| {
        let (m, j) = (mj / os, mj % os);
        ooov_ke[[mj, ke]] + tk[[j, m * ou * vu + ke]]
    });
    let _ = ovoo_ke;
    // B: -sum_k t_k^b I[(m,j),(k,e)] -> [((m,j), e), b]
    let inner_k = fill(ou, os * os * vu, |kk, mje| inner[[mje / vu, kk * vu + mje % vu]]);
    let term_b = mm(true, &inner_k, false, &t1[u]); // [(mj, e), b]
    let oovv = &blocks.oovv[s][u];
    fill(os * os, vu * vu, |mj, be| {
        let (m, j) = (mj / os, mj % os);
        let (b, e) = (be / vu, be % vu);
        oovv[[mj, be]] + term_a[[j, m * vu * vu + be]] - term_b[[mj * vu + e, b]]
    })
}

/// `(mi|nj)~` with `(m,i)` of spin `s` and `(n,j)` of spin `u`, as `[(m,i),(n,j)]`.
fn dressed_oooo(d: &Dims, k: &Array2<f64>, blocks: &StoredBlocks, t1: &[Array2<f64>; 2], s: usize, u: usize) -> Array2<f64> {
    let (os, vs, ou, vu) = (d.o[s], d.v[s], d.o[u], d.v[u]);
    let rows_s = d.off[s]..d.off[s] + os * vs;
    let rows_u = d.off[u]..d.off[u] + ou * vu;
    // sum_c (mc|nj) t_i^c: ovoo[u] rows (m,c) of spin s -> [c, (m, nj)]
    let ovoo_mc = blocks.ovoo[u].slice(s![rows_s.clone(), ..]);
    let c_left = fill(vs, os * ou * ou, |c, mnj| ovoo_mc[[(mnj / (ou * ou)) * vs + c, mnj % (ou * ou)]]);
    let left = mm(false, &t1[s], false, &c_left); // [i, (m, nj)]
    // sum_d (mi|nd) t_j^d: ovoo[s] rows (n,d) of spin u, [(n,d),(m,i)] -> [((m,i),n), d]
    let ooov_nd = blocks.ooov[s].slice(s![.., rows_u.clone()]); // [(m,i), (n,d)]
    let d_right = fill(os * os * ou, vu, |min, dd| ooov_nd[[min / ou, (min % ou) * vu + dd]]);
    let right = mm(false, &d_right, true, &t1[u]); // [((m,i),n), j]
    // sum_cd (mc|nd) t_i^c t_j^d
    let k_block = k.slice(s![rows_s, rows_u]); // [(m,c),(n,d)]
    let k_d = fill(os * vs * ou, vu, |mcn, dd| k_block[[mcn / ou, (mcn % ou) * vu + dd]]);
    let kd = mm(false, &k_d, true, &t1[u]); // [((m,c),n), j]
    let kd_c = fill(vs, os * ou * ou, |c, mnj| {
        let (m, nj) = (mnj / (ou * ou), mnj % (ou * ou));
        kd[[(m * vs + c) * ou + nj / ou, nj % ou]]
    });
    let both = mm(false, &t1[s], false, &kd_c); // [i, (m, nj)]
    let oooo = &blocks.oooo[s][u];
    fill(os * os, ou * ou, |mi, nj| {
        let (m, i) = (mi / os, mi % os);
        let n = nj / ou;
        let j = nj % ou;
        oooo[[mi, nj]] + left[[i, m * ou * ou + nj]] + right[[mi * ou + n, j]] + both[[i, m * ou * ou + nj]]
    })
}

/// `c[(m,n),(e,f)] = (me|nf)` for `m, e` of spin `s` and `n, f` of spin `u`.
fn coulomb_pairs(d: &Dims, k: &Array2<f64>, s: usize, u: usize) -> Array2<f64> {
    let (os, vs, ou, vu) = (d.o[s], d.v[s], d.o[u], d.v[u]);
    fill(os * ou, vs * vu, |mn, ef| {
        let (m, n) = (mn / ou, mn % ou);
        let (e, f) = (ef / vu, ef % vu);
        k[[d.sc_index(s, m, e), d.sc_index(u, n, f)]]
    })
}

/// The residual on stored blocks.
pub(super) fn residual_stored(c: &Constants, blocks: &StoredBlocks, ladder: &StoredLadder, t: &Amplitudes, times: &mut ResidualTimes) -> Amplitudes {
    use std::time::Instant;
    let (o, v) = (c.o(), c.v());
    let off = [0, o[0] * v[0]];
    let d = Dims { o, v, off, sc: off[1] + o[1] * v[1] };
    let sc = d.sc;
    let k = &c.coulomb;
    let mut out = Amplitudes::zeros(o, v);

    // Dressed Fock matrix (the one use of the factors).
    let clock = Instant::now();
    let dressed = c.factors.dressed(&c.spaces, [&t.t1[0], &t.t1[1]]);
    let fock = dressed_fock(c, &dressed, t);
    drop(dressed);
    let (occ, vir) = ([c.spaces[0].occ(), c.spaces[1].occ()], [c.spaces[0].vir(), c.spaces[1].vir()]);
    let foo = [0, 1].map(|s| fock[s].slice(s![occ[s].clone(), occ[s].clone()]).to_owned());
    let fov = [0, 1].map(|s| fock[s].slice(s![occ[s].clone(), vir[s].clone()]).to_owned());
    let fvo = [0, 1].map(|s| fock[s].slice(s![vir[s].clone(), occ[s].clone()]).to_owned());
    let fvv = [0, 1].map(|s| fock[s].slice(s![vir[s].clone(), vir[s].clone()]).to_owned());
    times.dressing += clock.elapsed().as_secs_f64();

    // Compound amplitudes, the singles and F.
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
    let fov_sc: Vec<f64> = fov[0].iter().chain(fov[1].iter()).copied().collect();
    let t_fov = t_sc.dot(&ndarray::Array1::from(fov_sc));
    let mut f_oo: Vec<Array2<f64>> = Vec::with_capacity(2);
    let mut f_vv: Vec<Array2<f64>> = Vec::with_capacity(2);
    for sp in 0..2 {
        let (os, vs) = (o[sp], v[sp]);
        let rows = off[sp]..off[sp] + os * vs;
        // [i, (e, nf)] views of the row blocks of t_sc and K.
        let t_rows = t_sc.slice(s![rows.clone(), ..]).to_owned().into_shape((os, vs * sc)).unwrap();
        let k_rows = k.slice(s![rows.clone(), ..]).to_owned().into_shape((os, vs * sc)).unwrap();
        let g = mm(false, &k_rows, true, &t_rows); // G[m,i] = (me|nf) t_sc[(ie),(nf)]
        // [x, (m, nf)] permutations for Hq and H1.
        let t_perm = fill(vs, os * sc, |x, mnf| t_sc[[off[sp] + (mnf / sc) * vs + x, mnf % sc]]);
        let k_perm = fill(vs, os * sc, |e, mnf| k[[off[sp] + (mnf / sc) * vs + e, mnf % sc]]);
        let hq = mm(false, &k_perm, true, &t_perm); // Hq[e,x]
        f_oo.push(&foo[sp] + &g);
        f_vv.push(&fvv[sp] - &hq.t());
        // P1[a,i] = sum_{e,nf} (nf|ae) t_sc[(ie),(nf)]
        let ovvv_t = blocks.vvov[sp].view().into_shape((vs, vs * sc)).unwrap(); // [a,(e,nf)]
        let p1 = mm(false, &ovvv_t, true, &t_rows);
        let p2 = mm(true, &t.t1[sp], false, &g); // [a, i]
        // H1[i,a] = sum_{m,nf} (nf|mi) t_sc[(ma),(nf)]
        let ooov = &blocks.ooov[sp]; // [(m,i), (nf)]
        let o_perm = fill(os, os * sc, |i, mnf| ooov[[(mnf / sc) * os + i, mnf % sc]]);
        let h1 = mm(false, &o_perm, true, &t_perm); // [i, a]
        let h2 = mm(false, &t.t1[sp], false, &hq); // [i, a]
        for i in 0..os {
            for a in 0..vs {
                out.t1[sp][[i, a]] = fvo[sp][[a, i]] + t_fov[off[sp] + i * vs + a] + p1[[a, i]] - p2[[a, i]] - h1[[i, a]] - h2[[i, a]];
            }
        }
    }
    let f_oo: [Array2<f64>; 2] = [f_oo[0].clone(), f_oo[1].clone()];
    let f_vv: [Array2<f64>; 2] = [f_vv[0].clone(), f_vv[1].clone()];
    times.singles_and_fock += clock.elapsed().as_secs_f64();

    // Driving term without its vv-vv part, and the ring block (me|bj)~.
    let clock = Instant::now();
    let mut d_sc = Array2::<f64>::zeros((sc, sc)); // (me|bj)~ = H_VO
    for u in 0..2 {
        let block = dressed_right_coulomb(&d, k, blocks, &t.t1[u], u);
        d_sc.slice_mut(s![.., off[u]..off[u] + o[u] * v[u]]).assign(&block);
    }
    let mut driving = d_sc.clone();
    for sp in 0..2 {
        let (os, vs) = (o[sp], v[sp]);
        let rows = off[sp]..off[sp] + os * vs;
        // C_VV[(i,a),(jb)] = sum_c t_i^c [(ac|bj) - t_l^b (ac|lj)], never forming VV'.
        // First part: per a, t (o x v) times the rows (a, c) of (vv|ov), in place.
        let mut c_vv = Array2::<f64>::zeros((os * vs, sc));
        {
            let vvov = blocks.vvov[sp].as_slice().expect("standard layout"); // [(a,c), SC]
            let t1s = t.t1[sp].as_slice().expect("standard layout");
            let out_slice = c_vv.as_slice_mut().unwrap();
            for a in 0..vs {
                crate::numeric::tensor_contractions::row_major_gemm(
                    false,
                    false,
                    os,
                    sc,
                    vs,
                    1.0,
                    t1s,
                    vs,
                    &vvov[a * vs * sc..],
                    sc,
                    0.0,
                    &mut out_slice[a * sc..],
                    vs * sc,
                );
            }
        }
        // Second part: -sum_l t_l^b Y[(l,j),(a,i)], Y = sum_c (lj|ac) t_i^c.
        for u in 0..2 {
            let (ou, vu) = (o[u], v[u]);
            let oovv = blocks.oovv[u][sp].view().into_shape((ou * ou * vs, vs)).unwrap(); // [((l,j),a), c]
            let y = mm(false, &oovv, true, &t.t1[sp]); // [((l,j),a), i]
            let y_l = fill(ou, ou * vs * os, |l, jai| y[[(l * ou + jai / (vs * os)) * vs + (jai / os) % vs, jai % os]]);
            let ty = mm(true, &y_l, false, &t.t1[u]); // [((j,a),i), b]
            c_vv.axis_iter_mut(ndarray::Axis(0)).into_par_iter().enumerate().for_each(|(ia, mut row)| {
                let (i, a) = (ia / vs, ia % vs);
                for j in 0..ou {
                    for bb in 0..vu {
                        row[off[u] + j * vu + bb] -= ty[[(j * vs + a) * os + i, bb]];
                    }
                }
            });
        }
        // G'[(k,i),(jb)] = H_OO + sum_c H_OV'[(k,c),(jb)] t_i^c
        let mut g_oo = blocks.ooov[sp].clone(); // (ki|bj), [(k,i), SC]
        let mut h_ov = k.slice(s![rows.clone(), ..]).to_owned(); // (kc|bj), [(k,c), SC]
        for u in 0..2 {
            let (ou, vu) = (o[u], v[u]);
            // H_OO: + sum_d (ki|bd) t_j^d
            let oovv = blocks.oovv[sp][u].clone().into_shape((os * os * vu, vu)).unwrap(); // [((k,i),b), d]
            let kib_j = mm(false, &oovv, true, &t.t1[u]); // [((k,i),b), j]
            // V[(k,i),(l,j)] = (ki|lj) + sum_d (ki|ld) t_j^d
            let ooov_ld = blocks.ooov[sp].slice(s![.., off[u]..off[u] + ou * vu]); // [(k,i), (l,d)]
            let d_mat = fill(os * os * ou, vu, |kil, dd| ooov_ld[[kil / ou, (kil % ou) * vu + dd]]);
            let vl = mm(false, &d_mat, true, &t.t1[u]); // [((k,i),l), j]
            let v_full = fill(ou, os * os * ou, |l, kij| {
                let (ki, j) = (kij / ou, kij % ou);
                blocks.oooo[sp][u][[ki, l * ou + j]] + vl[[ki * ou + l, j]]
            });
            let tv = mm(true, &v_full, false, &t.t1[u]); // [((k,i), j), b]
            // H_OV': - sum_l t_l^b (kc|lj), (kc|lj) = ovoo[u] rows (k,c) of spin sp
            let ovoo_kc = blocks.ovoo[u].slice(s![rows.clone(), ..]); // [(k,c), (l,j)]
            let by_l = fill(ou, os * vs * ou, |l, kcj| ovoo_kc[[kcj / ou, l * ou + kcj % ou]]);
            let th = mm(true, &by_l, false, &t.t1[u]); // [((k,c), j), b]
            g_oo.axis_iter_mut(ndarray::Axis(0)).into_par_iter().enumerate().for_each(|(ki, mut row)| {
                for j in 0..ou {
                    for b in 0..vu {
                        row[off[u] + j * vu + b] += kib_j[[ki * vu + b, j]] - tv[[ki * ou + j, b]];
                    }
                }
            });
            h_ov.axis_iter_mut(ndarray::Axis(0)).into_par_iter().enumerate().for_each(|(kc, mut row)| {
                for j in 0..ou {
                    for b in 0..vu {
                        row[off[u] + j * vu + b] -= th[[kc * ou + j, b]];
                    }
                }
            });
        }
        // + sum_c H_OV'[(k,c),(jb)] t_i^c -> [i, (k, jb)]
        let h_c = fill(vs, os * sc, |cc, kjb| h_ov[[(kjb / sc) * vs + cc, kjb % sc]]);
        let hc = mm(false, &t.t1[sp], false, &h_c); // [i, (k, jb)]
        // C_OO[(i,a),(jb)] = - sum_k t_k^a G'[(k,i),(jb)]
        let g_k = fill(os, os * sc, |kk, ijb| {
            let (i, jb) = (ijb / sc, ijb % sc);
            g_oo[[kk * os + i, jb]] + hc[[i, kk * sc + jb]]
        });
        let c_oo = mm(true, &t.t1[sp], false, &g_k); // [a, (i, jb)]
        driving.slice_mut(s![rows.clone(), ..]).axis_iter_mut(ndarray::Axis(0)).into_par_iter().enumerate().for_each(|(ia, mut row)| {
            let (i, a) = (ia / vs, ia % vs);
            for jb in 0..sc {
                row[jb] += c_vv[[ia, jb]] - c_oo[[a, i * sc + jb]];
            }
        });
    }
    add_same_spin_antisymmetrised(&mut out.t2aa, &driving, 0, o[0], v[0]);
    add_same_spin_antisymmetrised(&mut out.t2bb, &driving, off[1], o[1], v[1]);
    out.t2ab.indexed_iter_mut().for_each(|((i, j, a, b), x)| *x += driving[[i * v[0] + a, off[1] + j * v[1] + b]]);
    add_fock_terms_same_spin(&mut out.t2aa, &t.t2aa, &f_vv[0], &f_oo[0]);
    add_fock_terms_same_spin(&mut out.t2bb, &t.t2bb, &f_vv[1], &f_oo[1]);
    add_fock_terms_mixed(&mut out.t2ab, &t.t2ab, &f_vv, &f_oo);
    // W_mnij from the dressed (mi|nj)~ and Z = sum_ef t_ij^ef (me|nf).
    let pairs = [(0usize, 0usize), (1, 1), (0, 1)];
    let mut z_t2 = Vec::with_capacity(3);
    let mut coulomb = Vec::with_capacity(3);
    for &(sp, u) in &pairs {
        let amps = match (sp, u) {
            (0, 0) => &t.t2aa,
            (1, 1) => &t.t2bb,
            _ => &t.t2ab,
        };
        let c_mnef = coulomb_pairs(&d, k, sp, u);
        let t2 = amps.clone().into_shape((o[sp] * o[u], v[sp] * v[u])).unwrap();
        let z = mm(false, &c_mnef, true, &t2); // [(m,n),(i,j)]
        let oooo = dressed_oooo(&d, k, blocks, &t.t1, sp, u); // [(m,i),(n,j)]
        let same = sp == u;
        let w = fill(z.nrows(), z.ncols(), |mn, ij| {
            let (m, n) = (mn / o[u], mn % o[u]);
            let (i, j) = (ij / o[u], ij % o[u]);
            let mut x = z[[mn, ij]] + oooo[[m * o[sp] + i, n * o[u] + j]];
            if same {
                x -= oooo[[m * o[sp] + j, n * o[u] + i]];
            }
            x
        });
        let target = match (sp, u) {
            (0, 0) => &mut out.t2aa,
            (1, 1) => &mut out.t2bb,
            _ => &mut out.t2ab,
        };
        add_hole_hole(target, &w, amps, if same { 0.5 } else { 1.0 });
        z_t2.push(z);
        coulomb.push(c_mnef);
    }
    times.hole_hole += clock.elapsed().as_secs_f64();

    // Ladder on tau' = t2 + t1 x t1 (the vv-vv part of the driving term).
    let clock = Instant::now();
    let tau_same = |sp: usize, t2: &Array4<f64>| {
        let t1 = &t.t1[sp];
        Array4::from_shape_fn(t2.dim(), |(i, j, a, b)| t2[[i, j, a, b]] + t1[[i, a]] * t1[[j, b]] - t1[[i, b]] * t1[[j, a]])
    };
    let tau_aa = tau_same(0, &t.t2aa);
    let tau_bb = tau_same(1, &t.t2bb);
    let tau_ab = Array4::from_shape_fn(t.t2ab.dim(), |(i, j, a, b)| t.t2ab[[i, j, a, b]] + t.t1[0][[i, a]] * t.t1[1][[j, b]]);
    let z_tau = |idx: usize, tau: &Array4<f64>, sp: usize, u: usize| {
        let tau2 = tau.clone().into_shape((o[sp] * o[u], v[sp] * v[u])).unwrap();
        mm(false, &coulomb[idx], true, &tau2)
    };
    out.t2aa += &ladder.same_spin(0, &tau_aa, &t.t1[0], &z_tau(0, &tau_aa, 0, 0));
    out.t2bb += &ladder.same_spin(1, &tau_bb, &t.t1[1], &z_tau(1, &tau_bb, 1, 1));
    out.t2ab += &ladder.opposite_spin(&tau_ab, &t.t1, &z_tau(2, &tau_ab, 0, 1));
    let _ = &z_t2;
    times.ladder += clock.elapsed().as_secs_f64();

    // Rings: D = (me|bj)~ - (mj|be)~ (same spin), F2/F1 from the exchange blocks.
    let clock = Instant::now();
    for sp in 0..2 {
        let exchange = dressed_exchange(&d, k, blocks, &t.t1, sp, sp); // [(m,j),(b,e)]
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
    let g_f2 = dressed_exchange(&d, k, blocks, &t.t1, 1, 0); // (MJ|ae)~ as [(M,J),(a,e)]
    let mut w_f2 = Array2::from_shape_fn((o[1] * v[0], o[1] * v[0]), |(r, col)| {
        let (big_m, e) = (r / v[0], r % v[0]);
        let (big_j, a) = (col / v[0], col % v[0]);
        -g_f2[[big_m * o[1] + big_j, a * v[0] + e]]
    });
    mm_into(0.5, false, &c.q_f2f1, false, &t_f1f2, 1.0, &mut w_f2);
    let r_f1f2 = mm(false, &t_f1f2, false, &w_f2);
    let g_f1 = dressed_exchange(&d, k, blocks, &t.t1, 0, 1); // (mi|BE)~ as [(m,i),(B,E)]
    let mut w_f1 = Array2::from_shape_fn((o[0] * v[1], o[0] * v[1]), |(r, col)| {
        let (m, big_e) = (r / v[1], r % v[1]);
        let (i, big_b) = (col / v[1], col % v[1]);
        -g_f1[[m * o[0] + i, big_b * v[1] + big_e]]
    });
    mm_into(0.5, false, &c.q_f1f2, false, &t_f2f1, 1.0, &mut w_f1);
    let r_f2f1 = mm(false, &t_f2f1, false, &w_f1);
    add_rings_same_spin(&mut out.t2aa, &r_sc, 0, o[0], v[0]);
    add_rings_same_spin(&mut out.t2bb, &r_sc, off[1], o[1], v[1]);
    out.t2ab.indexed_iter_mut().for_each(|((i, j, a, b), x)| {
        let (ia, jb) = (i * v[0] + a, off[1] + j * v[1] + b);
        *x += r_sc[[ia, jb]] - r_f2f1[[j * v[0] + a, i * v[1] + b]] - r_f1f2[[i * v[1] + b, j * v[0] + a]] + r_sc[[jb, ia]];
    });
    times.rings += clock.elapsed().as_secs_f64();
    out
}
