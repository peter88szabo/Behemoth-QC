//! Dense spin-orbital particle-particle ERPA matrix (development oracle path).
//!
//! # Convention (JPCL 2024, 15, 12001, SI eqs S.1-S.4)
//!
//! Spin orbitals: spatial `p` is spin orbital `p` (alpha) and `n + p` (beta),
//! as in the determinant code. With
//!
//! ```text
//! gamma_pq      = <a+_q a_p>
//! Gamma_pqrs    = <a+_r a+_s a_q a_p>
//! g_pqrs        = <pq|rs>            (physicists')
//! g~_pqrs       = g_pqrs - g_pqsr
//! ```
//!
//! the pp-ERPA matrix is `A_pqrs = <[a_r a_s, [H, a+_p a+_q]]>` (pair `I = pq`
//! created, `J = rs` annihilated), written in eq S.2 entirely through `h`,
//! `g~`, `gamma` and `Gamma`. [`SpinOrbitalPpKernel::element`] is that
//! expression transcribed term by term; the brute-force determinant oracle
//! (`pp_determinant_oracle`) checks it for every spin-orbital quadruple.
//!
//! `h` and `g` are arguments, so the same routine gives the full-Hamiltonian
//! matrix and, with the Dyall `h0`, `g0` of `kernel_dense::hamiltonian_piece`,
//! the zeroth-order one (`A^(1) = A[H] - A[H0]` by linearity), exactly as the
//! particle-hole `GeneralKernel` does.
//!
//! # Spin-orbital densities of a singlet from the spin-summed ones
//!
//! Behemoth's spin-summed `Gamma^B_pqrs = <E_pq E_rs> - delta_qr gamma_ps`. For
//! a singlet every spin block follows from the opposite-spin one
//! `X_pq,rs = <a+_{p alpha} a+_{q beta} a_{s beta} a_{r alpha}>`:
//!
//! ```text
//! Gamma^B_prqs = 4 X_pq,rs - 2 X_pq,sr   =>   X_pq,rs = (2 Gamma^B_prqs + Gamma^B_psqr) / 6
//! <a+_{p s} a+_{q s} a_{s s} a_{r s}>          = X_pq,rs - X_pq,sr      (same spin)
//! <a+_{p alpha} a+_{q beta} a_{s alpha} a_{r beta}> = -X_pq,sr          (spin flip)
//! ```
//!
//! (Checked on a closed-shell determinant: `X_pq,rs = delta_pr delta_qs` for
//! occupied `p, q`.) Dense `(2n)^4` arrays: small systems only.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};

use crate::numeric::tensor_contractions::row_major_matrix_product;


/// Spin of a spin orbital in the `p` / `n + p` layout.
#[inline]
fn spatial(n: usize, p: usize) -> (usize, usize) {
    (p % n, p / n)
}

/// Spin-orbital `h` (`h_PQ = h_pq delta_spin`) and physicists'
/// `<PQ|RS> = (pr|qs) delta_{spin P, spin R} delta_{spin Q, spin S}` from the
/// MO `h` and chemists' `g`.
pub fn spin_orbital_integrals(h: &Array2<f64>, g: &Array4<f64>) -> (Array2<f64>, Array4<f64>) {
    let n = h.nrows();
    let m = 2 * n;
    let mut h_so = Array2::<f64>::zeros((m, m));
    for p in 0..m {
        for q in 0..m {
            let ((ps, pspin), (qs, qspin)) = (spatial(n, p), spatial(n, q));
            if pspin == qspin {
                h_so[(p, q)] = h[(ps, qs)];
            }
        }
    }
    let mut g_so = Array4::<f64>::zeros((m, m, m, m));
    for ((p, q, r, s), value) in g_so.indexed_iter_mut() {
        let ((ps, pspin), (qs, qspin), (rs_, rspin), (ss, sspin)) =
            (spatial(n, p), spatial(n, q), spatial(n, r), spatial(n, s));
        if pspin == rspin && qspin == sspin {
            *value = g[(ps, rs_, qs, ss)];
        }
    }
    (h_so, g_so)
}

/// Spin-orbital `gamma_pq = <a+_q a_p>` and `Gamma_pqrs = <a+_r a+_s a_q a_p>`
/// of a singlet from the spin-summed `gamma` and Behemoth `Gamma^B`.
pub fn singlet_spin_orbital_densities(gamma: &Array2<f64>, gamma2: &Array4<f64>) -> (Array2<f64>, Array4<f64>) {
    let n = gamma.nrows();
    let m = 2 * n;
    let mut gamma_so = Array2::<f64>::zeros((m, m));
    for p in 0..m {
        for q in 0..m {
            let ((ps, pspin), (qs, qspin)) = (spatial(n, p), spatial(n, q));
            if pspin == qspin {
                // spin-summed gamma is symmetric; <a+_q a_p> per spin is half of it.
                gamma_so[(p, q)] = 0.5 * gamma[(qs, ps)];
            }
        }
    }
    // X_pq,rs = <a+_{p a} a+_{q b} a_{s b} a_{r a}>
    let x = |p: usize, q: usize, r: usize, s: usize| (2.0 * gamma2[(p, r, q, s)] + gamma2[(p, s, q, r)]) / 6.0;
    // <a+_P a+_Q a_S a_R> by spin case.
    let pair = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let ((ps, pspin), (qs, qspin), (rs_, rspin), (ss, sspin)) =
            (spatial(n, p), spatial(n, q), spatial(n, r), spatial(n, s));
        if pspin == qspin {
            // same-spin creations need same-spin annihilations of that spin
            if rspin == pspin && sspin == pspin {
                x(ps, qs, rs_, ss) - x(ps, qs, ss, rs_)
            } else {
                0.0
            }
        } else if pspin == rspin && qspin == sspin {
            // a+_{p s} a+_{q s'} a_{s s'} a_{r s}: opposite spin, direct
            x(ps, qs, rs_, ss)
        } else if pspin == sspin && qspin == rspin {
            // a+_{p s} a+_{q s'} a_{s s} a_{r s'}: opposite spin, spin flip
            -x(ps, qs, ss, rs_)
        } else {
            0.0
        }
    };
    let mut gamma2_so = Array4::<f64>::zeros((m, m, m, m));
    for ((p, q, r, s), value) in gamma2_so.indexed_iter_mut() {
        // Gamma_pqrs = <a+_r a+_s a_q a_p>: creations (r, s), annihilations written a_q a_p.
        *value = pair(r, s, p, q);
    }
    (gamma_so, gamma2_so)
}

/// The spin-orbital pp-ERPA double commutator of JPCL SI eq S.2 for a given
/// one-electron `h` and two-electron `<pq|rs>` and the reference densities.
pub struct SpinOrbitalPpKernel {
    h: Array2<f64>,
    /// `g~_pqrs = <pq|rs> - <pq|sr>`
    g_anti: Array4<f64>,
    gamma: Array2<f64>,
    gamma2: Array4<f64>,
}

impl SpinOrbitalPpKernel {
    /// From spin-orbital `h`, physicists' `<pq|rs>` and the eq S.3 densities.
    pub fn new(h: Array2<f64>, g: &Array4<f64>, gamma: Array2<f64>, gamma2: Array4<f64>) -> Result<Self> {
        let m = h.nrows();
        ensure!(g.dim() == (m, m, m, m) && gamma.dim() == (m, m) && gamma2.dim() == (m, m, m, m), "dimension mismatch");
        let mut g_anti = Array4::<f64>::zeros((m, m, m, m));
        for ((p, q, r, s), value) in g_anti.indexed_iter_mut() {
            *value = g[(p, q, r, s)] - g[(p, q, s, r)];
        }
        Ok(Self { h, g_anti, gamma, gamma2 })
    }

    pub fn spin_orbitals(&self) -> usize {
        self.h.nrows()
    }

    /// Every `A_pqrs` at once, the same expression as [`Self::element`]
    /// regrouped so that nothing costs more than `m^6` in GEMMs:
    ///
    /// ```text
    /// T0  g~_pqrs
    /// T1  h_qs d_pr - h_qr d_ps - h_ps d_qr + h_pr d_qs
    /// T2  -g_sq h_pr + g_rq h_ps + g_sp h_qr - g_rp h_qs                    (g = gamma)
    /// T3  1/2 (-B_sq d_pr + B_rq d_ps + B_sp d_qr - B_rp d_qs),   B = h gamma + gamma h^T
    /// T4  sum_t (g_st g~_pqtr + g_rt g~_pqst + g_tp g~_qtrs + g_tq g~_ptsr)     m^5 GEMMs
    /// T5  C_qs d_pr - C_qr d_ps - C_ps d_qr + C_pr d_qs,          C_xy = sum_tu g_tu g~_xtyu
    /// T6  X_(pr),(sq) + Y_(qr),(sp) + X_(qs),(rp) + Y_(ps),(rq)                m^6 GEMMs
    ///     X = G1 P^T, Y = G2 P^T, G1_(xy),(tu) = g~_xtuy, G2_(xy),(tu) = g~_xtyu,
    ///     P_(sq),(tu) = Gamma_stqu
    /// T7  1/4 [(K1_qs + K3_sq) d_pr + (K2_qr + K4_rq) d_ps + (K4_sp + K2_ps) d_qr
    ///          + (K3_rp + K1_pr) d_qs]
    ///     K1_xy = sum Gamma_tuxv g~_yvut   K2_xy = sum Gamma_tuxv g~_yvtu
    ///     K3_xy = sum Gamma_xtuv g~_ytvu   K4_xy = sum Gamma_xtuv g~_ytuv      m^5 GEMMs
    /// ```
    ///
    /// (The `T5` signs use the antisymmetry `g~_xtuy = -g~_xtyu`.) Tested against
    /// [`Self::element`] for every quadruple.
    pub fn dense_tensor(&self) -> Array4<f64> {
        let m = self.spin_orbitals();
        let m2 = m * m;
        let m3 = m2 * m;
        let (h, ga, gm, gg) = (&self.h, &self.g_anti, &self.gamma, &self.gamma2);
        // a permuted copy of a four-index array as an (rows x cols) matrix
        let matrix = |t: &Array4<f64>, axes: [usize; 4], rows: usize, cols: usize| -> Array2<f64> {
            t.view()
                .permuted_axes(axes)
                .as_standard_layout()
                .into_owned()
                .into_shape((rows, cols))
                .expect("reshape")
        };

        // T0
        let mut a = ga.clone();
        // `left right` / `left right^T` through threaded CBLAS (ndarray's `dot` is single-threaded)
        let gemm = |left: &Array2<f64>, right: &Array2<f64>| -> Array2<f64> {
            let (rows, inner) = left.dim();
            let cols = right.ncols();
            let (l, r) = (left.as_standard_layout(), right.as_standard_layout());
            let mut out = vec![0.0; rows * cols];
            row_major_matrix_product(rows, inner, cols, l.as_slice().unwrap(), r.as_slice().unwrap(), &mut out);
            Array2::from_shape_vec((rows, cols), out).expect("product shape")
        };
        let gemm_nt = |left: &Array2<f64>, right: &Array2<f64>| gemm(left, &right.t().as_standard_layout().into_owned());

        // T4 (m^5): each contracts one index of g~ with gamma
        let gm_t = gm.t().to_owned();
        // sum_t g~_pqtr gamma_st  -> [p,q,r,s]
        let w1 = gemm(&matrix(ga, [0, 1, 3, 2], m3, m), &gm_t).into_shape((m, m, m, m)).unwrap();
        // sum_t g~_pqst gamma_rt  -> [p,q,s,r]
        let w2 = gemm(&matrix(ga, [0, 1, 2, 3], m3, m), &gm_t).into_shape((m, m, m, m)).unwrap();
        // sum_t gamma_tp g~_qtrs  -> [p,q,r,s]
        let w3 = gemm(&gm_t, &matrix(ga, [1, 0, 2, 3], m, m3)).into_shape((m, m, m, m)).unwrap();
        // sum_t gamma_tq g~_ptsr  -> [q,p,s,r]
        let w4 = gemm(&gm_t, &matrix(ga, [1, 0, 2, 3], m, m3)).into_shape((m, m, m, m)).unwrap();

        // T6 (m^6)
        let p_mat = matrix(gg, [0, 2, 1, 3], m2, m2); // P_(sq),(tu) = Gamma_stqu
        let g1 = matrix(ga, [0, 3, 1, 2], m2, m2); // G1_(xy),(tu) = g~_xtuy
        let g2 = matrix(ga, [0, 2, 1, 3], m2, m2); // G2_(xy),(tu) = g~_xtyu
        let x = gemm_nt(&g1, &p_mat).into_shape((m, m, m, m)).unwrap(); // X[x,y,s,q]
        let y = gemm_nt(&g2, &p_mat).into_shape((m, m, m, m)).unwrap();

        // T7 intermediates (m^5)
        let gamma_x_tuv = matrix(gg, [2, 0, 1, 3], m, m3); // Gamma_tuxv as [x,(t,u,v)]
        let gamma_xtuv = matrix(gg, [0, 1, 2, 3], m, m3); // Gamma_xtuv
        let k1 = gemm_nt(&gamma_x_tuv, &matrix(ga, [0, 3, 2, 1], m, m3)); // g~_yvut as [y,(t,u,v)]
        let k2 = gemm_nt(&gamma_x_tuv, &matrix(ga, [0, 2, 3, 1], m, m3)); // g~_yvtu
        let k3 = gemm_nt(&gamma_xtuv, &matrix(ga, [0, 1, 3, 2], m, m3)); // g~_ytvu
        let k4 = gemm_nt(&gamma_xtuv, &matrix(ga, [0, 1, 2, 3], m, m3)); // g~_ytuv

        // T3, T5 two-index pieces
        let b = h.dot(gm) + gm.dot(&h.t());
        let mut c = Array2::<f64>::zeros((m, m));
        for xi in 0..m {
            for yi in 0..m {
                let mut sum = 0.0;
                for t in 0..m {
                    for u in 0..m {
                        sum += gm[(t, u)] * ga[(xi, t, yi, u)];
                    }
                }
                c[(xi, yi)] = sum;
            }
        }

        for ((p, q, r, s), value) in a.indexed_iter_mut() {
            // T2, T4, T6
            *value += -gm[(s, q)] * h[(p, r)] + gm[(r, q)] * h[(p, s)] + gm[(s, p)] * h[(q, r)] - gm[(r, p)] * h[(q, s)];
            *value += w1[(p, q, r, s)] + w2[(p, q, s, r)] + w3[(p, q, r, s)] + w4[(q, p, s, r)];
            *value += x[(p, r, s, q)] + y[(q, r, s, p)] + x[(q, s, r, p)] + y[(p, s, r, q)];
        }
        // T1, T3, T5, T7: only the Kronecker-delta rows
        for p in 0..m {
            for q in 0..m {
                for other in 0..m {
                    // d_pr: r = p, s = other
                    let s = other;
                    a[(p, q, p, s)] += h[(q, s)] - 0.5 * b[(s, q)] + c[(q, s)] + 0.25 * (k1[(q, s)] + k3[(s, q)]);
                    // d_ps: s = p, r = other
                    let r = other;
                    a[(p, q, r, p)] += -h[(q, r)] + 0.5 * b[(r, q)] - c[(q, r)] + 0.25 * (k2[(q, r)] + k4[(r, q)]);
                    // d_qr: r = q, s = other
                    a[(p, q, q, s)] += -h[(p, s)] + 0.5 * b[(s, p)] - c[(p, s)] + 0.25 * (k4[(s, p)] + k2[(p, s)]);
                    // d_qs: s = q, r = other
                    a[(p, q, r, q)] += h[(p, r)] - 0.5 * b[(r, p)] + c[(p, r)] + 0.25 * (k3[(r, p)] + k1[(p, r)]);
                }
            }
        }
        a
    }

    /// `A_pqrs = <[a_r a_s, [H, a+_p a+_q]]>`, eq S.2 term by term.
    pub fn element(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let m = self.spin_orbitals();
        let (h, ga, gm, gg) = (&self.h, &self.g_anti, &self.gamma, &self.gamma2);
        let d = |a: usize, b: usize| if a == b { 1.0 } else { 0.0 };
        let (dpr, dps, dqr, dqs) = (d(p, r), d(p, s), d(q, r), d(q, s));

        // one-electron, no sum
        let mut value = ga[(p, q, r, s)] + h[(q, s)] * dpr - h[(q, r)] * dps - h[(p, s)] * dqr + h[(p, r)] * dqs
            - gm[(s, q)] * h[(p, r)]
            + gm[(r, q)] * h[(p, s)]
            + gm[(s, p)] * h[(q, r)]
            - gm[(r, p)] * h[(q, s)];

        // one sum over t
        for t in 0..m {
            let mut one = 0.0;
            one += -0.5 * gm[(t, q)] * h[(s, t)] * dpr - 0.5 * gm[(s, t)] * h[(q, t)] * dpr;
            one += 0.5 * gm[(t, q)] * h[(r, t)] * dps + 0.5 * gm[(r, t)] * h[(q, t)] * dps;
            one += 0.5 * gm[(s, t)] * h[(p, t)] * dqr + 0.5 * gm[(t, p)] * h[(s, t)] * dqr;
            one += -0.5 * gm[(t, p)] * h[(r, t)] * dqs - 0.5 * gm[(r, t)] * h[(p, t)] * dqs;
            one += gm[(s, t)] * ga[(p, q, t, r)] + gm[(r, t)] * ga[(p, q, s, t)];
            one += gm[(t, p)] * ga[(q, t, r, s)] + gm[(t, q)] * ga[(p, t, s, r)];
            value += one;
        }

        // two sums over t, u
        for t in 0..m {
            for u in 0..m {
                let gtu = gm[(t, u)];
                let mut two = 0.0;
                if gtu != 0.0 {
                    two += gtu * (ga[(q, t, s, u)] * dpr + ga[(q, t, u, r)] * dps + ga[(p, t, u, s)] * dqr + ga[(p, t, r, u)] * dqs);
                }
                two += gg[(s, t, q, u)] * ga[(p, t, u, r)] + gg[(s, t, p, u)] * ga[(q, t, r, u)];
                two += gg[(r, t, p, u)] * ga[(q, t, u, s)] + gg[(r, t, q, u)] * ga[(p, t, s, u)];
                value += two;
            }
        }

        // three sums over t, u, v; only rows with a Kronecker delta survive
        if dpr + dps + dqr + dqs > 0.0 {
            for t in 0..m {
                for u in 0..m {
                    for v in 0..m {
                        let mut three = 0.0;
                        three += gg[(t, u, q, v)] * (ga[(s, v, u, t)] * dpr + ga[(r, v, t, u)] * dps);
                        three += gg[(s, t, u, v)] * (ga[(q, t, v, u)] * dpr + ga[(p, t, u, v)] * dqr);
                        three += gg[(r, t, u, v)] * (ga[(q, t, u, v)] * dps + ga[(p, t, v, u)] * dqs);
                        three += gg[(t, u, p, v)] * (ga[(s, v, t, u)] * dqr + ga[(r, v, u, t)] * dqs);
                        value += 0.25 * three;
                    }
                }
            }
        }
        value
    }
}
