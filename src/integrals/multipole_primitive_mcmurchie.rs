// integrals/multipole_primitive_mcmurchie.rs
//! Primitive Cartesian multipole integrals over Gaussian basis functions using
//! the McMurchie--Davidson Hermite expansion.

const PI: f64 = std::f64::consts::PI;

/// Primitive unnormalised Cartesian multipole integral.
///
/// `multipole_order = [ex, ey, ez]` evaluates
/// `(x-Cx)^ex (y-Cy)^ey (z-Cz)^ez` between two Cartesian primitives.
pub fn multipole_prim_gau_mcmurchie(
    l1: &[isize; 3],
    l2: &[isize; 3],
    multipole_order: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_multipole: &[f64; 3],
) -> f64 {
    debug_assert!(alpha > 0.0 && beta > 0.0);
    debug_assert!(l1[0] >= 0 && l1[1] >= 0 && l1[2] >= 0);
    debug_assert!(l2[0] >= 0 && l2[1] >= 0 && l2[2] >= 0);
    debug_assert!(multipole_order[0] >= 0 && multipole_order[1] >= 0 && multipole_order[2] >= 0);

    let sx = multipole_prim_gau_mcmurchie_1d(
        l1[0].max(0) as usize,
        l2[0].max(0) as usize,
        multipole_order[0].max(0) as usize,
        alpha,
        beta,
        cent1[0],
        cent2[0],
        cent_multipole[0],
    );
    let sy = multipole_prim_gau_mcmurchie_1d(
        l1[1].max(0) as usize,
        l2[1].max(0) as usize,
        multipole_order[1].max(0) as usize,
        alpha,
        beta,
        cent1[1],
        cent2[1],
        cent_multipole[1],
    );
    let sz = multipole_prim_gau_mcmurchie_1d(
        l1[2].max(0) as usize,
        l2[2].max(0) as usize,
        multipole_order[2].max(0) as usize,
        alpha,
        beta,
        cent1[2],
        cent2[2],
        cent_multipole[2],
    );

    sx * sy * sz
}

#[inline(always)]
fn multipole_prim_gau_mcmurchie_1d(
    i_max: usize,
    j_max: usize,
    e_max: usize,
    alpha: f64,
    beta: f64,
    a: f64,
    b: f64,
    c: f64,
) -> f64 {
    let p = alpha + beta;
    let mu = alpha * beta / p;
    let p_center = (alpha * a + beta * b) / p;
    let pa = p_center - a;
    let pb = p_center - b;
    let pc = p_center - c;
    let k_ab = (-mu * (a - b) * (a - b)).exp();
    let inv_2p = 0.5 / p;

    let max_t = i_max + j_max;
    let t_len = max_t + 2;
    let ij_stride = (j_max + 1) * t_len;
    let mut ecoef = vec![0.0_f64; (i_max + 1) * ij_stride];

    #[inline(always)]
    fn e_idx(i: usize, j: usize, t: usize, j_len: usize, t_len: usize) -> usize {
        (i * j_len + j) * t_len + t
    }

    let j_len = j_max + 1;
    ecoef[e_idx(0, 0, 0, j_len, t_len)] = k_ab;

    for i in 0..i_max {
        for t in 0..=(i + 1) {
            let mut val = pa * ecoef[e_idx(i, 0, t, j_len, t_len)];
            if t > 0 {
                val += inv_2p * ecoef[e_idx(i, 0, t - 1, j_len, t_len)];
            }
            if t + 1 < t_len {
                val += (t as f64 + 1.0) * ecoef[e_idx(i, 0, t + 1, j_len, t_len)];
            }
            ecoef[e_idx(i + 1, 0, t, j_len, t_len)] = val;
        }
    }

    for i in 0..=i_max {
        for j in 0..j_max {
            for t in 0..=(i + j + 1) {
                let mut val = pb * ecoef[e_idx(i, j, t, j_len, t_len)];
                if t > 0 {
                    val += inv_2p * ecoef[e_idx(i, j, t - 1, j_len, t_len)];
                }
                if t + 1 < t_len {
                    val += (t as f64 + 1.0) * ecoef[e_idx(i, j, t + 1, j_len, t_len)];
                }
                ecoef[e_idx(i, j + 1, t, j_len, t_len)] = val;
            }
        }
    }

    let m_t_len = e_max + 2;
    let mut moment = vec![0.0_f64; (e_max + 1) * m_t_len];

    #[inline(always)]
    fn m_idx(e: usize, t: usize, t_len: usize) -> usize {
        e * t_len + t
    }

    moment[m_idx(0, 0, m_t_len)] = (PI / p).sqrt();

    for e in 0..e_max {
        for t in 0..=(e + 1) {
            let mut val = pc * moment[m_idx(e, t, m_t_len)];
            if t + 1 < m_t_len {
                val += inv_2p * moment[m_idx(e, t + 1, m_t_len)];
            }
            if t > 0 {
                val += (t as f64) * moment[m_idx(e, t - 1, m_t_len)];
            }
            moment[m_idx(e + 1, t, m_t_len)] = val;
        }
    }

    let mut sum = 0.0;
    for t in 0..=max_t.min(e_max) {
        sum += ecoef[e_idx(i_max, j_max, t, j_len, t_len)] * moment[m_idx(e_max, t, m_t_len)];
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "actual={actual:.16e} expected={expected:.16e} diff={diff:.3e} tol={tol:.3e}"
        );
    }

    #[test]
    fn ss_overlap_matches_analytic_value() {
        let l = [0, 0, 0];
        let e = [0, 0, 0];
        let alpha: f64 = 0.7;
        let beta: f64 = 1.3;
        let a: [f64; 3] = [0.1, -0.2, 0.3];
        let b: [f64; 3] = [0.4, 0.5, -0.1];
        let c: [f64; 3] = [0.0, 0.0, 0.0];

        let p = alpha + beta;
        let mu = alpha * beta / p;
        let rab2 = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
        let expected = (-mu * rab2).exp() * (PI / p).powf(1.5);

        let actual = multipole_prim_gau_mcmurchie(&l, &l, &e, alpha, beta, &a, &b, &c);
        assert_close(actual, expected, 1.0e-13);
    }

    #[test]
    fn ss_dipole_matches_analytic_value() {
        let l = [0, 0, 0];
        let e = [1, 0, 0];
        let alpha: f64 = 0.7;
        let beta: f64 = 1.3;
        let a: [f64; 3] = [0.1, -0.2, 0.3];
        let b: [f64; 3] = [0.4, 0.5, -0.1];
        let c: [f64; 3] = [-0.2, 0.1, 0.2];

        let p = alpha + beta;
        let px = (alpha * a[0] + beta * b[0]) / p;
        let overlap = multipole_prim_gau_mcmurchie(&l, &l, &[0, 0, 0], alpha, beta, &a, &b, &c);
        let expected = (px - c[0]) * overlap;

        let actual = multipole_prim_gau_mcmurchie(&l, &l, &e, alpha, beta, &a, &b, &c);
        assert_close(actual, expected, 1.0e-13);
    }

    #[test]
    fn ss_quadrupole_xx_and_xy_match_analytic_values() {
        let l = [0, 0, 0];
        let alpha: f64 = 0.7;
        let beta: f64 = 1.3;
        let a: [f64; 3] = [0.1, -0.2, 0.3];
        let b: [f64; 3] = [0.4, 0.5, -0.1];
        let c: [f64; 3] = [-0.2, 0.1, 0.2];

        let p = alpha + beta;
        let px = (alpha * a[0] + beta * b[0]) / p;
        let py = (alpha * a[1] + beta * b[1]) / p;
        let overlap = multipole_prim_gau_mcmurchie(&l, &l, &[0, 0, 0], alpha, beta, &a, &b, &c);

        let qxx = multipole_prim_gau_mcmurchie(&l, &l, &[2, 0, 0], alpha, beta, &a, &b, &c);
        let qxy = multipole_prim_gau_mcmurchie(&l, &l, &[1, 1, 0], alpha, beta, &a, &b, &c);

        assert_close(qxx, ((px - c[0]).powi(2) + 0.5 / p) * overlap, 1.0e-13);
        assert_close(qxy, (px - c[0]) * (py - c[1]) * overlap, 1.0e-13);
    }

    #[test]
    fn primitive_integral_is_symmetric_under_bra_ket_exchange() {
        let l1 = [2, 1, 0];
        let l2 = [1, 0, 1];
        let e = [2, 1, 0];
        let alpha: f64 = 0.9;
        let beta: f64 = 1.4;
        let a: [f64; 3] = [0.1, -0.2, 0.3];
        let b: [f64; 3] = [0.4, 0.5, -0.1];
        let c: [f64; 3] = [-0.2, 0.1, 0.2];

        let ab = multipole_prim_gau_mcmurchie(&l1, &l2, &e, alpha, beta, &a, &b, &c);
        let ba = multipole_prim_gau_mcmurchie(&l2, &l1, &e, beta, alpha, &b, &a, &c);

        assert_close(ab, ba, 1.0e-12);
    }

    #[test]
    fn origin_shift_matches_binomial_relation_for_dipole() {
        let l1 = [1, 0, 0];
        let l2 = [0, 1, 0];
        let alpha: f64 = 0.9;
        let beta: f64 = 1.4;
        let a: [f64; 3] = [0.1, -0.2, 0.3];
        let b: [f64; 3] = [0.4, 0.5, -0.1];
        let c: [f64; 3] = [-0.2, 0.1, 0.2];
        let cp: [f64; 3] = [0.3, 0.1, 0.2];

        let s0 = multipole_prim_gau_mcmurchie(&l1, &l2, &[0, 0, 0], alpha, beta, &a, &b, &c);
        let sx_c = multipole_prim_gau_mcmurchie(&l1, &l2, &[1, 0, 0], alpha, beta, &a, &b, &c);
        let sx_cp = multipole_prim_gau_mcmurchie(&l1, &l2, &[1, 0, 0], alpha, beta, &a, &b, &cp);

        assert_close(sx_cp, sx_c + (c[0] - cp[0]) * s0, 1.0e-12);
    }
}
