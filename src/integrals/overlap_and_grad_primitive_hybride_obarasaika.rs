const PI: f64 = std::f64::consts::PI;

/// Primitive (unnormalized) Cartesian Gaussian overlap + analytical gradients
/// w.r.t. both centers A and B, using the same "hybrid OS" idea as your overlap:
/// - fast closed forms for (i,m) ∈ {0,1}×{0,1}
/// - DP Obara–Saika-style 1D recurrence for general (i,m)
///
/// Returns: (S, dS/dA (3), dS/dB (3))
#[inline(always)]
pub fn overlap_prim_gau_obara_saika_hybrid_value_and_grad(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expo1: f64,
    expo2: f64,
    cent1: &[f64; 3], // A
    cent2: &[f64; 3], // B
) -> (f64, [f64; 3], [f64; 3]) {
    debug_assert!(l1[0] >= 0 && l1[1] >= 0 && l1[2] >= 0);
    debug_assert!(l2[0] >= 0 && l2[1] >= 0 && l2[2] >= 0);

    let i = [l1[0] as usize, l1[1] as usize, l1[2] as usize];
    let m = [l2[0] as usize, l2[1] as usize, l2[2] as usize];

    // Pair constants
    let p = expo1 + expo2;
    let mu = expo1 * expo2 / p;

    // K_AB = exp(-mu * R_AB^2)
    let dx = cent1[0] - cent2[0];
    let dy = cent1[1] - cent2[1];
    let dz = cent1[2] - cent2[2];
    let rab2 = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
    let k_ab = (-mu * rab2).exp();

    // 1D blocks and their coord-derivatives
    let (sx, dsx_dax, dsx_dbx) =
        os_1d_value_and_derivs(i[0], m[0], cent1[0], cent2[0], expo1, expo2);
    let (sy, dsy_day, dsy_dby) =
        os_1d_value_and_derivs(i[1], m[1], cent1[1], cent2[1], expo1, expo2);
    let (sz, dsz_daz, dsz_dbz) =
        os_1d_value_and_derivs(i[2], m[2], cent1[2], cent2[2], expo1, expo2);

    // Value
    let s = k_ab * sx * sy * sz;

    // dK/dA and dK/dB components (NOTE: no unary '+', Rust doesn't allow it)
    let two_mu = 2.0 * mu;

    let dK_dAx = -two_mu * (cent1[0] - cent2[0]) * k_ab;
    let dK_dAy = -two_mu * (cent1[1] - cent2[1]) * k_ab;
    let dK_dAz = -two_mu * (cent1[2] - cent2[2]) * k_ab;

    let dK_dBx = two_mu * (cent1[0] - cent2[0]) * k_ab;
    let dK_dBy = two_mu * (cent1[1] - cent2[1]) * k_ab;
    let dK_dBz = two_mu * (cent1[2] - cent2[2]) * k_ab;

    // Gradients: only the matching axis' 1D block depends on that coordinate
    let dA = [
        dK_dAx * sx * sy * sz + k_ab * dsx_dax * sy * sz,
        dK_dAy * sx * sy * sz + k_ab * sx * dsy_day * sz,
        dK_dAz * sx * sy * sz + k_ab * sx * sy * dsz_daz,
    ];

    let dB = [
        dK_dBx * sx * sy * sz + k_ab * dsx_dbx * sy * sz,
        dK_dBy * sx * sy * sz + k_ab * sx * dsy_dby * sz,
        dK_dBz * sx * sy * sz + k_ab * sx * sy * dsz_dbz,
    ];

    (s, dA, dB)
}

#[inline(always)]
fn os_1d_value_and_derivs(
    i_max: usize,
    m_max: usize,
    a: f64,
    b: f64,
    alpha: f64,
    beta: f64,
) -> (f64, f64, f64) {
    if let Some(v) = os_1d_sp_fast_value_and_derivs(i_max, m_max, a, b, alpha, beta) {
        v
    } else {
        os_1d_dp_value_and_derivs(i_max, m_max, a, b, alpha, beta)
    }
}

#[inline(always)]
fn os_1d_sp_fast_value_and_derivs(
    i: usize,
    m: usize,
    a: f64,
    b: f64,
    alpha: f64,
    beta: f64,
) -> Option<(f64, f64, f64)> {
    if i > 1 || m > 1 {
        return None;
    }

    let p = alpha + beta;
    let px = (alpha * a + beta * b) / p;
    let pa = px - a; // PA
    let pb = px - b; // PB
    let s00 = (PI / p).sqrt();

    // d(PA)/da, d(PA)/db, d(PB)/da, d(PB)/db for this 1D axis
    let dpa_da = -beta / p;
    let dpa_db = beta / p;
    let dpb_da = alpha / p;
    let dpb_db = -alpha / p;

    match (i, m) {
        (0, 0) => Some((s00, 0.0, 0.0)),

        (1, 0) => {
            let val = pa * s00;
            let da = dpa_da * s00;
            let db = dpa_db * s00;
            Some((val, da, db))
        }

        (0, 1) => {
            let val = pb * s00;
            let da = dpb_da * s00;
            let db = dpb_db * s00;
            Some((val, da, db))
        }

        (1, 1) => {
            let val = (pa * pb + 0.5 / p) * s00;
            let da = (dpa_da * pb + pa * dpb_da) * s00;
            let db = (dpa_db * pb + pa * dpb_db) * s00;
            Some((val, da, db))
        }

        _ => None,
    }
}

#[inline(always)]
fn os_1d_dp_value_and_derivs(
    i_max: usize,
    m_max: usize,
    a: f64,
    b: f64,
    alpha: f64,
    beta: f64,
) -> (f64, f64, f64) {
    let p = alpha + beta;
    let px = (alpha * a + beta * b) / p;
    let pa = px - a; // PA
    let pb = px - b; // PB
    let inv_2p = 0.5 / p;

    // Coordinate-derivative constants (this 1D axis)
    let c_pa_a = -beta / p; // d(PA)/da
    let c_pa_b = beta / p; // d(PA)/db
    let c_pb_a = alpha / p; // d(PB)/da
    let c_pb_b = -alpha / p; // d(PB)/db

    let stride = m_max + 1;
    let len = (i_max + 1) * stride;

    let mut s = vec![0.0_f64; len]; // I(i,m)
    let mut da = vec![0.0_f64; len]; // dI/da
    let mut db = vec![0.0_f64; len]; // dI/db

    #[inline(always)]
    fn idx(i: usize, m: usize, stride: usize) -> usize {
        i * stride + m
    }

    s[idx(0, 0, stride)] = (PI / p).sqrt();
    da[idx(0, 0, stride)] = 0.0;
    db[idx(0, 0, stride)] = 0.0;

    // first column (m=0)
    for i in 1..=i_max {
        let i1 = idx(i - 1, 0, stride);
        let i2 = if i >= 2 { idx(i - 2, 0, stride) } else { 0 };

        let val = pa * s[i1]
            + if i >= 2 {
                (i as f64 - 1.0) * inv_2p * s[i2]
            } else {
                0.0
            };
        s[idx(i, 0, stride)] = val;

        let dval_a = c_pa_a * s[i1]
            + pa * da[i1]
            + if i >= 2 {
                (i as f64 - 1.0) * inv_2p * da[i2]
            } else {
                0.0
            };
        da[idx(i, 0, stride)] = dval_a;

        let dval_b = c_pa_b * s[i1]
            + pa * db[i1]
            + if i >= 2 {
                (i as f64 - 1.0) * inv_2p * db[i2]
            } else {
                0.0
            };
        db[idx(i, 0, stride)] = dval_b;
    }

    // first row (i=0)
    for m in 1..=m_max {
        let m1 = idx(0, m - 1, stride);
        let m2 = if m >= 2 { idx(0, m - 2, stride) } else { 0 };

        let val = pb * s[m1]
            + if m >= 2 {
                (m as f64 - 1.0) * inv_2p * s[m2]
            } else {
                0.0
            };
        s[idx(0, m, stride)] = val;

        let dval_a = c_pb_a * s[m1]
            + pb * da[m1]
            + if m >= 2 {
                (m as f64 - 1.0) * inv_2p * da[m2]
            } else {
                0.0
            };
        da[idx(0, m, stride)] = dval_a;

        let dval_b = c_pb_b * s[m1]
            + pb * db[m1]
            + if m >= 2 {
                (m as f64 - 1.0) * inv_2p * db[m2]
            } else {
                0.0
            };
        db[idx(0, m, stride)] = dval_b;
    }

    // body
    for i in 1..=i_max {
        for m in 1..=m_max {
            let im = idx(i, m, stride);
            let i1m = idx(i - 1, m, stride);
            let i2m = if i >= 2 { idx(i - 2, m, stride) } else { 0 };
            let i1m1 = idx(i - 1, m - 1, stride);

            let val = pa * s[i1m]
                + if i >= 2 {
                    (i as f64 - 1.0) * inv_2p * s[i2m]
                } else {
                    0.0
                }
                + (m as f64) * inv_2p * s[i1m1];
            s[im] = val;

            let dval_a = c_pa_a * s[i1m]
                + pa * da[i1m]
                + if i >= 2 {
                    (i as f64 - 1.0) * inv_2p * da[i2m]
                } else {
                    0.0
                }
                + (m as f64) * inv_2p * da[i1m1];
            da[im] = dval_a;

            let dval_b = c_pa_b * s[i1m]
                + pa * db[i1m]
                + if i >= 2 {
                    (i as f64 - 1.0) * inv_2p * db[i2m]
                } else {
                    0.0
                }
                + (m as f64) * inv_2p * db[i1m1];
            db[im] = dval_b;
        }
    }

    let out = idx(i_max, m_max, stride);
    (s[out], da[out], db[out])
}
