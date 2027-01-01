const PI: f64 = std::f64::consts::PI;

#[inline(always)]
pub fn overlap_prim_gau_obara_saika_hybride(
    l1: &[isize; 3],
    l2: &[isize; 3],
    expo1: f64,
    expo2: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
) -> f64 {
    // Convert once
    let i = [l1[0] as usize, l1[1] as usize, l1[2] as usize];
    let m = [l2[0] as usize, l2[1] as usize, l2[2] as usize];

    // Precompute pair constants
    let p = expo1 + expo2;
    let mu = expo1 * expo2 / p;

    // Centers and exp(-mu R^2)
    let dx = cent1[0] - cent2[0];
    let dy = cent1[1] - cent2[1];
    let dz = cent1[2] - cent2[2];
    let rab2 = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
    let k_ab = (-mu * rab2).exp();

    // 1D blocks (fast s/p path triggers automatically)
    let sx = os_1d(i[0], m[0], cent1[0], cent2[0], expo1, expo2);
    let sy = os_1d(i[1], m[1], cent1[1], cent2[1], expo1, expo2);
    let sz = os_1d(i[2], m[2], cent1[2], cent2[2], expo1, expo2);

    k_ab * sx * sy * sz
}

#[inline(always)]
fn os_1d(i_max: usize, m_max: usize, a: f64, b: f64, alpha: f64, beta: f64) -> f64 {
    // Try fast s/p path; fallback to DP.
    if let Some(v) = os_1d_sp_fast(i_max, m_max, a, b, alpha, beta) {
        v
    } else {
        os_1d_dp(i_max, m_max, a, b, alpha, beta)
    }
}

#[inline(always)]
fn os_1d_sp_fast(i: usize, m: usize, a: f64, b: f64, alpha: f64, beta: f64) -> Option<f64> {
    // Fast path for i,m ∈ {0,1}. Returns Some(value) if handled, None otherwise.
    if i > 1 || m > 1 {
        return None;
    }

    let p = alpha + beta;
    let px = (alpha * a + beta * b) / p;
    let pa = px - a;
    let pb = px - b;
    let s00 = (PI / p).sqrt();

    match (i, m) {
        (0, 0) => Some(s00),
        (1, 0) => Some(pa * s00),                  // S10 = PA S00
        (0, 1) => Some(pb * s00),                  // S01 = PB S00
        (1, 1) => Some((pa * pb + 0.5 / p) * s00), // S11 = PA*PB*S00 + (1/2p) S00
        _ => None,
    }
}

#[inline(always)]
fn os_1d_dp(i_max: usize, m_max: usize, a: f64, b: f64, alpha: f64, beta: f64) -> f64 {
    // Contiguous DP fallback for general (i_max, m_max)
    let p = alpha + beta;
    let px = (alpha * a + beta * b) / p;
    let pa = px - a;
    let pb = px - b;
    let inv_2p = 0.5 / p;

    let stride = m_max + 1;
    let len = (i_max + 1) * stride;
    let mut s = vec![0.0_f64; len];

    #[inline(always)]
    fn idx(i: usize, m: usize, stride: usize) -> usize {
        i * stride + m
    }

    s[idx(0, 0, stride)] = (PI / p).sqrt();

    // first column (m=0)
    for i in 1..=i_max {
        let t1 = pa * s[idx(i - 1, 0, stride)];
        let t2 = if i >= 2 {
            (i as f64 - 1.0) * inv_2p * s[idx(i - 2, 0, stride)]
        } else {
            0.0
        };
        s[idx(i, 0, stride)] = t1 + t2;
    }

    // first row (i=0)
    for m in 1..=m_max {
        let t1 = pb * s[idx(0, m - 1, stride)];
        let t2 = if m >= 2 {
            (m as f64 - 1.0) * inv_2p * s[idx(0, m - 2, stride)]
        } else {
            0.0
        };
        s[idx(0, m, stride)] = t1 + t2;
    }

    // body
    for i in 1..=i_max {
        for m in 1..=m_max {
            let t1 = pa * s[idx(i - 1, m, stride)];
            let t2 = if i >= 2 {
                (i as f64 - 1.0) * inv_2p * s[idx(i - 2, m, stride)]
            } else {
                0.0
            };
            let t3 = (m as f64) * inv_2p * s[idx(i - 1, m - 1, stride)];
            s[idx(i, m, stride)] = t1 + t2 + t3;
        }
    }

    s[idx(i_max, m_max, stride)]
}
