//! Primitive erf-softened nuclear attraction integrals (Obara--Saika style).
//!
//! Evaluates:
//!   ⟨l1,α,A | erf(β r_C)/r_C | l2,γ,B⟩
//! with r_C = |r - C|, using the identity that the erf kernel is the
//! Coulomb potential of a normalized Gaussian charge (eta = beta^2).

use crate::numeric::boys::boys_sequence;

const PI: f64 = std::f64::consts::PI;

#[inline]
pub fn nuclear_attraction_erf_ao_pair(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    beta_c: f64,
) -> f64 {
    debug_assert!(alpha > 0.0 && beta > 0.0);
    debug_assert!(beta_c >= 0.0);

    let p = alpha + beta;
    let ax = cent1[0];
    let ay = cent1[1];
    let az = cent1[2];
    let bx = cent2[0];
    let by = cent2[1];
    let bz = cent2[2];
    let cx = cent_c[0];
    let cy = cent_c[1];
    let cz = cent_c[2];

    let px = (alpha * ax + beta * bx) / p;
    let py = (alpha * ay + beta * by) / p;
    let pz = (alpha * az + beta * bz) / p;

    let pcx = px - cx;
    let pcy = py - cy;
    let pcz = pz - cz;
    let rpc2 = pcx * pcx + pcy * pcy + pcz * pcz;
    let rpc = rpc2.sqrt();

    let eta = beta_c * beta_c;
    if eta == 0.0 {
        return 0.0;
    }
    let rho = p * eta / (p + eta);
    let kappa = (eta / (p + eta)).sqrt();

    let lx = (l1[0] + l2[0]).max(0) as usize;
    let ly = (l1[1] + l2[1]).max(0) as usize;
    let lz = (l1[2] + l2[2]).max(0) as usize;
    let ltot = lx + ly + lz;

    let qx = ax - bx;
    let qy = ay - by;
    let qz = az - bz;

    let ex = hermite_e_axis(l1[0], l2[0], qx, alpha, beta);
    let ey = hermite_e_axis(l1[1], l2[1], qy, alpha, beta);
    let ez = hermite_e_axis(l1[2], l2[2], qz, alpha, beta);

    let boys_mmax = ltot;
    let mut boys = vec![0.0f64; boys_mmax + 1];
    let t = rho * rpc2;
    boys_sequence(boys_mmax, t, &mut boys);

    let mut r = RCache::new(lx, ly, lz, ltot, rho, pcx, pcy, pcz, rpc, &boys);

    let mut val = 0.0f64;
    for tx in 0..=lx {
        let ex_t = ex[tx];
        for ty in 0..=ly {
            let ey_u = ey[ty];
            for tz in 0..=lz {
                let ez_v = ez[tz];
                let r_tuv = r.get(tx, ty, tz, 0);
                val += ex_t * ey_u * ez_v * r_tuv;
            }
        }
    }

    (2.0 * PI / p) * kappa * val
}

pub fn nuclear_attraction_erf_ao_pair_sp(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_c: &[f64; 3],
    beta_c: f64,
) -> f64 {
    debug_assert!(alpha > 0.0 && beta > 0.0);
    debug_assert!(beta_c >= 0.0);

    let p = alpha + beta;
    let ax = cent1[0];
    let ay = cent1[1];
    let az = cent1[2];
    let bx = cent2[0];
    let by = cent2[1];
    let bz = cent2[2];
    let cx = cent_c[0];
    let cy = cent_c[1];
    let cz = cent_c[2];

    let px = (alpha * ax + beta * bx) / p;
    let py = (alpha * ay + beta * by) / p;
    let pz = (alpha * az + beta * bz) / p;

    let pcx = px - cx;
    let pcy = py - cy;
    let pcz = pz - cz;
    let rpc2 = pcx * pcx + pcy * pcy + pcz * pcz;
    let rpc = rpc2.sqrt();

    let eta = beta_c * beta_c;
    if eta == 0.0 {
        return 0.0;
    }
    let rho = p * eta / (p + eta);
    let kappa = (eta / (p + eta)).sqrt();

    let lx = (l1[0] + l2[0]).max(0) as usize;
    let ly = (l1[1] + l2[1]).max(0) as usize;
    let lz = (l1[2] + l2[2]).max(0) as usize;
    let ltot = lx + ly + lz;

    let boys_mmax = ltot;
    let mut boys = vec![0.0f64; boys_mmax + 1];
    let t = rho * rpc2;
    boys_sequence(boys_mmax, t, &mut boys);

    let mut r = RCache::new(lx, ly, lz, ltot, rho, pcx, pcy, pcz, rpc, &boys);

    let qx = ax - bx;
    let qy = ay - by;
    let qz = az - bz;
    let mu = alpha * beta / p;
    let kab = (-mu * (qx * qx + qy * qy + qz * qz)).exp();

    let cx_coefs = sp_coeffs(l1[0], l2[0], px, ax, bx, p);
    let cy_coefs = sp_coeffs(l1[1], l2[1], py, ay, by, p);
    let cz_coefs = sp_coeffs(l1[2], l2[2], pz, az, bz, p);

    let mut val = 0.0f64;
    for tx in 0..=lx {
        for ty in 0..=ly {
            for tz in 0..=lz {
                let coef = cx_coefs[tx] * cy_coefs[ty] * cz_coefs[tz];
                if coef == 0.0 {
                    continue;
                }
                let r_tuv = r.get(tx, ty, tz, 0);
                val += coef * r_tuv;
            }
        }
    }

    (2.0 * PI / p) * kappa * kab * val
}

fn sp_coeffs(l1: isize, l2: isize, p: f64, ax: f64, bx: f64, p_sum: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; (l1 + l2).max(0) as usize + 1];
    let px_a = p - ax;
    let px_b = p - bx;
    let inv2p = 1.0 / (2.0 * p_sum);
    match (l1, l2) {
        (0, 0) => out[0] = 1.0,
        (1, 0) => {
            out[0] = px_a;
            out[1] = inv2p;
        }
        (0, 1) => {
            out[0] = px_b;
            out[1] = inv2p;
        }
        (1, 1) => {
            out[0] = px_a * px_b + inv2p;
            out[1] = (px_a + px_b) * inv2p;
            out[2] = 0.25 / (p_sum * p_sum);
        }
        _ => {}
    }
    out
}

fn hermite_e_axis(l1: isize, l2: isize, qx: f64, a: f64, b: f64) -> Vec<f64> {
    let l1u = l1.max(0) as usize;
    let l2u = l2.max(0) as usize;
    let ltot = l1u + l2u;
    let mut out = vec![0.0f64; ltot + 1];
    for t in 0..=ltot {
        out[t] = hermite_e_rec(l1, l2, t as isize, qx, a, b);
    }
    out
}

fn hermite_e_rec(i: isize, j: isize, t: isize, qx: f64, a: f64, b: f64) -> f64 {
    let p = a + b;
    let q = a * b / p;
    if t < 0 || t > (i + j) {
        return 0.0;
    }
    if i == 0 && j == 0 && t == 0 {
        return (-q * qx * qx).exp();
    }
    if i < 0 || j < 0 {
        return 0.0;
    }
    if j == 0 {
        let dum1 = hermite_e_rec(i - 1, j, t - 1, qx, a, b) * 0.5 / p;
        let dum2 = hermite_e_rec(i - 1, j, t, qx, a, b) * q * qx / a;
        let dum3 = hermite_e_rec(i - 1, j, t + 1, qx, a, b) * (t + 1) as f64;
        dum1 - dum2 + dum3
    } else {
        let dum1 = hermite_e_rec(i, j - 1, t - 1, qx, a, b) * 0.5 / p;
        let dum2 = hermite_e_rec(i, j - 1, t, qx, a, b) * q * qx / b;
        let dum3 = hermite_e_rec(i, j - 1, t + 1, qx, a, b) * (t + 1) as f64;
        dum1 + dum2 + dum3
    }
}

struct RCache<'a> {
    lx: usize,
    ly: usize,
    lz: usize,
    nmax: usize,
    rho: f64,
    pcx: f64,
    pcy: f64,
    pcz: f64,
    rpc: f64,
    boys: &'a [f64],
    data: Vec<f64>,
}

impl<'a> RCache<'a> {
    fn new(
        lx: usize,
        ly: usize,
        lz: usize,
        nmax: usize,
        rho: f64,
        pcx: f64,
        pcy: f64,
        pcz: f64,
        rpc: f64,
        boys: &'a [f64],
    ) -> Self {
        let size = (lx + 1) * (ly + 1) * (lz + 1) * (nmax + 1);
        Self {
            lx,
            ly,
            lz,
            nmax,
            rho,
            pcx,
            pcy,
            pcz,
            rpc,
            boys,
            data: vec![f64::NAN; size],
        }
    }

    fn idx(&self, t: usize, u: usize, v: usize, n: usize) -> usize {
        (((t * (self.ly + 1) + u) * (self.lz + 1) + v) * (self.nmax + 1)) + n
    }

    fn get(&mut self, t: usize, u: usize, v: usize, n: usize) -> f64 {
        let idx = self.idx(t, u, v, n);
        if !self.data[idx].is_nan() {
            return self.data[idx];
        }
        let val = self.eval(t, u, v, n);
        self.data[idx] = val;
        val
    }

    fn eval(&mut self, t: usize, u: usize, v: usize, n: usize) -> f64 {
        if t == 0 && u == 0 && v == 0 {
            let scale = (-2.0 * self.rho).powi(n as i32);
            return scale * self.boys[n];
        }
        if t == 0 && u == 0 {
            let mut val = 0.0;
            if v > 1 {
                val += (v as f64 - 1.0) * self.get(t, u, v - 2, n + 1);
            }
            val += self.pcz * self.get(t, u, v - 1, n + 1);
            return val;
        }
        if t == 0 {
            let mut val = 0.0;
            if u > 1 {
                val += (u as f64 - 1.0) * self.get(t, u - 2, v, n + 1);
            }
            val += self.pcy * self.get(t, u - 1, v, n + 1);
            return val;
        }
        let mut val = 0.0;
        if t > 1 {
            val += (t as f64 - 1.0) * self.get(t - 2, u, v, n + 1);
        }
        val += self.pcx * self.get(t - 1, u, v, n + 1);
        val
    }
}
