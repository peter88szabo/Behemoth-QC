//! Primitive electron–nuclear attraction ⟨l1,α,A | -Z/|r-C| | l2,β,B⟩
//! using Obara–Saika style recurrences (Goings' reference formulas).

use crate::numeric::boys::boys_sequence;

const PI: f64 = std::f64::consts::PI;

/// Geometry and Hermite coefficients shared by all nuclear centers for one
/// primitive AO pair. Only the Boys/R recurrence depends on the nucleus.
pub(super) struct PreparedNuclearPrimitive {
    p: f64,
    center: [f64; 3],
    angular: [usize; 3],
    hermite: [Vec<f64>; 3],
}

impl PreparedNuclearPrimitive {
    pub(super) fn new(
        l1: &[isize; 3],
        l2: &[isize; 3],
        alpha: f64,
        beta: f64,
        cent1: &[f64; 3],
        cent2: &[f64; 3],
    ) -> Self {
        debug_assert!(alpha > 0.0 && beta > 0.0);
        let p = alpha + beta;
        Self {
            p,
            center: std::array::from_fn(|axis| (alpha * cent1[axis] + beta * cent2[axis]) / p),
            angular: std::array::from_fn(|axis| (l1[axis] + l2[axis]).max(0) as usize),
            hermite: std::array::from_fn(|axis| {
                hermite_e_axis(l1[axis], l2[axis], cent1[axis] - cent2[axis], alpha, beta)
            }),
        }
    }

    pub(super) fn evaluate(&self, nucleus: &[f64; 3], charge: f64) -> f64 {
        let [lx, ly, lz] = self.angular;
        let ltot = lx + ly + lz;
        let pcx = self.center[0] - nucleus[0];
        let pcy = self.center[1] - nucleus[1];
        let pcz = self.center[2] - nucleus[2];
        let rpc = (pcx * pcx + pcy * pcy + pcz * pcz).sqrt();
        let mut boys = vec![0.0; ltot + 1];
        boys_sequence(ltot, self.p * rpc * rpc, &mut boys);
        let mut r = RCache::new(lx, ly, lz, ltot, self.p, pcx, pcy, pcz, rpc, &boys);
        let mut value = 0.0;
        for tx in 0..=lx {
            for ty in 0..=ly {
                for tz in 0..=lz {
                    value += self.hermite[0][tx]
                        * self.hermite[1][ty]
                        * self.hermite[2][tz]
                        * r.get(tx, ty, tz, 0);
                }
            }
        }
        -charge * (2.0 * PI / self.p) * value
    }
}

#[inline]
pub fn nuclear_prim_gau_obara_saika(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_nuc: &[f64; 3],
    znuc: f64,
) -> f64 {
    PreparedNuclearPrimitive::new(l1, l2, alpha, beta, cent1, cent2).evaluate(cent_nuc, znuc)
}

// Frozen pre-optimization evaluator: independent oracle for prepared pairs.
#[cfg(test)]
fn nuclear_prim_unprepared_reference(
    l1: &[isize; 3],
    l2: &[isize; 3],
    alpha: f64,
    beta: f64,
    cent1: &[f64; 3],
    cent2: &[f64; 3],
    cent_nuc: &[f64; 3],
    znuc: f64,
) -> f64 {
    debug_assert!(alpha > 0.0 && beta > 0.0);

    let p = alpha + beta;
    let ax = cent1[0];
    let ay = cent1[1];
    let az = cent1[2];
    let bx = cent2[0];
    let by = cent2[1];
    let bz = cent2[2];
    let cx = cent_nuc[0];
    let cy = cent_nuc[1];
    let cz = cent_nuc[2];

    let px = (alpha * ax + beta * bx) / p;
    let py = (alpha * ay + beta * by) / p;
    let pz = (alpha * az + beta * bz) / p;

    let pcx = px - cx;
    let pcy = py - cy;
    let pcz = pz - cz;
    let rpc = (pcx * pcx + pcy * pcy + pcz * pcz).sqrt();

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
    let t = p * rpc * rpc;
    boys_sequence(boys_mmax, t, &mut boys);

    let mut r = RCache::new(lx, ly, lz, ltot, p, pcx, pcy, pcz, rpc, &boys);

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

    -znuc * (2.0 * PI / p) * val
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

#[cfg(test)]
mod prepared_tests {
    use super::*;
    use crate::integrals::nuclear::{normalize_prim_gau, nuclear_ao_pair};

    #[test]
    fn prepared_nuclear_pairs_match_frozen_oracle_through_f_shells() {
        let angular: Vec<[isize; 3]> = (0..=3)
            .flat_map(|l| (0..=l).flat_map(move |x| (0..=l - x).map(move |y| [x, y, l - x - y])))
            .collect();
        let a = [0.13, -0.47, 0.91];
        let b = [-0.39, 0.28, -0.22];
        for l1 in &angular {
            for l2 in &angular {
                for (alpha, beta) in [(0.12, 0.31), (1.7, 3.2), (230.0, 0.07)] {
                    let pair = PreparedNuclearPrimitive::new(l1, l2, alpha, beta, &a, &b);
                    for (center, charge) in [
                        (a, 1.0),
                        (b, 17.0),
                        ([0.4, -0.3, 0.2], 8.0),
                        ([90.0, -50.0, 30.0], 0.0),
                    ] {
                        let expected = nuclear_prim_unprepared_reference(
                            l1, l2, alpha, beta, &a, &b, &center, charge,
                        );
                        let actual = pair.evaluate(&center, charge);
                        assert_eq!(
                            actual, expected,
                            "angular {l1:?}/{l2:?}, exponents {alpha}/{beta}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn prepared_nuclear_contraction_preserves_nuclear_and_primitive_order() {
        let a = [0.13, -0.47, 0.91];
        let b = [-0.39, 0.28, -0.22];
        let centers = [a, b, [0.4, -0.3, 0.2]];
        let charges = [1.0, 17.0, 8.0];
        let exps1 = [15.0, 2.1, 0.35];
        let exps2 = [4.1, 0.91];
        let coeffs1 = [0.31, -0.73, 0.48];
        let coeffs2 = [-0.42, 0.9];
        for l1 in [[0, 0, 0], [2, 0, 0], [1, 1, 1]] {
            for l2 in [[0, 0, 0], [0, 1, 0], [0, 2, 1]] {
                let mut expected = 0.0;
                for (center, &charge) in centers.iter().zip(&charges) {
                    let mut sum = 0.0;
                    for (i, &alpha) in exps1.iter().enumerate() {
                        let n1 = normalize_prim_gau(alpha, &l1);
                        for (j, &beta) in exps2.iter().enumerate() {
                            let n2 = normalize_prim_gau(beta, &l2);
                            let value = nuclear_prim_unprepared_reference(
                                &l1, &l2, alpha, beta, &a, &b, center, charge,
                            );
                            sum += n1 * n2 * coeffs1[i] * coeffs2[j] * value;
                        }
                    }
                    expected += sum;
                }
                let actual = nuclear_ao_pair(
                    &l1, &l2, &exps1, &exps2, &coeffs1, &coeffs2, &a, &b, &centers, &charges,
                );
                assert_eq!(actual, expected);
            }
        }
    }
}

struct RCache<'a> {
    lx: usize,
    ly: usize,
    lz: usize,
    nmax: usize,
    p: f64,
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
        p: f64,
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
            p,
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
            let scale = (-2.0 * self.p).powi(n as i32);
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
