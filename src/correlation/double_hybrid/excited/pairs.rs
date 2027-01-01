//! Spin-reduced pair graph for the six independent energy channels.
//! See Head-Gordon et al., CPL 219, 21 (1994),
//! doi:10.1016/0009-2614(94)00070-0 for the underlying CIS(D) correction.

use super::{Amplitudes, Mat, Spin};
use crate::correlation::{
    adc2::Direct,
    cc2::{
        equations::{pair, Dressing, Leg, Space},
        plan::{view as m, Id, Plan, FIXED, R},
    },
};
use anyhow::{ensure, Result};
use ndarray::{s, Axis};

/// Conventional data are all-orbital triangular pair matrices. Fitted
/// data are active rows only, first packed T and then just (ia) rows
/// of T V^+ in occupied-major order. Neither the numerator nor the
/// doubles resolvent uses (ij) or (ab) rows of the inverse-metric leg.
#[derive(Clone, Copy)]
pub(super) enum IntegralData<T> {
    Conventional(T),
    Fitted(T, T),
}

/// Labels of the left orbital blocks and the right spectator (ia|P).
#[derive(Clone, Copy)]
enum Integrals {
    Direct(Direct),
    Factors(Leg, Id),
}

/// One shared recording for all states of a given spin and set of orbitals.
/// The independent excitation variables are spatial b and the parent omega.
pub(super) struct Graph {
    p: Plan,
    s: Space,
    f: usize,
    b: Id,
    omega: Id,
    values: [[Id; 2]; 3],
    gaps: Vec<f64>,
}

/// Scalar product in a row-major ordered spatial pair or single space.
fn inner(p: &mut Plan, i: Id, j: Id, n: usize) -> Id {
    p.product(m(i, 1, n), m(j, n, 1))
}

/// Eq. (10), reduced over spin. For Z=t (OS) or t-Pt (SS), P exchanges
/// virtual indices. The hole and particle losses are negative contractions
/// of Z and g. Only the OS simultaneous exchange changes sign for triplets.
/// The spectator single has already cancelled, for *any* norm of b.
fn indirect(p: &mut Plan, s: Space, g: Id, z: Id, b: Id, field: Id, sign: f64) -> Id {
    let (o, v, q) = (s.o, s.v, s.m());
    let hole = p.product(m(z, o, v * q), m(g, o, v * q).t());
    let zt = p.perm(z, [o, v, q, 1], [1, 0, 2, 3]);
    let gt = p.perm(g, [o, v, q, 1], [1, 0, 2, 3]);
    let particle = p.product(m(zt, v, o * q), m(gt, v, o * q).t());
    let h = p.product(m(hole, o, o), m(b, o, v));
    let a = p.product(m(b, o, v), m(particle, v, v).t());
    let both = p.product(m(z, q, q), m(field, q, 1));
    let w = p.sum(&[(-1., h), (-1., a), (sign, both)]);
    inner(p, b, w, q)
}

impl Graph {
    /// Build the fixed part once from full-range MO pair integrals.
    pub fn new(
        eps: &[f64],
        occ: usize,
        f: usize,
        eri: IntegralData<&Mat>,
        spin: Spin,
        tol: f64,
    ) -> Result<Self> {
        let n = eps.len();
        ensure!(
            f < occ && occ < n && tol.is_finite() && tol > 0.,
            "invalid double-hybrid occupied, virtual, integral or pole settings"
        );
        let o = occ - f;
        let v = n - occ;
        let q = o * v;
        let k = match eri {
            IntegralData::Conventional(g) => {
                ensure!(
                    g.dim() == (pair(n, 0), pair(n, 0)),
                    "wrong shape of double-hybrid MO interaction"
                );
                q
            }
            IntegralData::Fitted(a, b) => {
                ensure!(
                    b.dim() == (q, a.ncols()) && a.nrows() == pair(n - f, 0) && a.ncols() > 0,
                    "wrong shape of active fitted factors"
                );
                a.ncols()
            }
        };
        let s = Space { o, v, k };
        let active: Vec<_> = (f..n)
            .flat_map(|i| (f..=i).map(move |j| pair(i, j)))
            .collect();
        let mut p = Plan::new(tol);
        let diag =
            |e: &[f64]| Mat::from_diag(&ndarray::Array1::from_vec(e.to_vec())).into_raw_vec();
        let oo = p.input(diag(&eps[f..occ]), FIXED);
        let vv = p.input(diag(&eps[occ..]), FIXED);
        let gap = p.gap(oo, vv, o, v);
        let ints = match eri {
            IntegralData::Conventional(g) => {
                Integrals::Direct(Direct::record(s, &mut p, &gather(g, &active), false))
            }
            IntegralData::Fitted(a, b) => Integrals::Factors(
                s.input(&mut p, a),
                p.input(b.iter().copied().collect(), FIXED),
            ),
        };
        let (leg, right) = match ints {
            Integrals::Direct(d) => (d.leg, None),
            Integrals::Factors(a, b) => (a, Some(b)),
        };
        // The RI contraction uses the three-centre integrals T on one
        // side and the metric-weighted factors T V^+ on the other.
        let contract =
            |p: &mut Plan, t: Id| right.map_or(t, |u| p.product(m(t, q, k), m(u, q, k).t()));
        let g = contract(&mut p, leg.ov);
        let minus_g = p.sum(&[(-1., g)]);
        let t = p.doubles(minus_g, gap, None);
        let pt = s.exchange(&mut p, t);
        let ss = p.sum(&[(1., t), (-1., pt)]);
        let ground = [inner(&mut p, g, t, q * q), inner(&mut p, g, ss, q * q)];

        // u_ia,jb = sum_c b_ic (ac|jb) - sum_k b_ka (ki|jb).
        // Spin summation of the squared antisymmetric numerator produces
        // I+sign*Q for OS and (I-P)(I+Q) for SS. Q swaps the two ia pairs.
        // Both commute with D-omega, so only one shifted inverse is needed.
        let b = p.input(vec![0.; q], R);
        let omega = p.input(vec![0.], R);
        let left = s.delta_pair(
            &mut p,
            b,
            Dressing {
                x: leg.vv,
                y: leg.oo,
            },
        );
        let u = contract(&mut p, left);
        let ut = p.transpose(u, q, q);
        let osu = p.sum(&[(1., u), (spin.sign(), ut)]);
        let plus = p.sum(&[(1., u), (1., ut)]);
        let swapped = s.exchange(&mut p, plus);
        let ssu = p.sum(&[(1., plus), (-1., swapped)]);
        let minus_u = p.sum(&[(-1., u)]);
        let d = p.doubles(minus_u, gap, Some(omega));
        let direct = [inner(&mut p, osu, d, q * q), inner(&mut p, ssu, d, q * q)];

        let pg = s.exchange(&mut p, g);
        let spin_g = p.sum(&[(1. + spin.sign(), g), (-1., pg)]);
        let field = p.product(m(spin_g, q, q), m(b, q, 1));
        let indirect = [
            indirect(&mut p, s, g, t, b, field, spin.sign()),
            indirect(&mut p, s, g, ss, b, field, 1.),
        ];
        p.run(0..p.ops.len(), FIXED)?;
        let gaps: Vec<_> = (0..q).map(|i| p.data[gap][i * q + i]).collect();
        ensure!(
            gaps.iter().all(|&x| x > tol && x.is_finite()),
            "nonpositive hybrid occupied-virtual gap"
        );
        Ok(Self {
            p,
            s,
            f,
            b,
            omega,
            values: [ground, direct, indirect],
            gaps,
        })
    }

    /// The smallest D_ij^ab is twice the smallest active particle-hole
    /// energy. Report it even if the corresponding numerator vanishes.
    pub fn min_denominator(&self) -> f64 {
        2. * self.gaps.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// Update the state suffix, preserving all ground panels. The unit
    /// convention normalizes X in the complete parent space before freezing.
    pub fn evaluate(
        &mut self,
        x: &Mat,
        omega: f64,
        mode: Amplitudes,
    ) -> Result<([[f64; 2]; 3], f64)> {
        let r = norm(x, mode);
        ensure!(
            x.dim() == (self.s.o + self.f, self.s.v) && r > 1e-12 && omega.is_finite(),
            "invalid parent state for the perturbative doubles correction"
        );
        self.p.data[self.b] = x.slice(s![self.f.., ..]).iter().map(|a| a / r).collect();
        self.p.data[self.omega][0] = omega;
        self.p.run(0..self.p.ops.len(), R)?;
        let values = self.values.map(|t| t.map(|v| self.p.data[v][0]));
        ensure!(
            values.iter().flatten().all(|a| a.is_finite()),
            "nonfinite CIS(D) correction"
        );
        let min = self
            .gaps
            .iter()
            .flat_map(|a| self.gaps.iter().map(move |b| (a + b - omega).abs()))
            .fold(f64::INFINITY, f64::min);
        Ok((values, min))
    }
}

/// Restrict full-range MO pairs to the active space.
fn gather(g: &Mat, active: &[usize]) -> Mat {
    if g.nrows() == active.len() {
        return g.clone();
    }
    g.select(Axis(0), active).select(Axis(1), active)
}

/// Euclidean X-block product; the indefinite metric belongs to the parent.
fn product(x: &Mat, y: &Mat) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// Scale used by the perturbative input map, independent of the spin sign.
fn norm(x: &Mat, mode: Amplitudes) -> f64 {
    if mode == Amplitudes::Unit {
        product(x, x).sqrt()
    } else {
        1.
    }
}
