//! Stable chain rule for the iso-orbital dependence of SCAN.
//!
//! With y=(n, sigma, u=tau-sigma/(8n)), differentiate the Cartesian
//! kernel J^T F'' J + sum_a F'_a y''_a. Contract with P and Q before
//! projecting either free leg back to AOs. In a one-orbital region raw
//! partials of F scale as tau_uniform^-4, but the variation of u for an
//! occupied-virtual rotation vanishes. Factoring those variations first
//! removes a catastrophic subtraction. This is a change of variables
//! only, with the original spin-summed kinetic-energy density in a.u.

use super::OrbitalPartials;
use crate::correlation::dft::functionals::packed_mgga_index as packed;
use std::ops::{Add, Mul};

/// The value, first P and Q derivatives and second Q derivative
/// (ordinary derivative, no factorial) at one quadrature point.
#[derive(Clone, Copy, Default)]
struct Variation {
    v: f64,
    p: f64,
    q: f64,
    qq: f64,
}

impl Variation {
    /// Embed the constant coefficient of a density polynomial.
    fn scalar(v: f64) -> Self {
        Self {
            v,
            ..Default::default()
        }
    }

    /// The density is affine in each signed direction. Its reciprocal
    /// enters the derivatives of the Weizsaecker kinetic-energy density.
    fn inverse_density(self) -> Self {
        let v = 1. / self.v;
        Self {
            v,
            p: -self.p * v * v,
            q: -self.q * v * v,
            qq: 2. * self.q * self.q * v * v * v,
        }
    }
}
impl Add for Variation {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            v: self.v + b.v,
            p: self.p + b.p,
            q: self.q + b.q,
            qq: self.qq + b.qq,
        }
    }
}
impl Mul for Variation {
    type Output = Self;
    /// Product rule, including the two assignments of the Q directions.
    fn mul(self, b: Self) -> Self {
        Self {
            v: self.v * b.v,
            p: self.p * b.v + self.v * b.p,
            q: self.q * b.v + self.v * b.q,
            qq: self.qq * b.v + 2. * self.q * b.q + self.v * b.qq,
        }
    }
}
impl Mul<f64> for Variation {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        Self {
            v: self.v * b,
            p: self.p * b,
            q: self.q * b,
            qq: self.qq * b,
        }
    }
}

impl OrbitalPartials {
    /// Return K[P]+L[Q,Q]/2, K[Q] and the potential variation K[Q,Q] in
    /// order (density, three gradients, tau). For N=0, compute only the
    /// latter on the gradient path. The invariant tensors are partials with
    /// respect to y. P and Q remain fixed as Cartesian descriptors.
    /// Both the first and second derivatives of the Jacobian are included.
    pub(crate) fn changes<const N: usize>(
        &self,
        z: &[f64],
        p: &[f64],
        q: &[f64],
    ) -> ([[[f64; N]; N]; 2], [f64; 5]) {
        let Self { v, f, k, l } = self;
        let mut result = [[[0.; N]; N]; 2];
        if z[0] < 1e-15 {
            return (result, [0.; 5]);
        }
        let d = |i: usize| Variation {
            v: z[i],
            p: p[i],
            q: q[i],
            qq: 0.,
        };
        let n = d(0);
        let r = n.inverse_density();
        let r2 = r * r;
        let sigma = d(1) * d(1) + d(2) * d(2) + d(3) * d(3);
        let mut u = d(4) + sigma * r * (-0.125);
        // The full square avoids a second subtraction in the second
        // variation of sigma/(8n) for a nearly proportional Q.
        u.qq = (-0.25 * r.v)
            * (1..4)
                .map(|i| (q[i] - z[i] * q[0] * r.v).powi(2))
                .sum::<f64>();
        let y = [n, sigma, u];
        let mut first = [Variation::default(); 3];
        let mut second = [[Variation::default(); 3]; 3];
        for a in 0..3 {
            first[a].v = v[a];
            for b in 0..3 {
                let h = f[packed([a, b])];
                first[a].p += h * y[b].p;
                first[a].q += h * y[b].q;
                first[a].qq += h * y[b].qq;
                second[a][b].v = h;
                for c in 0..3 {
                    let g = k[packed([a, b, c])];
                    first[a].qq += g * y[b].q * y[c].q;
                    if N == 0 {
                        continue;
                    }
                    second[a][b].p += g * y[c].p;
                    second[a][b].q += g * y[c].q;
                    second[a][b].qq += g * y[c].qq;
                    for e in 0..3 {
                        second[a][b].qq += l[packed([a, b, c, e])] * y[c].q * y[e].q;
                    }
                }
            }
        }
        let one = Variation::scalar(1.);
        let zero = Variation::default();
        let jac = [
            [one, zero, sigma * r2 * 0.125],
            [zero, d(1) * 2., d(1) * r * (-0.25)],
            [zero, d(2) * 2., d(2) * r * (-0.25)],
            [zero, d(3) * 2., d(3) * r * (-0.25)],
            [zero, zero, one],
        ];
        for i in 0..N {
            for j in 0..=i {
                // Contributions from F' times the Hessians of sigma and u.
                let mut h = match (i, j) {
                    (0, 0) => first[2] * sigma * r2 * r * (-0.25),
                    (1..=3, 0) => first[2] * d(i) * r2 * 0.25,
                    (1..=3, _) if i == j => first[1] * 2. + first[2] * r * (-0.25),
                    _ => zero,
                };
                for a in 0..3 {
                    for b in 0..3 {
                        h = h + jac[i][a] * second[a][b] * jac[j][b];
                    }
                }
                result[0][i][j] = h.p + 0.5 * h.qq;
                result[1][i][j] = h.q;
                result[0][j][i] = result[0][i][j];
                result[1][j][i] = h.q;
            }
        }
        let kqq = std::array::from_fn(|i| {
            (jac[i][0] * first[0] + jac[i][1] * first[1] + jac[i][2] * first[2]).qq
        });
        (result, kqq)
    }
}
