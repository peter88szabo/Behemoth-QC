//! Stable angular integration for narrow, strongly displaced Gaussians.
//!
//! At k>64, evaluating (r*u-d)^l from its expanded monomials loses digits.
//! Instead rotate the polar axis onto k, evaluate the original factored AO,
//! and set s=k(1-cos(theta)). Azimuthal averaging of a polynomial of degree D
//! is a polynomial of degree at most D in s. An 8-point Gauss-Laguerre rule
//! integrates degrees through 15 exactly, and 16 azimuth points integrate
//! Fourier degrees through 15 exactly. Supported AO/projector degrees ≤15
//! fit comfortably. Extending s=2k to infinity omits an exp(-2k) tail; k>64
//! and bounded supported polynomial degrees keep it negligible at double
//! precision for the admitted physical parameter range. No angular grid is
//! exposed as a chemistry accuracy setting.
use super::native_angular::{harmonics, Polynomial};
use std::f64::consts::PI;

// Gauss-Laguerre α=0 nodes/weights, generated once from the Laguerre Jacobi
// matrix. Constants are pure mathematical quadrature data, not ECP parameters.
const LAGUERRE: [(f64, f64); 8] = [
    (1.70279632305101014e-01, 3.69188589341637841e-01),
    (9.03701776799379908e-01, 4.18786780814342674e-01),
    (2.25108662986613073e+00, 1.75794986637171774e-01),
    (4.26670017028765880e+00, 3.33434922612156556e-02),
    (7.04590540239346552e+00, 2.79453623522567468e-03),
    (1.07585160101809958e+01, 9.07650877335811041e-05),
    (1.57406786412780058e+01, 8.48574671627254087e-07),
    (2.28631317368892617e+01, 1.04800117487151182e-09),
];

/// One primitive shell, retaining its original Gaussian-centre representation.
pub(super) struct AngularGaussian {
    displacement: [f64; 3],
    factors: Vec<Vec<Vec<([usize; 3], f64)>>>,
    powers: Vec<[usize; 3]>,
    normalization: Vec<f64>,
    derivative: usize,
}
impl AngularGaussian {
    /// Primitive normalization is component-specific and includes the signed
    /// contraction coefficient. All coordinates and exponents are atomic units.
    pub fn new(
        components: &[[isize; 3]],
        exponent: f64,
        coefficient: f64,
        displacement: [f64; 3],
        derivative: usize,
    ) -> Self {
        Self {
            displacement,
            factors: components
                .iter()
                .map(|p| {
                    super::native_derivatives::factors(p.map(|v| v as usize), exponent, derivative)
                })
                .collect(),
            powers: components.iter().map(|p| p.map(|v| v as usize)).collect(),
            normalization: components
                .iter()
                .map(|p| coefficient * crate::integrals::nuclear::normalize_prim_gau(exponent, p))
                .collect(),
            derivative,
        }
    }
    /// Factored AO polynomial and centre derivatives; the radial and scaled
    /// angular exponentials are supplied separately by the calling integrator.
    fn values(&self, point: [f64; 3], r: f64) -> Vec<Vec<(f64, f64)>> {
        let d = std::array::from_fn(|q| r * point[q] - self.displacement[q]);
        self.factors
            .iter()
            .zip(&self.normalization)
            .map(|(factors, &norm)| {
                let out = factors
                    .iter()
                    .map(|terms| {
                        terms.iter().fold((0.0, 0.0), |(sum, mag), &(p, c)| {
                            let v = norm * c * monomial(d, p);
                            (sum + v, mag + v.abs())
                        })
                    })
                    .collect();
                out
            })
            .collect()
    }
    /// Project the original primitive directly onto all real harmonics of l.
    /// Returned shape is [m][Cartesian AO][value, Ax, Ay, Az].
    pub fn project(&self, l: usize, r: f64, k: f64) -> Vec<Vec<Vec<(f64, f64)>>> {
        let hs = harmonics(l);
        let planes = match self.derivative {
            0 => 1,
            1 => 4,
            _ => 10,
        };
        let mut out = vec![vec![vec![(0.0, 0.0); planes]; self.powers.len()]; hs.len()];
        for (u, w) in rule(self.displacement, k) {
            let values = self.values(u, r);
            for (m, h) in hs.iter().enumerate() {
                let (y, ymag) = harmonic_value(h, u);
                for (i, ao) in values.iter().enumerate() {
                    for (p, &(v, mag)) in ao.iter().enumerate() {
                        out[m][i][p].0 += w * y * v;
                        out[m][i][p].1 += w * ymag * mag;
                    }
                }
            }
        }
        out
    }
}

/// Evaluate a monomial without division, including zero components/powers.
fn monomial(v: [f64; 3], p: [usize; 3]) -> f64 {
    (0..3).map(|q| v[q].powi(p[q] as i32)).product()
}

/// Real harmonic polynomial value and absolute-term sum on the unit sphere.
fn harmonic_value(h: &Polynomial, u: [f64; 3]) -> (f64, f64) {
    h.iter().fold((0.0, 0.0), |(sum, mag), t| {
        let v = t.coefficient * monomial(u, t.powers);
        (sum + v, mag + v.abs())
    })
}

/// Oriented weighted angular nodes for exp(k*(n·u-1)). Choosing the Cartesian
/// axis least parallel to n avoids a singular azimuth frame at polar axes.
fn rule(direction: [f64; 3], k: f64) -> Vec<([f64; 3], f64)> {
    let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
    let n = direction.map(|v| v / norm);
    let q = (0..3)
        .min_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs()))
        .unwrap();
    let mut axis = [0.0; 3];
    axis[q] = 1.0;
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let v = cross(n, axis);
    let vnorm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let x = v.map(|v| v / vnorm);
    let y = cross(n, x);
    let mut nodes = Vec::with_capacity(128);
    for (s, w) in LAGUERRE {
        let t = 1.0 - s / k;
        let rho = (s / k * (2.0 - s / k)).sqrt();
        for j in 0..16 {
            let phi = 2.0 * PI * j as f64 / 16.0;
            let u = std::array::from_fn(|q| t * n[q] + rho * (phi.cos() * x[q] + phi.sin() * y[q]));
            nodes.push((u, w * 2.0 * PI / (16.0 * k)));
        }
    }
    nodes
}

/// Local product and its six basis-centre derivatives, evaluated before
/// any expansion in powers of the displacement. Gaussian exponentials are
/// factored into the caller's radial Gaussian and this rule's weights.
pub(super) fn local(
    a: &AngularGaussian,
    b: &AngularGaussian,
    direction: [f64; 3],
    r: f64,
    k: f64,
) -> Vec<(f64, f64)> {
    let na = a.powers.len();
    let nb = b.powers.len();
    let size = na * nb;
    let mut out = vec![(0.0, 0.0); size * super::native_derivatives::pairs(a.derivative).len()];
    for (u, w) in rule(direction, k) {
        let av = a.values(u, r);
        let bv = b.values(u, r);
        for i in 0..na {
            for j in 0..nb {
                for (plane, (pa, pb)) in super::native_derivatives::pairs(a.derivative)
                    .iter()
                    .copied()
                    .enumerate()
                {
                    out[plane * size + i * nb + j].0 += w * av[i][pa].0 * bv[j][pb].0;
                    out[plane * size + i * nb + j].1 += w * av[i][pa].1 * bv[j][pb].1;
                }
            }
        }
    }
    out
}
