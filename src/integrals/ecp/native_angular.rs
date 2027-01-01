//! Angular algebra for the independent Rust scalar ECP engine.
//!
//! We differentiate the spherical generating function ∫exp(k·u)dΩ = 4π i₀(|k|).
//! Cartesian moments are finite sums of modified spherical Bessel functions,
//! not a numerical angular grid. Real Y_lm projectors are Cartesian polynomials
//! on the unit sphere; their arbitrary phase cancels in |lm><lm|.
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// One term c r^radial u_x^x u_y^y u_z^z on an ECP-centred sphere.
#[derive(Clone, Debug)]
pub(super) struct Term {
    pub powers: [usize; 3],
    pub radial: usize,
    pub coefficient: f64,
}
pub(super) type Polynomial = Vec<Term>;

/// Small integer factorial; all supported angular degrees are at most 15.
fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |v, k| v * k as f64)
}

/// Binomial coefficient, including the boundary cases needed by shell shifts.
fn binomial(n: usize, k: usize) -> f64 {
    factorial(n) / (factorial(k) * factorial(n - k))
}

/// Expand (r u - d)^l about the ECP centre, with d=A-C in bohr.
/// `scale` contains the ORIGINAL primitive's Cartesian normalization, including
/// for the raised/lowered polynomials used to differentiate that primitive.
pub(super) fn shifted(l: [usize; 3], d: [f64; 3], scale: f64) -> Polynomial {
    let mut result = Vec::new();
    for x in 0..=l[0] {
        for y in 0..=l[1] {
            for z in 0..=l[2] {
                let p = [x, y, z];
                let coefficient = (0..3).fold(scale, |v, q| {
                    v * binomial(l[q], p[q]) * (-d[q]).powi((l[q] - p[q]) as i32)
                });
                if coefficient != 0.0 {
                    result.push(Term {
                        powers: p,
                        radial: x + y + z,
                        coefficient,
                    });
                }
            }
        }
    }
    result
}

/// Combine equal angular/radial powers before evaluation, reducing both work
/// and cancellation. This does not screen small physical integral channels.
pub(super) fn combine(terms: Polynomial) -> Polynomial {
    let mut map = BTreeMap::new();
    for t in terms {
        *map.entry((t.powers, t.radial)).or_insert(0.0) += t.coefficient;
    }
    map.into_iter()
        .filter_map(|((powers, radial), coefficient)| {
            (coefficient != 0.0).then_some(Term {
                powers,
                radial,
                coefficient,
            })
        })
        .collect()
}

/// Multiply angular polynomials, adding radial degrees separately. A harmonic
/// is a polynomial on the UNIT sphere, so its angular degree does not add r^l.
pub(super) fn product(a: &Polynomial, b: &Polynomial) -> Polynomial {
    combine(
        a.iter()
            .flat_map(|x| {
                b.iter().map(move |y| Term {
                    powers: std::array::from_fn(|q| x.powers[q] + y.powers[q]),
                    radial: x.radial + y.radial,
                    coefficient: x.coefficient * y.coefficient,
                })
            })
            .collect(),
    )
}

/// Normalized real spherical harmonics for one projector channel, ordered as
/// m=0, cos(φ), sin(φ), ..., cos(lφ), sin(lφ). Expanding the derivative of
/// P_l(z) times (x+i y)^m gives ∫Y_lm Y_l'm' dΩ = δ_ll' δ_mm'.
pub(super) fn harmonics(l: usize) -> Vec<Polynomial> {
    let mut result = Vec::new();
    for m in 0..=l {
        for sine in 0..if m == 0 { 1 } else { 2 } {
            let norm = ((2 * l + 1) as f64 / (4.0 * PI) * factorial(l - m) / factorial(l + m)
                * if m == 0 { 1.0 } else { 2.0 })
            .sqrt();
            let mut poly = Vec::new();
            for k in 0..=(l - m) / 2 {
                let c = norm * if (k + m) % 2 == 0 { 1.0 } else { -1.0 } * factorial(2 * l - 2 * k)
                    / (2.0_f64.powi(l as i32)
                        * factorial(k)
                        * factorial(l - k)
                        * factorial(l - m - 2 * k));
                for y in (sine..=m).step_by(2) {
                    poly.push(Term {
                        powers: [m - y, y, l - m - 2 * k],
                        radial: 0,
                        coefficient: c * binomial(m, y) * if (y / 2) % 2 == 0 { 1.0 } else { -1.0 },
                    });
                }
            }
            result.push(combine(poly));
        }
    }
    result
}

/// Integral of a Cartesian monomial over the unit sphere. Odd powers vanish;
/// for even powers the exact double-factorial formula avoids a grid entirely.
pub(super) fn sphere_moment(p: [usize; 3]) -> f64 {
    if p.iter().any(|v| v % 2 != 0) {
        return 0.0;
    }
    let numerator = p.iter().fold(4.0 * PI, |v, &n| {
        v * (1..n).step_by(2).fold(1.0, |a, b| a * b as f64)
    });
    numerator
        / (1..=p.iter().sum::<usize>() + 1)
            .step_by(2)
            .fold(1.0, |a, b| a * b as f64)
}

/// Scaled i_l(x), with e^-x removed to prevent overflow for displaced tight
/// primitives. A positive power series avoids cancellation at small x; upward
/// recurrence is used only when x is large compared with all required orders.
fn scaled_bessel(x: f64, degree: usize) -> Vec<f64> {
    let mut values = vec![0.0; degree + 1];
    if x <= 40.0_f64.max(2.0 * degree as f64) {
        let mut leading = 1.0;
        for (l, value) in values.iter_mut().enumerate() {
            if l > 0 {
                leading *= x / (2 * l + 1) as f64;
            }
            let mut term = leading;
            let mut sum = term;
            for j in 1..=256 {
                term *= x * x / (2 * j * (2 * l + 2 * j + 1)) as f64;
                sum += term;
                if term.abs() <= 2e-16 * sum.abs() {
                    break;
                }
            }
            *value = (-x).exp() * sum;
        }
    } else {
        let backwards = (-2.0 * x).exp();
        values[0] = (1.0 - backwards) / (2.0 * x);
        if degree > 0 {
            values[1] = ((x - 1.0) + (x + 1.0) * backwards) / (2.0 * x * x);
        }
        for l in 1..degree {
            values[l + 1] = values[l - 1] - (2 * l + 1) as f64 / x * values[l];
        }
    }
    values
}

/// Geometry-dependent moment coefficients. Wick pairings of n derivatives of
/// i₀(|k|) give ∑_p c_p i_(n-p)(|k|)/|k|^p, with direction cosines inside c_p.
/// Coefficients are prepared once per primitive pair, then reused at each r.
pub(super) struct Moments {
    stride: usize,
    degree: usize,
    entries: Vec<(usize, usize, Vec<f64>, f64)>,
}
impl Moments {
    /// Prepare all angular moments through `degree` for the supplied direction.
    pub fn new(vector: [f64; 3], degree: usize) -> Self {
        let norm = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
        let u = vector.map(|v| if norm == 0.0 { 0.0 } else { v / norm });
        let stride = degree + 1;
        let mut entries = Vec::new();
        for x in 0..=degree {
            for y in 0..=degree - x {
                for z in 0..=degree - x - y {
                    let powers = [x, y, z];
                    let n = x + y + z;
                    let mut c = vec![0.0; n / 2 + 1];
                    for px in 0..=x / 2 {
                        for py in 0..=y / 2 {
                            for pz in 0..=z / 2 {
                                let pairs = [px, py, pz];
                                let v = (0..3).fold(1.0, |v, q| {
                                    let a = powers[q];
                                    let b = pairs[q];
                                    v * factorial(a)
                                        / (2.0_f64.powi(b as i32)
                                            * factorial(b)
                                            * factorial(a - 2 * b))
                                        * u[q].powi((a - 2 * b) as i32)
                                });
                                c[px + py + pz] += v;
                            }
                        }
                    }
                    entries.push(((x * stride + y) * stride + z, n, c, sphere_moment(powers)));
                }
            }
        }
        Self {
            stride,
            degree,
            entries,
        }
    }
    /// Return e^-k ∫u^powers exp(k direction·u)dΩ. At k≈0 the regular
    /// series for i_l/k^l prevents a division by tiny powers or 0/0.
    pub fn evaluate(&self, k: f64) -> Vec<f64> {
        let mut out = vec![0.0; self.stride.pow(3)];
        if k == 0.0 {
            for &(i, _, _, value) in &self.entries {
                out[i] = value;
            }
        } else if k < 0.1 {
            let mut ratios = vec![0.0; self.degree + 1];
            let mut leading = 1.0;
            for (l, v) in ratios.iter_mut().enumerate() {
                if l > 0 {
                    leading /= (2 * l + 1) as f64;
                }
                let mut term = leading;
                let mut sum = term;
                for j in 1..=20 {
                    term *= k * k / (2 * j * (2 * l + 2 * j + 1)) as f64;
                    sum += term;
                    if term.abs() < 2e-16 * sum.abs() {
                        break;
                    }
                }
                *v = (-k).exp() * sum;
            }
            for (i, n, c, _) in &self.entries {
                out[*i] = 4.0
                    * PI
                    * c.iter()
                        .enumerate()
                        .map(|(p, a)| a * k.powi((n - 2 * p) as i32) * ratios[n - p])
                        .sum::<f64>();
            }
        } else {
            let bessel = scaled_bessel(k, self.degree);
            for (i, n, c, _) in &self.entries {
                out[*i] = 4.0
                    * PI
                    * c.iter()
                        .enumerate()
                        .map(|(p, a)| a * bessel[n - p] / k.powi(p as i32))
                        .sum::<f64>();
            }
        }
        out
    }
    /// Contract a polynomial and return both its signed sum and the sum of
    /// absolute angular terms. The latter estimates floating-point conditioning
    /// BEFORE cancellation. Radial refinement cannot reduce angular roundoff.
    pub fn contract_bounded(&self, poly: &Polynomial, r: f64, values: &[f64]) -> (f64, f64) {
        let mut sum = 0.0;
        let mut compensation = 0.0;
        let mut magnitude = 0.0;
        for t in poly {
            let term = t.coefficient
                * r.powi(t.radial as i32)
                * values[(t.powers[0] * self.stride + t.powers[1]) * self.stride + t.powers[2]];
            // Compensated addition limits avoidable cancellation in a shell's
            // angular polynomial; magnitude also covers uncertainty in terms.
            let next = sum + term;
            compensation += if sum.abs() >= term.abs() {
                (sum - next) + term
            } else {
                (term - next) + sum
            };
            sum = next;
            magnitude += term.abs();
        }
        (sum + compensation, magnitude)
    }

    /// Value-only convenience for the independent angular identity tests.
    #[cfg(test)]
    pub fn contract(&self, poly: &Polynomial, r: f64, values: &[f64]) -> f64 {
        self.contract_bounded(poly, r, values).0
    }
}
