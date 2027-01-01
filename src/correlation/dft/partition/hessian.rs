//! Analytical nuclear Hessian of a normalized atom-centred grid weight.
//!
//! The integration point moves rigidly with its generating atom. First
//! differentiate in positions relative to this point. Only six coordinates
//! then enter an atomic pair. The final linear change of coordinates puts
//! all derivatives on the nuclei, including the point's owner.
//!
//! Becke, J. Chem. Phys. 88, 2547 (1988). For the role of quadrature weight
//! derivatives in the energy curvature see Johnson and Frisch, Chem. Phys.
//! Lett. 216, 133 (1993).

use super::BeckePartition;

/// Derivatives of the first factor in an ordered pair (a,b), a>b. The
/// second cell has the complementary factor and opposite derivatives.
/// Store both scalar values to preserve the same rounding as the energy.
#[derive(Clone, Copy, Default)]
struct Pair {
    factor: [f64; 2],
    first: [f64; 6],
    second: [[f64; 6]; 6],
    active: bool,
}

/// Reusable storage for a single point. The returned derivatives are in
/// inverse bohr and inverse bohr squared, before the radial/angular weight.
pub(crate) struct BeckeHessianScratch {
    distances: Vec<f64>,
    units: Vec<[f64; 3]>,
    products: Vec<f64>,
    pairs: Vec<Pair>,
    prefix_gradient: Vec<f64>,
    denominator_gradient: Vec<f64>,
    suffix: Vec<f64>,
    pub gradient: Vec<f64>,
    /// Row-major (3N,3N) in atom-major xyz order.
    pub hessian: Vec<f64>,
}

impl BeckeHessianScratch {
    /// Allocate once per worker. No per-point heap storage is needed.
    pub(crate) fn new(n: usize) -> Self {
        Self {
            distances: vec![0.; n],
            units: vec![[0.; 3]; n],
            products: vec![1.; n],
            pairs: vec![Pair::default(); n * n.saturating_sub(1) / 2],
            prefix_gradient: vec![0.; 3 * n],
            denominator_gradient: vec![0.; 3 * n],
            suffix: vec![1.; n + 1],
            gradient: vec![0.; 3 * n],
            hessian: vec![0.; 9 * n * n],
        }
    }

    /// Convert derivatives in R_A - point to physical Cartesian ones.
    /// The owner's relative coordinate is constant. Its displacement
    /// changes every other relative coordinate by minus that displacement.
    fn moving_point(&mut self, owner: usize) {
        let q = self.gradient.len();
        for k in 0..3 {
            let o = 3 * owner + k;
            self.gradient[o] = -(k..q)
                .step_by(3)
                .filter(|&i| i != o)
                .map(|i| self.gradient[i])
                .sum::<f64>();
            for j in 0..q {
                self.hessian[o * q + j] = -(k..q)
                    .step_by(3)
                    .filter(|&i| i != o)
                    .map(|i| self.hessian[i * q + j])
                    .sum::<f64>();
            }
        }
        for k in 0..3 {
            let o = 3 * owner + k;
            for row in self.hessian.chunks_exact_mut(q) {
                row[o] = -(k..q)
                    .step_by(3)
                    .filter(|&i| i != o)
                    .map(|i| row[i])
                    .sum::<f64>();
            }
        }
    }
}

/// Apply the atomic-size correction and three cubic smoothing steps.
/// The derivatives here are with respect to the unadjusted elliptic
/// coordinate μ. Saturation at either endpoint gives zero through order two.
#[inline]
fn smoothing(mu: f64, adjust: f64) -> (f64, f64, f64) {
    let mut t = mu + adjust * (1. - mu * mu);
    if t >= 1. || t <= -1. {
        return (t.clamp(-1., 1.), 0., 0.);
    }
    let mut d = 1. - 2. * adjust * mu;
    let mut h = -2. * adjust;
    for _ in 0..3 {
        let slope = 1.5 * (1. - t * t);
        h = slope * h - 3. * t * d * d;
        d *= slope;
        t = 0.5 * t * (3. - t * t);
    }
    (t, d, h)
}

/// Hessian of the Euclidean norm. At an atom the pair switch is saturated
/// and its derivatives vanish. Avoid division by zero at those points.
#[inline]
fn length_second(unit: [f64; 3], r: f64, k: usize, l: usize) -> f64 {
    if r <= f64::EPSILON {
        return 0.;
    }
    ((if k == l { 1. } else { 0. }) - unit[k] * unit[l]) / r
}

impl BeckePartition {
    /// Differentiate μ R_ab = r_a - r_b twice. Differentiating this
    /// identity preserves both mixed products of dμ and dR_ab. The point
    /// is stationary here, so all indices are local to the two atoms.
    fn pair_hessian(&self, a: usize, b: usize, s: &BeckeHessianScratch) -> Pair {
        let index = a * self.atom_count() + b;
        let inv = self.inverse_distances[index];
        let raw = (s.distances[a] - s.distances[b]) * inv;
        let (smooth, d, h) = smoothing(raw, self.radius_adjustments[index]);
        let mut p = Pair {
            factor: [0.5 * (1. - smooth), 0.5 * (1. + smooth)],
            ..Default::default()
        };
        if d == 0. && h == 0. {
            return p;
        }
        p.active = true;
        let bond =
            std::array::from_fn::<_, 3, _>(|k| (self.centers[a][k] - self.centers[b][k]) * inv);
        let atoms = [a, b];
        let sign = [1., -1.];
        let mut dm = [0.; 6];
        let mut dr = [0.; 6];
        for i in 0..6 {
            let u = i / 3;
            dr[i] = sign[u] * bond[i % 3];
            dm[i] = (sign[u] * s.units[atoms[u]][i % 3] - raw * dr[i]) * inv;
            p.first[i] = -0.5 * d * dm[i];
            for j in 0..=i {
                let v = j / 3;
                let norm = if u == v {
                    let c = atoms[u];
                    sign[u] * length_second(s.units[c], s.distances[c], i % 3, j % 3)
                } else {
                    0.
                };
                let rr = sign[u] * sign[v] * length_second(bond, 1. / inv, i % 3, j % 3);
                let d2m = (norm - raw * rr - dm[i] * dr[j] - dm[j] * dr[i]) * inv;
                let value = -0.5 * (d * d2m + h * dm[i] * dm[j]);
                p.second[i][j] = value;
                p.second[j][i] = value;
            }
        }
        p
    }

    /// Compute the owner's normalized partition and fill its full nuclear
    /// Jacobian and Hessian. Every cell is a product of smooth switches.
    /// Prefix gradients and suffix products implement the product rule
    /// without division by a switch, even when it rounds to zero. Accumulate
    /// second derivatives directly with the adjoint of the quotient instead
    /// of storing a dense Hessian for each cell.
    pub(crate) fn owner_weight_hessian(
        &self,
        point: [f64; 3],
        owner: usize,
        s: &mut BeckeHessianScratch,
    ) -> f64 {
        let n = self.atom_count();
        let q = 3 * n;
        assert!(owner < n && s.products.len() == n);
        s.gradient.fill(0.);
        s.hessian.fill(0.);
        if n == 1 {
            return 1.;
        }
        s.products.fill(1.);
        for a in 0..n {
            let delta = std::array::from_fn::<_, 3, _>(|k| self.centers[a][k] - point[k]);
            let r = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
            s.distances[a] = r;
            s.units[a] = if r > f64::EPSILON {
                delta.map(|x| x / r)
            } else {
                [0.; 3]
            };
            for b in 0..a {
                let p = self.pair_hessian(a, b, s);
                s.products[a] *= p.factor[0];
                s.products[b] *= p.factor[1];
                s.pairs[a * (a - 1) / 2 + b] = p;
            }
        }
        let sum = s.products.iter().sum::<f64>();
        if !(sum > 0. && sum.is_finite()) {
            // Same piecewise-constant nearest-centre fallback as the energy.
            let nearest = s
                .distances
                .iter()
                .enumerate()
                .min_by(|(_, x), (_, y)| x.total_cmp(y))
                .unwrap()
                .0;
            return if nearest == owner { 1. } else { 0. };
        }
        let weight = s.products[owner] / sum;
        s.denominator_gradient.fill(0.);
        for cell in 0..n {
            let adjoint = ((if cell == owner { 1. } else { 0. }) - weight) / sum;
            let mut prefix = 1.;
            s.prefix_gradient.fill(0.);
            let pair_index = |other: usize| {
                let a = cell.max(other);
                let b = cell.min(other);
                (a * (a - 1) / 2 + b, usize::from(cell == b))
            };
            for other in (0..n).rev() {
                let f = if other == cell {
                    1.
                } else {
                    let (k, side) = pair_index(other);
                    s.pairs[k].factor[side]
                };
                s.suffix[other] = s.suffix[other + 1] * f;
            }
            for other in 0..n {
                if cell == other {
                    continue;
                }
                let (idx, side) = pair_index(other);
                let p = &s.pairs[idx];
                let f = p.factor[side];
                if !p.active && f == 1. {
                    continue;
                }
                let sign = if side == 0 { 1. } else { -1. };
                let scale = adjoint * s.suffix[other + 1] * sign;
                let offset = [3 * cell.max(other), 3 * cell.min(other)];
                if p.active && scale != 0. {
                    for i in 0..6 {
                        let x = offset[i / 3] + i % 3;
                        for j in 0..6 {
                            let y = offset[j / 3] + j % 3;
                            s.hessian[x * q + y] += scale * prefix * p.second[i][j];
                        }
                        let v = scale * p.first[i];
                        if v == 0. {
                            continue;
                        }
                        for (y, &dy) in s.prefix_gradient.iter().enumerate() {
                            if dy == 0. {
                                continue;
                            }
                            s.hessian[x * q + y] += v * dy;
                            s.hessian[y * q + x] += v * dy;
                        }
                    }
                }
                for v in &mut s.prefix_gradient {
                    *v *= f;
                }
                for i in 0..6 {
                    s.prefix_gradient[offset[i / 3] + i % 3] += prefix * sign * p.first[i];
                }
                prefix *= f;
            }
            for j in 0..q {
                s.gradient[j] += adjoint * s.prefix_gradient[j];
                s.denominator_gradient[j] += s.prefix_gradient[j];
            }
        }
        // w = p_owner / sum. The two cross terms are needed even for
        // cells whose switch never touches the owner directly.
        for i in 0..q {
            for j in 0..q {
                s.hessian[i * q + j] -= (s.gradient[i] * s.denominator_gradient[j]
                    + s.gradient[j] * s.denominator_gradient[i])
                    / sum;
            }
        }
        s.moving_point(owner);
        weight
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::{partition::BeckeGradientScratch, BeckeRadiusAdjustment};

    /// Compare to the separate reverse derivative used by analytical forces.
    /// Displace the point together with its owner on every branch.
    #[test]
    fn moving_weights_match_differences_of_the_gradient() {
        let c = [
            [0.2, 0.5, -0.5],
            [1.8, -0.3, 1.1],
            [-1.2, 1.0, 0.6],
            [0.1, -1.7, -0.9],
        ];
        let z = [1, 8, 7, 9];
        let mut s = BeckeHessianScratch::new(4);
        for adjustment in [
            BeckeRadiusAdjustment::BraggSlater,
            BeckeRadiusAdjustment::None,
        ] {
            let make = |xyz: &[[f64; 3]]| BeckePartition::new(xyz, &z, adjustment).unwrap();
            let p = make(&c);
            for point in [
                [0.45, 0.21, 0.12],
                [-0.79, 0.3, -1.25],
                [0.9, -1.1, 0.7],
                [70., 20., 30.],
            ] {
                for owner in 0..4 {
                    let w = p.owner_weight_hessian(point, owner, &mut s);
                    let grad = |xyz: &[[f64; 3]], r| {
                        let mut g = [[0.; 3]; 4];
                        let weight = make(xyz).owner_weight_gradient(
                            r,
                            owner,
                            &mut BeckeGradientScratch::new(4),
                            &mut g,
                        );
                        (weight, g.into_iter().flatten().collect::<Vec<_>>())
                    };
                    let (value, g) = grad(&c, point);
                    assert!((value - w).abs() < 2e-14);
                    for i in 0..12 {
                        assert!((s.gradient[i] - g[i]).abs() < 5e-14);
                        let displaced = |d: f64| {
                            let mut xyz = c;
                            let mut r = point;
                            xyz[i / 3][i % 3] += d;
                            if i / 3 == owner {
                                r[i % 3] += d;
                            }
                            grad(&xyz, r).1
                        };
                        let step = 1e-5;
                        let plus = displaced(step);
                        let minus = displaced(-step);
                        for j in 0..12 {
                            let fd = (plus[j] - minus[j]) / (2. * step);
                            let error = (s.hessian[i * 12 + j] - fd).abs();
                            assert!(error < 3e-8, "weight element ({i},{j}) error {error:e}");
                            assert!((s.hessian[i * 12 + j] - s.hessian[j * 12 + i]).abs() < 1e-13);
                        }
                    }
                }
            }
        }
    }

    /// At a nucleus or an exactly saturated point a zero cell factor
    /// cannot produce a division by zero or a spurious force.
    #[test]
    fn saturated_and_single_centre_partitions_are_regular() {
        let centres = [[0., 0., 0.], [0., 0., 2.]];
        for n in 1..=2 {
            let p = BeckePartition::new(&centres[..n], &[1, 1][..n], BeckeRadiusAdjustment::None)
                .unwrap();
            let mut s = BeckeHessianScratch::new(n);
            for r in [[0., 0., 0.], [0., 0., -1.]] {
                assert_eq!(p.owner_weight_hessian(r, 0, &mut s), 1.);
                assert!(s.gradient.iter().chain(&s.hessian).all(|&x| x == 0.));
            }
        }
    }
}
