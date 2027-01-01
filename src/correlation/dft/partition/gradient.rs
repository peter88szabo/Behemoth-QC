//! Reverse differentiation of one normalized Becke weight.
//!
//! Quadrature needs only the weight of the point's owner. Propagating that
//! scalar backwards through the products costs O(N^2), whereas propagating
//! all Cartesian directions through every product costs O(N^3). Saved prefix
//! products avoid division by cell factors, including exactly zero factors.
use super::BeckePartition;

#[derive(Clone, Copy, Default)]
struct PairTape {
    prefix_first: f64,
    prefix_second: f64,
    smooth: f64,
    derivative: f64,
    raw_mu: f64,
}

pub(crate) struct BeckeGradientScratch {
    distances: Vec<f64>,
    units: Vec<[f64; 3]>,
    products: Vec<f64>,
    adjoints: Vec<f64>,
    pairs: Vec<PairTape>,
}

impl BeckeGradientScratch {
    pub(crate) fn new(n: usize) -> Self {
        Self { distances: vec![0.0; n], units: vec![[0.0; 3]; n],
            products: vec![1.0; n], adjoints: vec![0.0; n],
            pairs: vec![PairTape::default(); n*(n-1)/2] }
    }
}

impl BeckePartition {
    /// Owner weight and its nuclear derivative, including motion of the point
    /// with its owner atom. Caller-owned scratch avoids per-point allocations.
    pub(crate) fn owner_weight_gradient(
        &self, point: [f64; 3], owner: usize,
        scratch: &mut BeckeGradientScratch, gradient: &mut [[f64; 3]],
    ) -> f64 {
        let n = self.atom_count();
        assert_eq!(gradient.len(), n);
        assert_eq!(scratch.products.len(), n);
        assert!(owner < n);
        scratch.products.fill(1.0);
        gradient.fill([0.0; 3]);
        for a in 0..n {
            let delta = std::array::from_fn::<_, 3, _>(|k| point[k] - self.centers[a][k]);
            let r = delta.iter().map(|v| v*v).sum::<f64>().sqrt();
            scratch.distances[a] = r;
            scratch.units[a] = if r > f64::EPSILON { delta.map(|v| v/r) } else { [0.0; 3] };
        }
        let mut index = 0;
        for a in 0..n { for b in 0..a {
            let pair = a*n+b;
            let raw = (scratch.distances[a]-scratch.distances[b])*self.inverse_distances[pair];
            let adjustment = self.radius_adjustments[pair];
            let adjusted = raw + adjustment*(1.0-raw*raw);
            let mut smooth = adjusted.clamp(-1.0, 1.0);
            let mut derivative = if adjusted > -1.0 && adjusted < 1.0 {
                1.0-2.0*adjustment*raw
            } else { 0.0 };
            for _ in 0..3 {
                derivative *= 1.5*(1.0-smooth*smooth);
                smooth = 0.5*smooth*(3.0-smooth*smooth);
            }
            scratch.pairs[index] = PairTape { prefix_first: scratch.products[a],
                prefix_second: scratch.products[b], smooth, derivative, raw_mu: raw };
            scratch.products[a] *= 0.5*(1.0-smooth);
            scratch.products[b] *= 0.5*(1.0+smooth);
            index += 1;
        }}
        let sum = scratch.products.iter().sum::<f64>();
        if !(sum > 0.0 && sum.is_finite()) {
            let nearest = scratch.distances.iter().enumerate()
                .min_by(|(_,a),(_,b)| a.total_cmp(b)).unwrap().0;
            return if nearest == owner { 1.0 } else { 0.0 };
        }
        let weight = scratch.products[owner]/sum;
        scratch.adjoints.fill(-weight/sum);
        scratch.adjoints[owner] += 1.0/sum;
        let mut point_gradient = [0.0; 3];
        for a in (0..n).rev() { for b in (0..a).rev() {
            index -= 1;
            let t = scratch.pairs[index];
            let bar = 0.5*(scratch.adjoints[b]*t.prefix_second
                - scratch.adjoints[a]*t.prefix_first)*t.derivative;
            scratch.adjoints[a] *= 0.5*(1.0-t.smooth);
            scratch.adjoints[b] *= 0.5*(1.0+t.smooth);
            // Saturated cell factors and zero product prefixes produce an
            // exactly zero adjoint; their Cartesian propagation is needless.
            if bar == 0.0 { continue; }
            let inverse = self.inverse_distances[a*n+b];
            for k in 0..3 {
                let pa = bar*inverse*scratch.units[a][k];
                let pb = bar*inverse*scratch.units[b][k];
                let bond = bar*t.raw_mu*inverse*inverse*(self.centers[a][k]-self.centers[b][k]);
                gradient[a][k] -= pa+bond;
                gradient[b][k] += pb+bond;
                point_gradient[k] += pa-pb;
            }
        }}
        for k in 0..3 { gradient[owner][k] += point_gradient[k]; }
        weight
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::dft::BeckeRadiusAdjustment;

    #[test]
    fn owner_reverse_gradient_matches_full_forward_response() {
        let centers = [[0.0,0.0,0.0], [1.7,0.1,0.0], [-0.4,1.5,0.2], [3.2,-0.8,1.2]];
        let charges = [8,1,6,17];
        let n = centers.len();
        for adjustment in [BeckeRadiusAdjustment::None, BeckeRadiusAdjustment::BraggSlater] {
            let p = BeckePartition::new(&centers, &charges, adjustment).unwrap();
            let mut scratch = BeckeGradientScratch::new(n);
            for point in [[0.35,0.28,-0.17], centers[0], centers[3], [12.0,-4.0,8.0]] {
                let mut w = vec![0.0;n];
                let mut dw = vec![0.0;n*(3+3*n)];
                p.weights_and_derivatives(point, &mut w, &mut dw);
                for owner in 0..n {
                    let mut g = vec![[0.0;3];n];
                    let weight = p.owner_weight_gradient(point, owner, &mut scratch, &mut g);
                    assert!((weight-w[owner]).abs() < 1e-14);
                    for atom in 0..n { for k in 0..3 {
                        let expected = dw[owner*(3+3*n)+3+3*atom+k]
                            + if atom == owner { dw[owner*(3+3*n)+k] } else { 0.0 };
                        assert!((g[atom][k]-expected).abs() < 2e-13,
                            "owner={owner} atom={atom} axis={k}: {} vs {expected}", g[atom][k]);
                    }}
                }
            }
        }
    }
}
