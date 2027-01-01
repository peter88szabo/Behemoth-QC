//! Spatial Gaussian derivatives for the moving-grid KS Hessian.
//!
//! A GGA depends on density gradients and a kinetic-energy meta-GGA on
//! orbital gradients. Two nuclear derivatives therefore require spatial
//! derivatives of an AO through order three. The atomic contraction and
//! spherical convention are identical to the ordinary grid evaluators.

use super::{
    cartesian_to_spherical_transform, hessian_index, MolecularGridBatch, PreparedAoBasis,
    RhfBasisRepresentation,
};
use ndarray::Array2;

/// AO-by-point planes. The first ten slots are value, x,y,z and
/// xx,xy,xz,yy,yz,zz. Third derivatives are stored once per unordered
/// triple. A density-only calculation needs only the first ten planes.
pub(crate) struct AoSpatialDerivatives {
    pub planes: Vec<Array2<f64>>,
}

/// Slot for the second spatial derivative, valid for axes 0,1,2.
#[inline]
pub(crate) const fn hessian_slot(i: usize, j: usize) -> usize {
    4 + hessian_index(i, j)
}

/// Slot for the third spatial derivative. All permutations share one
/// plane, including mixed components with two different repeated axes.
#[inline]
pub(crate) const fn third_slot(i: usize, j: usize, k: usize) -> usize {
    const SLOT: [[usize; 6]; 3] = [
        [10, 11, 12, 13, 14, 15],
        [11, 13, 14, 16, 17, 18],
        [12, 14, 15, 17, 18, 19],
    ];
    SLOT[i][hessian_index(j, k)]
}

/// Build d^k(x^n exp(-αx²))/dx^k with the common exponential stripped off.
/// Starting from n=0, apply d^k(x f)=x d^k f+k d^(k-1) f. This recurrence
/// avoids negative powers and division at a shell centre or nodal plane.
#[inline]
fn axis_derivatives(x: f64, q: f64, table: &mut [[f64; 4]]) {
    let a = q * x;
    table[0] = [1., a, a * a + q, a * (a * a + 3. * q)];
    for n in 1..table.len() {
        let v = table[n - 1];
        table[n] = [
            x * v[0],
            x * v[1] + v[0],
            x * v[2] + 2. * v[1],
            x * v[3] + 3. * v[2],
        ];
    }
}

/// All distinct products of Cartesian derivatives in the order above.
/// A single Gaussian exponential serves the entire contracted shell.
#[inline]
fn products(x: [f64; 4], y: [f64; 4], z: [f64; 4]) -> [f64; 20] {
    [
        x[0] * y[0] * z[0],
        x[1] * y[0] * z[0],
        x[0] * y[1] * z[0],
        x[0] * y[0] * z[1],
        x[2] * y[0] * z[0],
        x[1] * y[1] * z[0],
        x[1] * y[0] * z[1],
        x[0] * y[2] * z[0],
        x[0] * y[1] * z[1],
        x[0] * y[0] * z[2],
        x[3] * y[0] * z[0],
        x[2] * y[1] * z[0],
        x[2] * y[0] * z[1],
        x[1] * y[2] * z[0],
        x[1] * y[1] * z[1],
        x[1] * y[0] * z[2],
        x[0] * y[3] * z[0],
        x[0] * y[2] * z[1],
        x[0] * y[1] * z[2],
        x[0] * y[0] * z[3],
    ]
}

impl PreparedAoBasis {
    /// Evaluate an integration batch in bohr, returning derivatives with
    /// respect to the spatial point. The derivative on an AO centre has
    /// the opposite sign. The order-two screening bound is not used to
    /// discard third derivatives. Underflowed Gaussian primitives are zero.
    pub(crate) fn spatial_derivatives(
        &self,
        batch: MolecularGridBatch<'_>,
        third: bool,
    ) -> AoSpatialDerivatives {
        if !third {
            let ao = self.evaluate_batch_with_hessian(batch);
            let mut planes = Vec::with_capacity(10);
            planes.push(ao.values);
            planes.extend(ao.gradient);
            planes.extend(ao.hessian);
            return AoSpatialDerivatives { planes };
        }
        let count = batch.len();
        let mut planes = (0..20)
            .map(|_| Array2::<f64>::zeros((self.number_of_aos, count)))
            .collect::<Vec<_>>();
        for shell in &self.shells {
            let transform = (self.representation == RhfBasisRepresentation::Spherical)
                .then(|| cartesian_to_spherical_transform(shell.angular_momentum));
            let np = shell.exponents.len();
            let nc = shell.angular_components.len();
            let mut table =
                std::array::from_fn::<_, 3, _>(|_| vec![[0.; 4]; shell.angular_momentum + 1]);
            let mut cart = vec![[0.; 20]; nc];
            for g in 0..count {
                let point = batch.point(g);
                let r = std::array::from_fn::<_, 3, _>(|i| point[i] - shell.center[i]);
                let rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                cart.fill([0.; 20]);
                for (p, &alpha) in shell.exponents.iter().enumerate() {
                    let radial = (-alpha * rr).exp();
                    if radial == 0. {
                        continue;
                    }
                    for k in 0..3 {
                        axis_derivatives(r[k], -2. * alpha, &mut table[k]);
                    }
                    for (c, &[x, y, z]) in shell.angular_components.iter().enumerate() {
                        let scale = radial * shell.normalized_coefficients[c * np + p];
                        let values = products(table[0][x], table[1][y], table[2][z]);
                        for (v, d) in cart[c].iter_mut().zip(values) {
                            *v += scale * d;
                        }
                    }
                }
                for i in 0..shell.output_count {
                    let ao = shell.first_ao + i;
                    let values = if let Some(t) = &transform {
                        let mut v = [0.; 20];
                        for (c, d) in cart.iter().enumerate() {
                            let coeff = t.coefficient(i, c);
                            if coeff != 0. {
                                for k in 0..20 {
                                    v[k] += coeff * d[k];
                                }
                            }
                        }
                        v
                    } else {
                        cart[i]
                    };
                    for (plane, v) in planes.iter_mut().zip(values) {
                        plane[(ao, g)] = v;
                    }
                }
            }
        }
        AoSpatialDerivatives { planes }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Molecule;

    /// Compare all 20 planes through f functions. Differentiating the
    /// existing Hessian independently in x, y and z checks mixed-index
    /// multiplicities, spherical phases and values exactly on coordinate planes.
    #[test]
    fn spatial_derivatives_through_f_agree_with_displaced_ao_hessians() {
        let molecule = Molecule::new(
            "2
OH
O 0 0 0
H 0 0 0.96
",
        )
        .basis("cc-pvtz");
        let points = [
            [0.4, -0.75, 0., 0.9],
            [0.6, 0.2, 0.8, 0.],
            [-0.3, 0.9, -0.6, -0.2],
        ];
        for rep in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let basis = PreparedAoBasis::new(&molecule, rep).unwrap();
            assert!(basis.shells.iter().any(|s| s.angular_momentum == 3));
            let evaluate = |r: &[[f64; 4]; 3], third| {
                basis.spatial_derivatives(
                    MolecularGridBatch {
                        x: &r[0],
                        y: &r[1],
                        z: &r[2],
                        weights: &[1.; 4],
                        owners: &[0; 4],
                    },
                    third,
                )
            };
            let full = evaluate(&points, true);
            let low = evaluate(&points, false);
            for (p, q) in full.planes.iter().zip(&low.planes) {
                for (&a, &b) in p.iter().zip(q) {
                    assert!((a - b).abs() < 2e-12 * (1. + a.abs()));
                }
            }
            for k in 0..3 {
                let displaced = |h: f64| {
                    let mut r = points;
                    for v in &mut r[k] {
                        *v += h;
                    }
                    evaluate(&r, false)
                };
                let step = 1e-5;
                let plus = displaced(step);
                let minus = displaced(-step);
                for i in 0..3 {
                    for j in i..3 {
                        let slot = hessian_slot(i, j);
                        let fd = (&plus.planes[slot] - &minus.planes[slot]) / (2. * step);
                        for (&a, &b) in full.planes[third_slot(i, j, k)].iter().zip(&fd) {
                            assert!(
                                (a - b).abs() < 1e-7 * (1. + a.abs()),
                                "{rep:?} {i}{j}{k} exact {a:e} FD {b:e}"
                            );
                        }
                    }
                }
            }
        }
    }
}
