//! Compare against the established independent first-derivative paths.
//! Test all ordered nuclear blocks, including the eliminated last centre.

use super::{nuclear_attraction, nuclear_repulsion, overlap_kinetic, IntegralDerivatives};
use crate::integrals::{
    eri_mcmurchie::ContractedGaussian,
    kinetic_ao_pair_value_and_grad::kinetic_ao_pair_sym_value_and_grad,
    nuclear_ao_pair_value_and_grad::nuclear_ao_pair_single_nucleus_value_and_grad,
    overlap::overlap_ao_pair_value_and_grad,
};
use crate::molecule::Molecule;
use ndarray::Array2;

const EXPA: [f64; 2] = [1.9, 0.28];
const CA: [f64; 2] = [0.71, -0.26];
const EXPB: [f64; 2] = [2.15, 0.57];
const CB: [f64; 2] = [0.13, 0.85];

/// Test each component separately. A total norm alone can hide a failure
/// of the A-C mixed block if several charges sit on the AO centres.
fn check<const D: usize, const H: usize, const K: usize>(
    r: &[[f64; 3]; K],
    analytic: &IntegralDerivatives<D, H>,
    gradient: impl Fn(&[[f64; 3]; K]) -> (f64, [[f64; 3]; K]),
) {
    let (value, g) = gradient(r);
    let tol = 5.0e-12 * (1.0 + value.abs());
    assert!(
        (analytic.value - value).abs() < tol,
        "integral {} vs {value}",
        analytic.value
    );
    let h = 1e-5;
    for a in 0..K {
        for i in 0..3 {
            assert!(
                (analytic.derivative(a, i) - g[a][i]).abs() < tol,
                "gradient {a} {i}"
            );
            let mut plus = *r;
            let mut minus = *r;
            plus[a][i] += h;
            minus[a][i] -= h;
            let gp = gradient(&plus).1;
            let gm = gradient(&minus).1;
            for b in 0..K {
                for j in 0..3 {
                    let fd = (gp[b][j] - gm[b][j]) / (2.0 * h);
                    let exact = analytic.second_derivative(a, i, b, j);
                    assert!(
                        (exact - fd).abs() < 3e-8 * (1.0 + fd.abs()),
                        "({a}:{i},{b}:{j}) analytic={exact} FD={fd}"
                    );
                    assert!((exact - analytic.second_derivative(b, j, a, i)).abs() < tol);
                    let sum: f64 = (0..K).map(|k| analytic.second_derivative(a, i, k, j)).sum();
                    assert!(sum.abs() < tol);
                }
            }
        }
    }
}

#[test]
fn contracted_pair_all_blocks_match_first_derivatives() {
    for (l, m) in [
        ([0, 0, 0], [0, 0, 0]),
        ([0, 1, 0], [0, 0, 1]),
        ([0, 2, 0], [1, 1, 0]),
        ([2, 1, 0], [0, 0, 3]),
        ([1, 1, 2], [0, 2, 1]),
        ([0, 0, 1], [0, 0, 4]),
        ([3, 1, 1], [1, 1, 4]),
    ] {
        for r in [
            [[0.8, 0.5, -0.6], [-0.4, 1.3, -0.1], [0.2, -0.3, 1.2]],
            [[0.0; 3]; 3],
        ] {
            let a = ContractedGaussian::new(&r[0], &l, &EXPA, &CA);
            let b = ContractedGaussian::new(&r[1], &m, &EXPB, &CB);
            let (s, t) = overlap_kinetic(a, b);
            let pair = [r[0], r[1]];
            check(&pair, &s, |p| {
                let (v, x, y) =
                    overlap_ao_pair_value_and_grad(&l, &m, &EXPA, &EXPB, &CA, &CB, &p[0], &p[1]);
                (v, [x, y])
            });
            check(&pair, &t, |p| {
                let (v, x, y) = kinetic_ao_pair_sym_value_and_grad(
                    &l, &m, &EXPA, &EXPB, &CA, &CB, &p[0], &p[1],
                );
                (v, [x, y])
            });
            let v = nuclear_attraction(a, b, r[2], 6.0);
            check(&r, &v, |p| {
                let (v, x, y, z) = nuclear_ao_pair_single_nucleus_value_and_grad(
                    &l, &m, &EXPA, &EXPB, &CA, &CB, &p[0], &p[1], &p[2], 6.0,
                );
                (v, [x, y, z])
            });
        }
    }
}

/// A translationally invariant s-s integral is stationary at coincidence,
/// yet the diagonal is -2 mu S if the two centres can move independently.
#[test]
fn coincident_ao_roles_follow_atom_ownership() {
    let a = ContractedGaussian::new(&[0.; 3], &[0; 3], &[0.75], &[1.0]);
    let s = overlap_kinetic(a, a).0;
    assert!((s.second_derivative(0, 0, 0, 0) + 0.75).abs() < 1e-13);
    let mut h = Array2::zeros((6, 6));
    s.scatter(&[0, 0], 1., &mut h);
    assert!(h.iter().all(|x| *x == 0.));
    s.scatter(&[0, 1], 1., &mut h);
    assert!((h[(0, 3)] - 0.75).abs() < 1e-13);
    let v = nuclear_attraction(a, a, [0., 0., 0.], 1.0);
    h.fill(0.);
    v.scatter(&[0, 0, 1], 1., &mut h);
    for i in 0..3 {
        assert!((h[(i, i)] - v.second_derivative(2, i, 2, i)).abs() < 1e-13);
    }
}

#[test]
fn nuclear_repulsion_curvature_and_collision() {
    let mut m = Molecule::new(
        "2
HHe
H 0 0 0
He 0 0 1
",
    );
    m.atom[1].coord = [0., 0., 2.];
    let h = nuclear_repulsion(&m).unwrap();
    assert_eq!(h[(0, 0)], -0.25);
    assert_eq!(h[(0, 3)], 0.25);
    assert_eq!(h[(2, 2)], 0.5);
    assert_eq!(h[(2, 5)], -0.5);
    m.atom[1].coord = m.atom[0].coord;
    assert!(nuclear_repulsion(&m).is_err());
}
