//! Compare all canonical AO weights and all orbital rotations with an
//! ordered reference transformation, including frozen and repeated indices.

use super::super::{back_transform as dense_back, symmetrise_eightfold};
use super::{back_transform, fold, pair, Mat};
use crate::integrals::ao_to_mo::transform_ao_eri_block;
use crate::molecule_integrals::PackedAoEri;
use ndarray::Array4;

#[test]
fn packed_bse_contraction_matches_ordered_reference_for_rectangular_coefficients() {
    // Five AOs span four real MOs. The Green window contains orbital
    // zero while the screening window starts at occupied orbital one.
    let (aos, n) = (5, 4);
    let c = Mat::from_shape_fn((aos, n), |(i, j)| ((7 * i + 11 * j + 2) as f64).cos() * 0.6);
    let ao = Array4::from_shape_fn((aos, aos, aos, aos), |(i, j, k, l)| {
        ((pair(pair(i, j), pair(k, l)) + 3) as f64).sin()
    });
    let packed = PackedAoEri::from_tensor(&ao);
    let coulomb = Array4::from_shape_fn((1, 2, 1, 2), |(_, a, _, b)| 0.12 + (2 * a + b) as f64);
    let vertex = Array4::from_shape_fn((n, n, 1, 2), |(p, q, _, b)| {
        ((2 * p + 7 * q + b) as f64).cos()
    });
    let exchange = Array4::from_shape_fn((1, 1, 2, 2), |(_, _, a, b)| -0.21 + (a + 2 * b) as f64);
    let weights = fold(n, (0, 1, 2), &coulomb, &vertex, &exchange);
    let (rotation, force) = back_transform(&c, &packed, &weights).unwrap();

    let mut ordered = Array4::zeros((n, n, n, n));
    for ((i, a, j, b), &w) in coulomb.indexed_iter() {
        ordered[(i + 1, a + 2, j + 1, b + 2)] += w;
    }
    for ((p, q, j, b), &w) in vertex.indexed_iter() {
        ordered[(p, q, j + 1, b + 2)] += w;
    }
    for ((i, j, a, b), &w) in exchange.indexed_iter() {
        ordered[(i + 1, j + 1, a + 2, b + 2)] += w;
    }
    let ordered = symmetrise_eightfold(&ordered);
    let expected = dense_back(&ordered, &c).unwrap();
    let eri = transform_ao_eri_block(&packed, &c, 0..n, 0..n, 0..n, 0..n).unwrap();
    let matrix = |a: Array4<f64>| a.into_shape((n, n * n * n)).unwrap();
    let exact = matrix(eri).dot(&matrix(ordered).t()) * 4.;
    assert!((&rotation - &exact).iter().all(|e| e.abs() < 1e-11));
    let mut sum = vec![0.; pair(pair(aos, 0), 0)];
    for ((i, j, k, l), &w) in expected.indexed_iter() {
        sum[pair(pair(i, j), pair(k, l))] += w;
    }
    for ((i, j, k, l), _) in expected.indexed_iter() {
        let w = sum[pair(pair(i, j), pair(k, l))];
        assert!((force.get(i, j, k, l) - w).abs() < 1e-11);
    }
}
