//! Compare the blocked reverse RI contraction against the two dense
//! products, including the orientation of a nonsymmetric metric weight.

use super::FactorAdjointAccumulator;
use ndarray::{Array2, Array3};

#[test]
fn ri_adjoint_handles_both_block_orientations_and_repeated_pairs() {
    // At 64 auxiliary columns the first 4096 rows exactly fill a panel.
    // The short tail and repeated unordered pairs test accumulation.
    let factors = Array3::from_shape_fn((5, 5, 64), |(i, j, q)| {
        (i as f64 + (7 * j + 2 * q) as f64).cos() * 0.02
    });
    let long: Vec<_> = (0..4101).map(|p| (p % 5, (p / 5) % 5)).collect();
    let short = vec![(3, 0), (3, 0), (4, 2)];
    for (left, right) in [(&long, &short), (&short, &long)] {
        let a = Array2::from_shape_fn((left.len(), right.len()), |(i, j)| {
            ((17 * i + j) as f64).sin()
        });
        let mut actual = FactorAdjointAccumulator::from_fitted(&factors);
        actual.add_block(&a.view(), left, right);
        let mut reference = FactorAdjointAccumulator::from_fitted(&factors);
        let l = reference.gather(left);
        let r = reference.gather(right);
        let dl = a.dot(&r);
        let dr = a.t().dot(&l);
        reference.metric.scaled_add(-1., &l.t().dot(&dl));
        reference.scatter(left, &dl);
        reference.scatter(right, &dr);
        assert!((&actual.metric - &reference.metric).iter().all(|d| d.abs() < 1e-12));
        assert!((&actual.three_center - &reference.three_center).iter().all(|d| d.abs() < 1e-12));
    }
}
