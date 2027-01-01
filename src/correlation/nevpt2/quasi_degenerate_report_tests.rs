//! Mixing must not remove unmixed roots or invent a uniquely matched shift.
use super::*;
use ndarray::array;

/// For a 45-degree rotation both reference probabilities are 1/2.
/// The exact symmetric Hamiltonian has a split of twice its coupling.
#[test]
fn equal_weights_do_not_suppress_a_reference_root() {
    let x = 0.5_f64.sqrt();
    let vectors = array![[x, x], [-x, x]];
    let roots = [(3, -1.), (7, -1.)];
    let values = [-1.1, -0.9];
    let text = tables(&roots, &values, &vectors);
    assert!(text.contains("w(root 3)") && text.contains("w(root 7)"));
    assert_eq!(text.matches("0.50000000").count(), 4);
    assert_eq!(text.matches("tied weight in QD states [0, 1]").count(), 2);
    for (k, expected) in [-0.1, 0.1].iter().enumerate() {
        let (_, diagonal) = weights_and_diagonal(&roots, &vectors, k);
        assert!((values[k] - diagonal - expected).abs() < 1e-14);
    }
    assert_eq!(tables(&roots, &values, &(-&vectors)), text);
}

/// Orthogonal columns 0 and 1 have the same largest weight on root 5.
/// The diagonal expectation and all weights reconstruct each eigenvalue
/// together with its own off-diagonal part. The coupling trace vanishes.
#[test]
fn three_states_can_share_one_dominant_root() {
    let x = 0.5_f64.sqrt();
    let u = array![[x, x, 0.], [0.5, -0.5, x], [0.5, -0.5, -x]];
    let energies = array![-2.2, -1.7, -1.0];
    let h = u.dot(&Array2::from_diag(&energies)).dot(&u.t());
    let roots = [(5, h[(0, 0)]), (2, h[(1, 1)]), (8, h[(2, 2)])];
    let mut off = h.clone();
    off.diag_mut().fill(0.);
    let mut trace = 0.;
    for k in 0..3 {
        let (w, e) = weights_and_diagonal(&roots, &u, k);
        assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-14);
        assert!((energies[k] - e - u.column(k).dot(&off.dot(&u.column(k)))).abs() < 1e-14);
        trace += energies[k] - e;
    }
    assert!(trace.abs() < 1e-14);
    let text = tables(&roots, energies.as_slice().unwrap(), &u);
    assert!(text.contains("CAS root 5 has a largest or tied weight in QD states [0, 1]"));
    assert!(text.contains("w(root 2)") && text.contains("w(root 8)"));
}

/// On either side of equal mixing a largest-weight assignment would
/// change discontinuously. The reported diagonal energy changes smoothly.
#[test]
fn diagonal_expectation_is_continuous_across_a_weight_crossing() {
    let roots = [(0, -2.), (1, -1.)];
    let sample = |delta: f64| {
        let (s, c) = (std::f64::consts::FRAC_PI_4 + delta).sin_cos();
        weights_and_diagonal(&roots, &array![[c, -s], [s, c]], 0).1
    };
    assert!((sample(1e-9) - sample(-1e-9)).abs() < 3e-9);
}
