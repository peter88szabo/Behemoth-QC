//! Nonorthogonal unitary evolution and Pauli-projected preparation checks.

use super::algebra::{adjoint, metric_power, norm, trace, Complex, Matrix};
use super::transient::*;

#[test]
fn crank_nicolson_conserves_nonorthogonal_norm_and_reverses_time() {
    let s = Matrix::from_shape_vec(
        (2, 2),
        vec![
            1.2.into(),
            Complex::new(0.1, 0.03),
            Complex::new(0.1, -0.03),
            0.9.into(),
        ],
    )
    .unwrap();
    let root = metric_power(&s, 0.5, 1e-12).unwrap();
    let inverse = metric_power(&s, -0.5, 1e-12).unwrap();
    let hopping: f64 = 0.2;
    let orth_h = Matrix::from_shape_vec(
        (2, 2),
        vec![0.0.into(), hopping.into(), hopping.into(), 0.0.into()],
    )
    .unwrap();
    let h = root.dot(&orth_h).dot(&root);
    let initial =
        inverse.dot(&Matrix::from_shape_vec((2, 1), vec![1.0.into(), 0.0.into()]).unwrap());
    let step = crank_nicolson(&s, &h, 0.1).unwrap();
    assert!(norm(&(adjoint(&step).dot(&s).dot(&step) - &s)) < 1e-12);
    let mut c = initial.clone();
    for _ in 0..100 {
        c = step.dot(&c);
    }
    let populations = fragment_populations(&s, &c, &[0, 1], 2).unwrap();
    assert!((populations.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let expected = (200.0 * (hopping * 0.1 / 2.0).atan()).sin().powi(2);
    assert!((populations[1] - expected).abs() < 1e-12);
    let p = initial.dot(&adjoint(&initial));
    let forward = propagate_density(&s, &h, &p, 0.1).unwrap();
    let reverse = propagate_density(&s, &h, &forward, -0.1).unwrap();
    assert!(norm(&(&reverse - &p)) < 1e-12);
    assert!((trace(&forward.dot(&s)).re - 1.0).abs() < 1e-12);
}

#[test]
fn wavepacket_preparation_excludes_occupied_subspace_and_rejects_fractional_projector() {
    let s = Matrix::from_shape_vec((2, 2), vec![1.0.into(), 0.2.into(), 0.2.into(), 1.1.into()])
        .unwrap();
    let inverse = metric_power(&s, -0.5, 1e-12).unwrap();
    let occupied = inverse
        .dot(
            &Matrix::from_shape_vec((2, 2), vec![1.0.into(), 0.0.into(), 0.0.into(), 0.0.into()])
                .unwrap(),
        )
        .dot(&inverse);
    let seed = Matrix::from_shape_vec((2, 1), vec![1.0.into(), Complex::new(0.5, 0.2)]).unwrap();
    let c = unoccupied_wavepacket(&s, &occupied, &seed).unwrap();
    assert!(norm(&occupied.dot(&s).dot(&c)) < 1e-12);
    assert!((trace(&adjoint(&c).dot(&s).dot(&c)).re - 1.0).abs() < 1e-12);
    assert!(unoccupied_wavepacket(&s, &occupied.mapv(|v| v * 0.5), &seed).is_err());
}
