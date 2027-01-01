//! Small active blocks give prescribed frequencies and metric signs.

use super::*;
use ndarray::{array, Array1};

/// K₋ K₊ is diagonal. Its real roots sample both sides of the cutoff,
/// including equality. A positive root can still have a vanishing metric
/// norm if its K₊ entry is tiny compared with the K₋ entry.
#[test]
fn real_modes_are_recorded_by_the_reason_they_were_dropped() -> Result<()> {
    let plus = Array2::from_diag(&Array1::from_vec(vec![2., -1., 1., 1., 1., 1., 1., 1e-13]));
    let minus = Array2::from_diag(&Array1::from_vec(vec![
        2.,
        -1.,
        -2.,
        0.,
        0.5 * SMALL_SQUARE,
        SMALL_SQUARE,
        2. * SMALL_SQUARE,
        3e13,
    ]));
    let modes = solve_active_block(&plus, &minus)?;
    let d = modes.discarded;
    assert_eq!(d.negative_norm, 1);
    assert_eq!(d.non_positive_square, 2);
    assert_eq!(d.zero_square, 1);
    assert_eq!(d.small_positive_square, 2);
    assert_eq!(d.null_norm, 1);
    assert_eq!(d.complex, 0);
    assert_eq!(d.total(), 6);
    let summary = d.to_string();
    for label in [
        "negative norm 1",
        "negative ω² 1",
        "zero ω² 1",
        "small positive ω² 2",
        "near-null norm 1",
        "complex ω² 0",
    ] {
        assert!(summary.contains(label), "{summary}");
    }
    assert!((modes.omega[0] - (2. * SMALL_SQUARE).sqrt()).abs() < 1e-12);
    assert!((modes.omega[1] - 2.).abs() < 1e-12);
    for k in 0..8 {
        let norm = modes.u.column(k).dot(&modes.v.column(k));
        if k < 2 {
            assert!((norm - 1.).abs() < 1e-12);
        } else {
            assert_eq!(norm, 0.);
        }
    }
    Ok(())
}

/// Two symmetric factors produce a real antisymmetric product with
/// eigenvalues ±i. These two modes are not transitions to lower roots.
#[test]
fn a_conjugate_pair_is_reported_as_two_complex_modes() -> Result<()> {
    let r = solve_active_block(&array![[1., 0.], [0., -1.]], &array![[0., 1.], [1., 0.]])?;
    assert_eq!(
        r.discarded,
        DiscardedModes {
            complex: 2,
            ..Default::default()
        }
    );
    assert_eq!(r.discarded.total(), 2);
    assert!(r.u.iter().chain(&r.v).all(|&x| x == 0.));
    Ok(())
}

/// An invalid response matrix cannot supply a valid set of mode counts.
#[test]
fn nonfinite_active_blocks_fail_before_the_eigensolve() {
    for x in [f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(solve_active_block(&array![[x]], &array![[2.]]).is_err());
    }
}
