//! Raman activities and polarizability derivatives, against closed forms.
//!
//! The invariants have exactly known values for tensors of definite symmetry,
//! and the depolarisation ratio has a hard upper bound of 3/4 that no real
//! tensor may exceed. Both are checked here rather than assumed.

use ndarray::Array2;

use super::raman_activity::{
    polarizability_derivatives_along_modes, raman_activities,
};

/// An isotropic tensor derivative scatters with no anisotropy at all.
///
/// For `alpha' = a I` the mean is `a` and the anisotropy vanishes, so the
/// activity is `45 a^2` and the depolarisation ratio is exactly zero. A
/// totally symmetric mode of a highly symmetric molecule approaches this, and
/// its scattered light is completely polarised.
#[test]
fn an_isotropic_derivative_is_completely_polarised() {
    const A: f64 = 2.5;
    let derivative = [[A, 0.0, 0.0], [0.0, A, 0.0], [0.0, 0.0, A]];

    let activities = raman_activities(&[derivative], &[1000.0], &[0]).unwrap();
    let mode = &activities[0];

    assert!(
        (mode.activity_au - 45.0 * A * A).abs() < 1e-12,
        "activity {} should be 45 a^2 = {}",
        mode.activity_au,
        45.0 * A * A
    );
    assert!(
        mode.depolarisation_ratio.abs() < 1e-14,
        "an isotropic derivative is completely polarised, got rho = {}",
        mode.depolarisation_ratio
    );
}

/// A traceless derivative gives the depolarisation ratio its maximum, 3/4.
///
/// With `a' = 0` the ratio becomes `3 g'^2 / (4 g'^2) = 3/4` whatever the
/// anisotropy is. This is the value every non-totally-symmetric mode takes,
/// which is what makes the ratio a symmetry assignment and not just a number.
#[test]
fn a_traceless_derivative_is_depolarised_to_three_quarters() {
    // Traceless and anisotropic; the specific entries do not matter.
    let derivative: [[f64; 3]; 3] =
        [[1.0, 0.4, -0.2], [0.4, -0.6, 0.9], [-0.2, 0.9, -0.4]];
    assert!(
        (derivative[0][0] + derivative[1][1] + derivative[2][2]).abs() < 1e-15,
        "the test tensor must be traceless for the closed form to apply"
    );

    let activities = raman_activities(&[derivative], &[1400.0], &[0]).unwrap();
    assert!(
        (activities[0].depolarisation_ratio - 0.75).abs() < 1e-14,
        "a traceless derivative gives rho = 3/4, got {}",
        activities[0].depolarisation_ratio
    );
}

/// A pure off-diagonal derivative has the anisotropy the `6 x` factor implies.
///
/// For a single symmetric off-diagonal pair of magnitude `c`, `g'^2 = 3 c^2`
/// and the mean is zero, so the activity is `21 c^2`. This is the one test
/// that would catch the factor of six in the anisotropy being dropped or
/// doubled -- the diagonal-only tests above are blind to it.
#[test]
fn an_off_diagonal_derivative_carries_the_factor_of_six() {
    const C: f64 = 0.8;
    let derivative = [[0.0, C, 0.0], [C, 0.0, 0.0], [0.0, 0.0, 0.0]];

    let activities = raman_activities(&[derivative], &[600.0], &[0]).unwrap();
    assert!(
        (activities[0].activity_au - 21.0 * C * C).abs() < 1e-12,
        "activity {} should be 7 g'^2 = 21 c^2 = {}",
        activities[0].activity_au,
        21.0 * C * C
    );
}

/// The invariants do not depend on the orientation of the molecule.
///
/// Rotating the tensor must leave the activity and the depolarisation ratio
/// untouched; that is the entire point of calling them invariants, and it is
/// the property that lets a single number describe a randomly oriented sample.
#[test]
fn the_activity_is_invariant_under_rotation() {
    let derivative = [[1.2, 0.3, -0.1], [0.3, -0.5, 0.7], [-0.1, 0.7, 0.9]];
    // Rotation by 37 degrees about z, then 52 about x.
    let (c1, s1) = (37.0_f64.to_radians().cos(), 37.0_f64.to_radians().sin());
    let (c2, s2) = (52.0_f64.to_radians().cos(), 52.0_f64.to_radians().sin());
    let rz = [[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]];
    let rx = [[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]];
    let mut rotation = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rotation[i][j] = (0..3).map(|k| rx[i][k] * rz[k][j]).sum();
        }
    }
    let mut rotated = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rotated[i][j] = (0..3)
                .flat_map(|k| (0..3).map(move |l| (k, l)))
                .map(|(k, l)| rotation[i][k] * derivative[k][l] * rotation[j][l])
                .sum();
        }
    }

    let original = raman_activities(&[derivative], &[900.0], &[0]).unwrap();
    let turned = raman_activities(&[rotated], &[900.0], &[0]).unwrap();

    assert!(
        (original[0].activity_au - turned[0].activity_au).abs() < 1e-10,
        "{} vs {} after rotation",
        original[0].activity_au,
        turned[0].activity_au
    );
    assert!(
        (original[0].depolarisation_ratio - turned[0].depolarisation_ratio).abs() < 1e-12,
        "{} vs {} after rotation",
        original[0].depolarisation_ratio,
        turned[0].depolarisation_ratio
    );
}

/// No tensor may exceed the 3/4 bound, which a sign error in the anisotropy
/// would break immediately.
#[test]
fn the_depolarisation_ratio_never_exceeds_three_quarters() {
    let tensors = [
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
        [[0.1, 0.9, 0.3], [0.9, -2.0, 0.4], [0.3, 0.4, 5.0]],
        [[-1.0, -0.5, 0.25], [-0.5, -1.0, 0.0], [0.25, 0.0, -1.0]],
    ];
    for tensor in tensors {
        let activity = raman_activities(&[tensor], &[1000.0], &[0]).unwrap();
        let rho = activity[0].depolarisation_ratio;
        assert!(
            (0.0..=0.75 + 1e-14).contains(&rho),
            "the depolarisation ratio {rho} is outside [0, 3/4]"
        );
    }
}

/// The finite-difference derivative recovers a polarizability that is linear
/// in the normal coordinate.
///
/// A central difference is exact for a linear function, so with
/// `alpha(Q) = alpha_0 + Q B` the derivative must come back as `B` to machine
/// precision. That pins the step convention -- the displacement is `delta L`
/// in Cartesian space for a step `delta` in the mass-weighted coordinate -- as
/// well as the difference formula.
#[test]
fn the_finite_difference_derivative_is_exact_for_a_linear_polarizability() {
    // Two atoms, one mode along the first atom's x.
    let coords = vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
    let mut modes = Array2::<f64>::zeros((6, 1));
    modes[(0, 0)] = 0.6;
    modes[(3, 0)] = -0.8;
    let slope = [[0.5, 0.1, 0.0], [0.1, -0.3, 0.2], [0.0, 0.2, 0.7]];

    // alpha depends on the projection of the geometry onto the mode, so the
    // derivative along that mode is exactly `slope` times the mode's own norm
    // -- and with |L| = 1 here, exactly `slope`.
    let polarizability = |displaced: &[f64]| -> anyhow::Result<[[f64; 3]; 3]> {
        let projection: f64 = (0..6)
            .map(|i| (displaced[i] - coords[i]) * modes[(i, 0)])
            .sum();
        Ok(std::array::from_fn(|a| {
            std::array::from_fn(|b| 1.0 + projection * slope[a][b])
        }))
    };

    let derivatives =
        polarizability_derivatives_along_modes(&coords, &modes, &[0], 1.0e-3, polarizability)
            .unwrap();

    for a in 0..3 {
        for b in 0..3 {
            assert!(
                (derivatives[0][a][b] - slope[a][b]).abs() < 1e-10,
                "({a},{b}): {} vs {}",
                derivatives[0][a][b],
                slope[a][b]
            );
        }
    }
}

/// A polarizability that does not change along a mode makes that mode Raman
/// inactive, which is the rule the whole analysis exists to apply.
#[test]
fn a_constant_polarizability_gives_no_activity() {
    let coords = vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
    let mut modes = Array2::<f64>::zeros((6, 1));
    modes[(0, 0)] = 1.0;

    let derivatives = polarizability_derivatives_along_modes(
        &coords,
        &modes,
        &[0],
        1.0e-3,
        |_| Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )
    .unwrap();
    let activity = raman_activities(&derivatives, &[1000.0], &[0]).unwrap();

    assert!(
        activity[0].activity_au < 1e-20,
        "an unchanging polarizability is Raman silent, got {}",
        activity[0].activity_au
    );
}

/// The unit conversion is applied, and in the right direction.
///
/// `bohr^4 / m_e -> A^4 / amu` multiplies by `a_0^4` (a number below one) and
/// by the electron masses per amu (a number near 1823), so the conventional
/// figure is about 143 times the atomic-unit one. Getting the mass factor
/// backwards would divide instead.
#[test]
fn the_conventional_unit_is_larger_than_the_atomic_one() {
    let derivative = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let activity = raman_activities(&[derivative], &[1000.0], &[0]).unwrap();
    let ratio = activity[0].activity_angstrom4_amu / activity[0].activity_au;
    let expected = 0.529_177_210_9_f64.powi(4) * 1_822.888_486_209;
    assert!(
        (ratio - expected).abs() / expected < 1e-12,
        "conversion factor {ratio}, expected {expected}"
    );
}

/// Bad input is refused rather than silently producing a wrong mode list.
#[test]
fn mismatched_input_is_refused() {
    let derivative = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // Two mode indices, one derivative.
    assert!(raman_activities(&[derivative], &[1000.0, 1200.0], &[0, 1]).is_err());
    // An index past the end of the frequency list.
    assert!(raman_activities(&[derivative], &[1000.0], &[3]).is_err());

    let coords = vec![0.0, 0.0, 0.0];
    let modes = Array2::<f64>::zeros((3, 1));
    assert!(polarizability_derivatives_along_modes(&coords, &modes, &[0], 0.0, |_| Ok(
        [[0.0; 3]; 3]
    ))
    .is_err());
    assert!(
        polarizability_derivatives_along_modes(&coords, &modes, &[1], 1e-3, |_| Ok(
            [[0.0; 3]; 3]
        ))
        .is_err(),
        "a mode index past the end of the mode list is an error"
    );
}
