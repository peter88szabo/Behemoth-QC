//! Validation of the Slater two-centre integrals.
//!
//! Four independent kinds of check are used, because each catches a class of
//! error the others cannot.
//!
//! # 1. Reference values
//!
//! The twelve overlaps below are tabulated in Fernandez Rico, Lopez and
//! Ramirez, *J. Comput. Chem.* **9**, 790 (1988), Table I and in Yuekcue and
//! Yuekcue, *AIP Conf. Proc.* **1815**, 030021 (2017), Table II. Their
//! *magnitudes* are reproduced here to 1e-14 or better.
//!
//! Their **signs are not usable as a convention reference**, which is worth
//! stating plainly because it is a trap. Yuekcue's Table II cites a different
//! literature source on different rows (their refs [22], [23], [24]), and those
//! sources do not share an axis convention: row `<3|b>` is quoted in the common
//! frame while row `<4|b>` is quoted in the lined-up frame. Signs are therefore
//! taken from independent 30-digit quadrature in prolate spheroidal coordinates
//! rather than from the papers. In the lined-up frame every one of these
//! integrals is positive, as the facing geometry requires.
//!
//! One published value is simply wrong. Rico's Table I gives
//! `<2p0(2.0)|2p0(2.0)>` at R = 1.4 as `1.00740382147740e-1`, where both
//! 40-digit quadrature (`0.10074038214744108953`) and Truhlar's entirely
//! independent Loewdin-alpha implementation (`1.00740382147441e-1`) give
//! `...147441`. Two unrelated algorithms agreeing against the table identifies a
//! typo in its last three digits.
//!
//! # 2. Frame relations
//!
//! The lined-up integral is symmetric under exchanging the two primitives with
//! their centres (Silver and Ruedenberg Eq. (31)); the common-frame integral
//! picks up `(-1)^(l_a + l_b)` from inversion through the bond midpoint. Both
//! are asserted, since this is the relation Truhlar's `EHT1.0` violates.
//!
//! # 3. Closed one-centre limits
//!
//! `<1s|T|1s> = zeta^2 / 2` and `<1s|-Z/r|1s> = -Z zeta` exercise the kinetic
//! and nuclear-attraction reductions end to end, including the shifted
//! principal quantum numbers where an off-by-one would otherwise hide.
//!
//! # 4. Closed two-centre form
//!
//! `S_1s1s = exp(-zeta R) (1 + zeta R + (zeta R)^2 / 3)` is checked over a range
//! of separations, which pins the distance dependence rather than single points.

use super::convention::AxisConvention;
use super::kinetic::kinetic_two_centre;
use super::nuclear::{nuclear_attraction_on_centre_a, nuclear_attraction_on_centre_b};
use super::overlap::overlap_two_centre;
use super::primitive::SlaterPrimitive;

/// Relative agreement demanded against the quadrature references.
const REFERENCE_TOLERANCE: f64 = 1.0e-13;

fn primitive(n: i32, l: i32, m: i32, zeta: f64) -> SlaterPrimitive {
    SlaterPrimitive::new(n, l, m, zeta).expect("test primitive must be valid")
}

fn assert_relative(actual: f64, expected: f64, tolerance: f64, label: &str) {
    let error = if expected == 0.0 {
        actual.abs()
    } else {
        ((actual - expected) / expected).abs()
    };
    assert!(
        error <= tolerance,
        "{label}: got {actual:.16e}, expected {expected:.16e}, relative error {error:.3e}"
    );
}

/// `(label, a, b, separation, lined-up reference)`.
///
/// References are 30-digit quadrature values; every magnitude agrees with the
/// published tables to 1e-14 or better, with the single documented exception.
fn reference_cases() -> Vec<(&'static str, SlaterPrimitive, SlaterPrimitive, f64, f64)> {
    vec![
        (
            "<1s(2.2)|1s(1.5)>",
            primitive(1, 0, 0, 2.2),
            primitive(1, 0, 0, 1.5),
            2.0,
            2.313_711_058_327_531_1e-1,
        ),
        (
            "<1s(5.5)|1s(1.5)>",
            primitive(1, 0, 0, 5.5),
            primitive(1, 0, 0, 1.5),
            2.0,
            5.912_593_860_893_374_1e-2,
        ),
        (
            "<1s(9.9)|1s(1.5)>",
            primitive(1, 0, 0, 9.9),
            primitive(1, 0, 0, 1.5),
            2.0,
            2.383_634_969_989_141_1e-2,
        ),
        (
            "<1s(10)|1s(10)>",
            primitive(1, 0, 0, 10.0),
            primitive(1, 0, 0, 10.0),
            1.4,
            6.679_947_376_798_662_0e-5,
        ),
        (
            "<1s(10)|2p0(2.0)>",
            primitive(1, 0, 0, 10.0),
            primitive(2, 1, 0, 2.0),
            1.4,
            1.174_137_896_866_282_9e-1,
        ),
        (
            // The case where Rico's Table I has a typo; see the module header.
            "<2p0(2.0)|2p0(2.0)>",
            primitive(2, 1, 0, 2.0),
            primitive(2, 1, 0, 2.0),
            1.4,
            1.007_403_821_474_410_9e-1,
        ),
        (
            "<2p0(0.6)|2p0(2.3)>",
            primitive(2, 1, 0, 0.6),
            primitive(2, 1, 0, 2.3),
            2.5,
            1.765_767_418_748_205_9e-2,
        ),
        (
            "<3d0(2.3)|2p0(2.3)>",
            primitive(3, 2, 0, 2.3),
            primitive(2, 1, 0, 2.3),
            2.5,
            2.252_196_665_381_083_7e-1,
        ),
        (
            "<3d1(6.5)|3d1(2.0)>",
            primitive(3, 2, 1, 6.5),
            primitive(3, 2, 1, 2.0),
            1.4,
            9.595_775_344_088_398_2e-2,
        ),
        (
            "<3d2(5.8)|3d2(4.5)>",
            primitive(3, 2, 2, 5.8),
            primitive(3, 2, 2, 4.5),
            0.2,
            8.783_587_050_564_730_6e-1,
        ),
        (
            "<4s(0.5)|4p0(0.4)>",
            primitive(4, 0, 0, 0.5),
            primitive(4, 1, 0, 0.4),
            1.4,
            1.230_350_868_942_323_1e-1,
        ),
        (
            "<4d1(1.0)|3d1(1.0)>",
            primitive(4, 2, 1, 1.0),
            primitive(3, 2, 1, 1.0),
            25.0,
            5.655_544_714_928_136_4e-6,
        ),
    ]
}

#[test]
fn overlap_matches_reference_values_in_the_lined_up_frame() {
    for (label, a, b, separation, reference) in reference_cases() {
        let value = overlap_two_centre(&a, &b, separation, AxisConvention::LinedUp);
        assert_relative(value, reference, REFERENCE_TOLERANCE, label);
    }
}

/// The same twelve in the common frame, related by `(-1)^(l_B + m)`.
///
/// Checks that the convention switch is applied consistently rather than being
/// silently ignored for some angular-momentum combinations.
#[test]
fn common_frame_differs_from_lined_up_by_the_facing_phase() {
    for (label, a, b, separation, reference) in reference_cases() {
        let value = overlap_two_centre(&a, &b, separation, AxisConvention::CommonFrame);
        let phase = if (b.l + b.m.abs()) % 2 == 0 { 1.0 } else { -1.0 };
        assert_relative(value, phase * reference, REFERENCE_TOLERANCE, label);
    }
}

/// The régime that destroys the closed Loewdin-alpha formulas.
///
/// `<3d2(5.8)|3d2(4.5)>` at R = 0.2 has `beta = (R/2)(zeta_a - zeta_b) = 0.13`,
/// where the `B_k` exponential recurrence loses most of its significance.
/// Truhlar's `dovlap.f` returns `8.783586993e-1` here against the true
/// `8.783587050e-1` — only eight correct figures. The all-positive-terms series
/// in [`super::auxiliary`] must keep full precision.
#[test]
fn near_equal_exponents_keep_full_precision() {
    let a = primitive(3, 2, 2, 5.8);
    let b = primitive(3, 2, 2, 4.5);
    let value = overlap_two_centre(&a, &b, 0.2, AxisConvention::LinedUp);
    assert_relative(
        value,
        8.783_587_050_564_730_6e-1,
        1.0e-14,
        "near-degenerate exponents",
    );
}

/// Exactly equal exponents make `beta` vanish; that must not divide by zero.
#[test]
fn identical_exponents_are_handled() {
    let a = primitive(2, 1, 0, 1.75);
    let b = primitive(2, 1, 0, 1.75);
    let lined = overlap_two_centre(&a, &b, 2.1, AxisConvention::LinedUp);
    let common = overlap_two_centre(&a, &b, 2.1, AxisConvention::CommonFrame);
    assert!(
        lined.is_finite() && common.is_finite(),
        "equal exponents must not divide by zero, got {lined} and {common}"
    );
    // Facing lobes overlap constructively; the common frame reverses one of them.
    assert!(lined > 0.0, "expected positive lined-up 2p-sigma overlap");
    assert_relative(common, -lined, 1.0e-15, "the two frames differ by a sign");
}

/// The property the whole convention module exists to guarantee.
///
/// Exchanging the two primitives *together with their centres* leaves the
/// lined-up integral unchanged (Silver and Ruedenberg Eq. (31)) and multiplies
/// the common-frame integral by `(-1)^(l_a + l_b)` — inversion through the bond
/// midpoint. Truhlar's `EHT1.0` satisfies neither, returning `(-1)^(l_A)` times
/// the lined-up value: the facing phase applied to the wrong centre.
#[test]
fn lined_up_is_symmetric_and_common_frame_carries_the_inversion_sign() {
    let separation = 1.4;
    let zeta_a = 2.7;
    let zeta_b = 1.3;
    let mut checked = 0;

    for n_a in 1..=3 {
        for l_a in 0..n_a.min(3) {
            for n_b in 1..=3 {
                for l_b in 0..n_b.min(3) {
                    for m in 0..=l_a.min(l_b) {
                        let a = primitive(n_a, l_a, m, zeta_a);
                        let b = primitive(n_b, l_b, m, zeta_b);
                        // Swapped: exponents travel with their primitives.
                        let a_swapped = primitive(n_b, l_b, m, zeta_b);
                        let b_swapped = primitive(n_a, l_a, m, zeta_a);

                        let lined = overlap_two_centre(&a, &b, separation, AxisConvention::LinedUp);
                        let lined_swapped = overlap_two_centre(
                            &a_swapped,
                            &b_swapped,
                            separation,
                            AxisConvention::LinedUp,
                        );
                        if lined.abs() < 1.0e-14 && lined_swapped.abs() < 1.0e-14 {
                            continue;
                        }
                        assert_relative(
                            lined_swapped,
                            lined,
                            1.0e-12,
                            &format!("lined-up symmetry ({n_a}{l_a}|{n_b}{l_b}) m={m}"),
                        );

                        let common =
                            overlap_two_centre(&a, &b, separation, AxisConvention::CommonFrame);
                        let common_swapped = overlap_two_centre(
                            &a_swapped,
                            &b_swapped,
                            separation,
                            AxisConvention::CommonFrame,
                        );
                        let expected_sign = if (l_a + l_b) % 2 == 0 { 1.0 } else { -1.0 };
                        assert_relative(
                            common,
                            expected_sign * common_swapped,
                            1.0e-12,
                            &format!("common-frame inversion law ({n_a}{l_a}|{n_b}{l_b}) m={m}"),
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked >= 20, "symmetry sweep covered only {checked} pairs");
}

/// Normalised primitives must overlap to exactly one with themselves.
#[test]
fn self_overlap_at_zero_separation_is_unity() {
    for (n, l, m, zeta) in [
        (1, 0, 0, 1.3),
        (2, 0, 0, 0.9),
        (2, 1, 0, 2.4),
        (3, 2, 1, 1.1),
        (4, 3, 2, 0.7),
    ] {
        let a = primitive(n, l, m, zeta);
        let value = overlap_two_centre(&a, &a, 0.0, AxisConvention::CommonFrame);
        assert_relative(value, 1.0, 1.0e-14, &format!("<{n}{l}{m}|{n}{l}{m}>"));
    }
}

/// Different angular momenta on the same centre are orthogonal.
#[test]
fn one_centre_orthogonality_holds() {
    let s = primitive(2, 0, 0, 1.4);
    let p = primitive(2, 1, 0, 1.4);
    let value = overlap_two_centre(&s, &p, 0.0, AxisConvention::CommonFrame);
    assert!(
        value.abs() < 1.0e-15,
        "s and p on one centre must be orthogonal, got {value}"
    );
}

/// Primitives with different signed `m` never overlap.
#[test]
fn magnetic_selection_rule_is_enforced() {
    let cosine = primitive(3, 2, 1, 1.5);
    let sine = primitive(3, 2, -1, 1.5);
    let other = primitive(3, 2, 2, 1.5);
    for partner in [&sine, &other] {
        let value = overlap_two_centre(&cosine, partner, 1.8, AxisConvention::CommonFrame);
        assert_eq!(value, 0.0, "different m must give exactly zero");
    }
}

/// The 1s-1s overlap has the elementary closed form
/// `S = exp(-zeta R) (1 + zeta R + (zeta R)^2 / 3)`.
///
/// Checking it across five separations pins the distance dependence, not just
/// isolated points, and covers both short range and the asymptotic tail.
#[test]
fn one_s_overlap_matches_its_closed_form() {
    let a = primitive(1, 0, 0, 1.0);
    let b = primitive(1, 0, 0, 1.0);
    for separation in [0.5, 1.4, 3.0, 8.0, 16.0] {
        let x: f64 = separation;
        let expected = (-x).exp() * (1.0 + x + x * x / 3.0);
        let value = overlap_two_centre(&a, &b, separation, AxisConvention::CommonFrame);
        assert_relative(
            value,
            expected,
            1.0e-13,
            &format!("closed-form 1s-1s overlap at R = {separation}"),
        );
    }
}

/// Overlap must fall off monotonically with separation.
#[test]
fn overlap_decays_at_long_range() {
    let a = primitive(1, 0, 0, 1.0);
    let b = primitive(1, 0, 0, 1.0);
    let mut previous = f64::INFINITY;
    for separation in [1.0, 2.0, 4.0, 8.0, 16.0] {
        let value = overlap_two_centre(&a, &b, separation, AxisConvention::CommonFrame).abs();
        assert!(
            value < previous,
            "overlap must decrease with separation, {value} at R = {separation}"
        );
        previous = value;
    }
}

/// `<1s|T|1s> = zeta^2 / 2`, exercising the kinetic reduction end to end.
///
/// The cleanest possible test of Rico's Eq. (7): it uses the shifted `n - 1`
/// overlap and the unshifted one, and the closed answer is elementary.
#[test]
fn one_centre_kinetic_energy_matches_closed_form() {
    for zeta in [0.8, 1.0, 2.5, 6.0] {
        let a = primitive(1, 0, 0, zeta);
        let value = kinetic_two_centre(&a, &a, 0.0, AxisConvention::CommonFrame);
        assert_relative(
            value,
            0.5 * zeta * zeta,
            1.0e-13,
            &format!("<1s|T|1s> at zeta = {zeta}"),
        );
    }
}

/// `<2s|T|2s> = zeta^2 / 6`, which additionally exercises the `n - 2` branch.
///
/// Integrating `|grad chi|^2 / 2` for a normalised s-type Slater function of
/// principal quantum number `n` gives
///
/// ```text
/// <T> = (1/2) [ 4 zeta^2 (n-1)^2 / (2n (2n-1)) - 2 zeta^2 (n-1) / n + zeta^2 ]
/// ```
///
/// which is `zeta^2 / 2` for `n = 1` and `zeta^2 / 6` for `n = 2`. The `n = 2`
/// value is the one with a non-vanishing `r^(n-3)` prefactor.
#[test]
fn two_s_kinetic_energy_exercises_the_double_shift() {
    for zeta in [0.9, 1.7, 3.3] {
        let a = primitive(2, 0, 0, zeta);
        let value = kinetic_two_centre(&a, &a, 0.0, AxisConvention::CommonFrame);
        assert_relative(
            value,
            zeta * zeta / 6.0,
            1.0e-13,
            &format!("<2s|T|2s> at zeta = {zeta}"),
        );
    }
}

/// `<1s|-Z/r|1s> = -Z zeta`, exercising the nuclear-attraction reduction.
#[test]
fn one_centre_nuclear_attraction_matches_closed_form() {
    for (zeta, charge) in [(1.0, 1.0), (2.5, 3.0), (0.7, 8.0)] {
        let a = primitive(1, 0, 0, zeta);
        let on_a = nuclear_attraction_on_centre_a(&a, &a, 0.0, charge, AxisConvention::CommonFrame);
        assert_relative(
            on_a,
            -charge * zeta,
            1.0e-13,
            &format!("<1s|-Z/r|1s> at zeta = {zeta}, Z = {charge}"),
        );
        // Both primitives on one centre: the two reductions describe the same
        // physical integral and must agree.
        let on_b = nuclear_attraction_on_centre_b(&a, &a, 0.0, charge, AxisConvention::CommonFrame);
        assert_relative(on_b, on_a, 1.0e-14, "centre-A and centre-B reductions agree");
    }
}

/// The kinetic-energy reduction must inherit the lined-up exchange symmetry.
///
/// The operator acts on the second primitive, so `T(a,b)` and `T(b,a)` are
/// built from different shifted overlaps; their agreeing is a genuine test of
/// the reduction rather than of an imposed symmetry.
#[test]
fn two_centre_kinetic_energy_is_symmetric_in_the_lined_up_frame() {
    let separation = 1.6;
    for (n_a, l_a, n_b, l_b, m) in [
        (1, 0, 1, 0, 0),
        (1, 0, 2, 1, 0),
        (2, 1, 2, 1, 0),
        (2, 1, 3, 2, 1),
        (3, 0, 3, 2, 0),
    ] {
        let a = primitive(n_a, l_a, m, 1.9);
        let b = primitive(n_b, l_b, m, 1.2);
        let a_swapped = primitive(n_b, l_b, m, 1.2);
        let b_swapped = primitive(n_a, l_a, m, 1.9);

        let forward = kinetic_two_centre(&a, &b, separation, AxisConvention::LinedUp);
        let reverse =
            kinetic_two_centre(&a_swapped, &b_swapped, separation, AxisConvention::LinedUp);
        assert_relative(
            reverse,
            forward,
            1.0e-11,
            &format!("kinetic symmetry ({n_a}{l_a}|{n_b}{l_b}) m={m}"),
        );
    }
}

/// Nuclear attraction likewise, with the roles of the two nuclei swapped along
/// with the primitives.
#[test]
fn two_centre_nuclear_attraction_is_symmetric_in_the_lined_up_frame() {
    let separation = 1.6;
    let charge = 6.0;
    for (n_a, l_a, n_b, l_b, m) in [(1, 0, 2, 1, 0), (2, 1, 3, 2, 1), (2, 1, 2, 1, 0)] {
        let a = primitive(n_a, l_a, m, 2.2);
        let b = primitive(n_b, l_b, m, 1.4);
        let a_swapped = primitive(n_b, l_b, m, 1.4);
        let b_swapped = primitive(n_a, l_a, m, 2.2);

        // A nucleus on centre A for <a|b> is a nucleus on centre B for <b|a>.
        let forward =
            nuclear_attraction_on_centre_a(&a, &b, separation, charge, AxisConvention::LinedUp);
        let reverse = nuclear_attraction_on_centre_b(
            &a_swapped,
            &b_swapped,
            separation,
            charge,
            AxisConvention::LinedUp,
        );
        assert_relative(
            reverse,
            forward,
            1.0e-11,
            &format!("nuclear symmetry ({n_a}{l_a}|{n_b}{l_b}) m={m}"),
        );
    }
}

/// Two-centre kinetic energy and nuclear attraction against independent
/// three-dimensional quadrature.
///
/// The one-centre tests above pin the *reductions*; this pins the reductions
/// composed with the real two-centre kernel. The reference numbers come from
/// 20-digit adaptive quadrature in spherical coordinates about centre A — a
/// completely different coordinate system and code path from the elliptic
/// construction used here — with the radial range split at the centre-B cusp
/// `r = R` and the angular range split at the forward direction, without which
/// the quadrature itself only reaches five or six digits.
///
/// Configuration: `a = 1s(1.9)` on A, `b = 2p0(1.2)` on B, `R = 1.6` bohr,
/// nuclear charge 6, lined-up frame.
#[test]
fn two_centre_operators_match_independent_quadrature() {
    let a = primitive(1, 0, 0, 1.9);
    let b = primitive(2, 1, 0, 1.2);
    let separation = 1.6;
    let charge = 6.0;
    let frame = AxisConvention::LinedUp;

    assert_relative(
        overlap_two_centre(&a, &b, separation, frame),
        5.498_279_907_125_967_5e-1,
        1.0e-14,
        "two-centre overlap vs quadrature",
    );
    assert_relative(
        kinetic_two_centre(&a, &b, separation, frame),
        4.153_462_608_981_706_2e-1,
        1.0e-14,
        "two-centre kinetic energy vs quadrature",
    );
    assert_relative(
        nuclear_attraction_on_centre_a(&a, &b, separation, charge, frame),
        -4.445_639_318_319_182_4e0,
        1.0e-14,
        "two-centre nuclear attraction on A vs quadrature",
    );
    assert_relative(
        nuclear_attraction_on_centre_b(&a, &b, separation, charge, frame),
        -2.028_056_035_528_100_7e0,
        1.0e-14,
        "two-centre nuclear attraction on B vs quadrature",
    );
}


// ---------------------------------------------------------------------------
// Rotation into an arbitrary molecular orientation
// ---------------------------------------------------------------------------

use super::harmonics::real_spherical_harmonic;
use super::rotation::{
    frame_with_third_axis, harmonic_rotation_matrix, two_centre_block, SlaterShell,
    TwoCentreOperator,
};

/// A fixed, deliberately generic rotation: yaw, pitch and roll all non-special.
fn sample_rotation() -> [[f64; 3]; 3] {
    let (a, b, c) = (0.7_f64, -1.1_f64, 0.35_f64);
    let (ca, sa) = (a.cos(), a.sin());
    let (cb, sb) = (b.cos(), b.sin());
    let (cc, sc) = (c.cos(), c.sin());
    // Rz(a) Ry(b) Rz(c), a generic Euler rotation.
    let rz1 = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]];
    let ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
    let rz2 = [[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]];
    let mut first = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            first[i][j] = (0..3).map(|k| rz1[i][k] * ry[k][j]).sum();
        }
    }
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (0..3).map(|k| first[i][k] * rz2[k][j]).sum();
        }
    }
    out
}

fn apply(q: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        q[0][0] * v[0] + q[0][1] * v[1] + q[0][2] * v[2],
        q[1][0] * v[0] + q[1][1] * v[1] + q[1][2] * v[2],
        q[2][0] * v[0] + q[2][1] * v[1] + q[2][2] * v[2],
    ]
}

/// A rotation matrix in any irreducible representation must be orthogonal.
///
/// This catches normalisation errors in the projection quadrature, which would
/// otherwise show up only as a slightly non-unitary basis transformation.
#[test]
fn harmonic_rotation_matrices_are_orthogonal() {
    let q = sample_rotation();
    for l in 0..=4 {
        let t = harmonic_rotation_matrix(l, q);
        let size = (2 * l + 1) as usize;
        for i in 0..size {
            for j in 0..size {
                let dot: f64 = (0..size).map(|k| t[i][k] * t[j][k]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1.0e-12,
                    "l={l}: (T T^T)[{i}][{j}] = {dot}, expected {expected}"
                );
            }
        }
    }
}

/// The defining property, checked pointwise against direct evaluation:
/// `Z_l^mu(Q r_hat) = sum_m T[mu][m] Z_l^m(r_hat)`.
///
/// This is the statement the whole module rests on, so it is asserted directly
/// rather than inferred from orthogonality.
#[test]
fn harmonic_rotation_reproduces_its_defining_property() {
    let q = sample_rotation();
    let directions: [[f64; 3]; 5] = [
        [0.3, -0.5, 0.81],
        [-0.9, 0.1, 0.42],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.577, 0.577, 0.577],
    ];
    for l in 0..=4 {
        let t = harmonic_rotation_matrix(l, q);
        let size = (2 * l + 1) as usize;
        for direction in directions {
            let norm =
                (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
            let unit = [
                direction[0] / norm,
                direction[1] / norm,
                direction[2] / norm,
            ];
            let rotated = apply(q, unit);
            for mu_index in 0..size {
                let mu = mu_index as i32 - l;
                let direct = real_spherical_harmonic(l, mu, rotated);
                let expanded: f64 = (0..size)
                    .map(|m_index| {
                        t[mu_index][m_index]
                            * real_spherical_harmonic(l, m_index as i32 - l, unit)
                    })
                    .sum();
                assert!(
                    (direct - expanded).abs() < 1.0e-12,
                    "l={l} mu={mu}: direct {direct:.15e} vs expanded {expanded:.15e}"
                );
            }
        }
    }
}

/// The identity rotation must give the identity matrix exactly.
#[test]
fn identity_rotation_gives_the_identity_matrix() {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for l in 0..=3 {
        let t = harmonic_rotation_matrix(l, identity);
        let size = (2 * l + 1) as usize;
        for i in 0..size {
            for j in 0..size {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (t[i][j] - expected).abs() < 1.0e-12,
                    "l={l}: T[{i}][{j}] = {}, expected {expected}",
                    t[i][j]
                );
            }
        }
    }
}

/// Two centres on the `z` axis must reproduce the diatomic-frame values
/// unchanged, with no off-diagonal mixing.
#[test]
fn block_along_the_z_axis_reproduces_the_diatomic_values() {
    let separation = 1.7;
    let a = SlaterShell {
        n: 2,
        l: 1,
        zeta: 1.9,
        position: [0.0, 0.0, 0.0],
    };
    let b = SlaterShell {
        n: 3,
        l: 2,
        zeta: 1.2,
        position: [0.0, 0.0, separation],
    };
    let block = two_centre_block(&a, &b, TwoCentreOperator::Overlap);
    for mu_index in 0..a.len() {
        for nu_index in 0..b.len() {
            let mu = mu_index as i32 - a.l;
            let nu = nu_index as i32 - b.l;
            let expected = if mu == nu {
                overlap_two_centre(
                    &primitive(a.n, a.l, mu, a.zeta),
                    &primitive(b.n, b.l, nu, b.zeta),
                    separation,
                    AxisConvention::CommonFrame,
                )
            } else {
                0.0
            };
            assert!(
                (block[mu_index][nu_index] - expected).abs() < 1.0e-12,
                "mu={mu} nu={nu}: {} vs {expected}",
                block[mu_index][nu_index]
            );
        }
    }
}

/// The `p`-`p` block must have the Slater-Koster two-centre form
///
/// ```text
/// S_uv = S_pi delta_uv + (S_sigma - S_pi) n_u n_v
/// ```
///
/// with `n` the unit vector between the centres and `S_sigma`, `S_pi` the
/// `m = 0` and `|m| = 1` diatomic values. For `l = 1` this identity *is* the
/// statement of how the rotation acts, so reproducing it exactly — against the
/// already-validated diatomic kernel, with no external reference needed — is
/// the decisive check on the rotation machinery.
#[test]
fn p_p_block_has_the_slater_koster_form() {
    let a = SlaterShell {
        n: 2,
        l: 1,
        zeta: 1.9,
        position: [0.0, 0.0, 0.0],
    };
    let b = SlaterShell {
        n: 2,
        l: 1,
        zeta: 1.2,
        position: [0.7, -0.9, 1.1],
    };
    let displacement = [
        b.position[0] - a.position[0],
        b.position[1] - a.position[1],
        b.position[2] - a.position[2],
    ];
    let separation =
        (displacement[0].powi(2) + displacement[1].powi(2) + displacement[2].powi(2)).sqrt();
    let unit = [
        displacement[0] / separation,
        displacement[1] / separation,
        displacement[2] / separation,
    ];

    let sigma = overlap_two_centre(
        &primitive(2, 1, 0, 1.9),
        &primitive(2, 1, 0, 1.2),
        separation,
        AxisConvention::CommonFrame,
    );
    let pi = overlap_two_centre(
        &primitive(2, 1, 1, 1.9),
        &primitive(2, 1, 1, 1.2),
        separation,
        AxisConvention::CommonFrame,
    );

    // Real p components are ordered m = -1, 0, +1, which is (y, z, x).
    const CARTESIAN_AXIS: [usize; 3] = [1, 2, 0];

    let block = two_centre_block(&a, &b, TwoCentreOperator::Overlap);
    for i in 0..3 {
        for j in 0..3 {
            let delta = if i == j { 1.0 } else { 0.0 };
            let expected =
                pi * delta + (sigma - pi) * unit[CARTESIAN_AXIS[i]] * unit[CARTESIAN_AXIS[j]];
            assert!(
                (block[i][j] - expected).abs() < 1.0e-12,
                "Slater-Koster p-p [{i}][{j}]: {} vs {expected}",
                block[i][j]
            );
        }
    }
}

/// Rotating the whole geometry must rotate the block: `S(U) = T_a S T_b^T`.
///
/// Checked for several `(l_a, l_b)` pairs and for all four operators, so a
/// convention slip that happened to cancel for one operator cannot hide.
#[test]
fn rotating_the_geometry_rotates_the_block() {
    let q = sample_rotation();
    let displacement = [0.6, 1.3, -0.8];
    let operators = [
        TwoCentreOperator::Overlap,
        TwoCentreOperator::Kinetic,
        TwoCentreOperator::NuclearAttractionOnA { charge: 3.0 },
        TwoCentreOperator::NuclearAttractionOnB { charge: 3.0 },
    ];

    for (n_a, l_a, n_b, l_b) in [(2, 1, 2, 1), (3, 2, 2, 1), (1, 0, 3, 2), (3, 2, 3, 2)] {
        let a = SlaterShell {
            n: n_a,
            l: l_a,
            zeta: 1.8,
            position: [0.0, 0.0, 0.0],
        };
        let b = SlaterShell {
            n: n_b,
            l: l_b,
            zeta: 1.1,
            position: displacement,
        };
        let a_rotated = SlaterShell {
            position: [0.0, 0.0, 0.0],
            ..a
        };
        let b_rotated = SlaterShell {
            position: apply(q, displacement),
            ..b
        };
        let t_a = harmonic_rotation_matrix(l_a, q);
        let t_b = harmonic_rotation_matrix(l_b, q);

        for operator in operators {
            let original = two_centre_block(&a, &b, operator);
            let rotated = two_centre_block(&a_rotated, &b_rotated, operator);
            for mu in 0..a.len() {
                for nu in 0..b.len() {
                    let mut expected = 0.0;
                    for p in 0..a.len() {
                        for r in 0..b.len() {
                            expected += t_a[mu][p] * original[p][r] * t_b[nu][r];
                        }
                    }
                    assert!(
                        (rotated[mu][nu] - expected).abs() < 1.0e-11,
                        "{operator:?} ({l_a}|{l_b}) [{mu}][{nu}]: {} vs {expected}",
                        rotated[mu][nu]
                    );
                }
            }
        }
    }
}

/// An `s`-`s` block is a single number and cannot depend on orientation.
#[test]
fn s_s_block_is_orientation_independent() {
    let separation: f64 = 1.45;
    let a = SlaterShell {
        n: 1,
        l: 0,
        zeta: 1.3,
        position: [0.0, 0.0, 0.0],
    };
    let reference = {
        let b = SlaterShell {
            n: 1,
            l: 0,
            zeta: 0.9,
            position: [0.0, 0.0, separation],
        };
        two_centre_block(&a, &b, TwoCentreOperator::Overlap)[0][0]
    };
    let directions: [[f64; 3]; 3] =
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, -0.5, 0.707_106_781]];
    for direction in directions {
        let norm = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
        let b = SlaterShell {
            n: 1,
            l: 0,
            zeta: 0.9,
            position: [
                direction[0] / norm * separation,
                direction[1] / norm * separation,
                direction[2] / norm * separation,
            ],
        };
        let value = two_centre_block(&a, &b, TwoCentreOperator::Overlap)[0][0];
        assert_relative(value, reference, 1.0e-13, "s-s orientation independence");
    }
}

/// The constructed frame must be a proper orthonormal right-handed basis whose
/// third column is the requested direction.
#[test]
fn constructed_frame_is_orthonormal_and_right_handed() {
    let directions: [[f64; 3]; 5] = [
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.3, -0.7, 0.2],
        [1.0, 1.0, 1.0],
    ];
    for direction in directions {
        let q = frame_with_third_axis(direction);
        // Columns orthonormal.
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| q[k][i] * q[k][j]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1.0e-14,
                    "frame column overlap [{i}][{j}] = {dot}"
                );
            }
        }
        // Third column is the normalised direction.
        let norm = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
        for axis in 0..3 {
            assert!(
                (q[axis][2] - direction[axis] / norm).abs() < 1.0e-14,
                "third column mismatch on axis {axis}"
            );
        }
        // Right-handed: det(Q) = +1.
        let det = q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1])
            - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0])
            + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]);
        assert!((det - 1.0).abs() < 1.0e-14, "determinant {det}, expected +1");
    }
}

// ---------------------------------------------------------------------------
// Three-centre nuclear attraction
// ---------------------------------------------------------------------------

use super::three_centre::{nuclear_attraction_three_centre, ThreeCentreGrid};

/// Grid used by the tests.
///
/// Smaller than the production default so the suite stays fast; the tolerances
/// below are set to what this resolution actually delivers, not to what the
/// default would.
fn test_grid() -> ThreeCentreGrid {
    // The production default. Tolerances below are set to what this resolution
    // measurably delivers (see `probe_three_centre_convergence`), not to a
    // hoped-for figure.
    ThreeCentreGrid {
        radial_shells: 120,
        angular_exactness: 35,
    }
}

/// Moving the third centre onto centre A must reproduce the analytic reduction.
///
/// This is the only configuration in which an exact answer exists, so it is the
/// anchor for the whole quadrature path: it exercises the grid, the partition
/// of unity, the orbital evaluation and the Coulomb singularity handling
/// against a closed-form result.
#[test]
fn third_centre_on_a_reproduces_the_analytic_reduction() {
    let separation = 1.5;
    let charge = 3.0;
    for (n_a, l_a, n_b, l_b, m) in [(1, 0, 1, 0, 0), (2, 1, 2, 1, 0), (2, 0, 2, 1, 0)] {
        let a = primitive(n_a, l_a, m, 1.6);
        let b = primitive(n_b, l_b, m, 1.1);
        let exact =
            nuclear_attraction_on_centre_a(&a, &b, separation, charge, AxisConvention::CommonFrame);
        let numerical = nuclear_attraction_three_centre(
            &a,
            [0.0, 0.0, 0.0],
            &b,
            [0.0, 0.0, separation],
            [0.0, 0.0, 0.0],
            charge,
            [3, 3, 3],
            test_grid(),
        )
        .expect("grid construction must succeed");
        assert_relative(
            numerical.value,
            exact,
            2.0e-6,
            &format!("three-centre with C on A ({n_a}{l_a}|{n_b}{l_b})"),
        );
    }
}

/// The same with the third centre on B, which exercises the other reduction.
#[test]
fn third_centre_on_b_reproduces_the_analytic_reduction() {
    let separation = 1.5;
    let charge = 2.0;
    let a = primitive(2, 1, 0, 1.6);
    let b = primitive(2, 1, 0, 1.1);
    let exact =
        nuclear_attraction_on_centre_b(&a, &b, separation, charge, AxisConvention::CommonFrame);
    let numerical = nuclear_attraction_three_centre(
        &a,
        [0.0, 0.0, 0.0],
        &b,
        [0.0, 0.0, separation],
        [0.0, 0.0, separation],
        charge,
        [3, 3, 3],
        test_grid(),
    )
    .expect("grid construction must succeed");
    assert_relative(numerical.value, exact, 2.0e-6, "three-centre with C on B");
}

/// A genuinely three-centre configuration, off the internuclear axis.
///
/// No closed form exists, so the check is convergence: the same integral on a
/// coarse and a fine grid must agree, which establishes that the quadrature has
/// converged rather than merely returned a number.
///
/// Note the integral is *positive* here. `V = -Z * integral(chi_a chi_b / r_C)`
/// and the `1s`-`2p_z` product integrates negative in the common frame, so the
/// attraction integral comes out positive. That is correct, not a sign error —
/// it is the same inversion sign documented in [`super::convention`].
#[test]
fn genuine_three_centre_is_grid_converged() {
    let a = primitive(1, 0, 0, 1.3);
    let b = primitive(2, 1, 0, 1.0);
    let position_a = [0.0, 0.0, 0.0];
    let position_b = [0.0, 0.0, 1.4];
    let position_c = [1.1, 0.0, 0.6];
    let charge = 6.0;

    let coarse = nuclear_attraction_three_centre(
        &a,
        position_a,
        &b,
        position_b,
        position_c,
        charge,
        [1, 6, 6],
        ThreeCentreGrid {
            radial_shells: 70,
            angular_exactness: 23,
        },
    )
    .expect("coarse grid");
    let fine = nuclear_attraction_three_centre(
        &a,
        position_a,
        &b,
        position_b,
        position_c,
        charge,
        [1, 6, 6],
        ThreeCentreGrid {
            radial_shells: 120,
            angular_exactness: 35,
        },
    )
    .expect("fine grid");

    assert!(
        fine.value.is_finite() && fine.value != 0.0,
        "attraction must be finite and non-zero, got {}",
        fine.value
    );
    assert_relative(
        coarse.value,
        fine.value,
        5.0e-5,
        "three-centre grid convergence",
    );
    assert!(
        fine.grid_points > coarse.grid_points,
        "the finer grid should carry more points"
    );
    assert!(
        fine.grid_build_seconds >= 0.0 && fine.accumulation_seconds >= 0.0,
        "timings must be populated"
    );
}

/// As the third centre recedes, the attraction must approach the point-charge
/// limit `-Z * S / d`, where `S` is the overlap and `d` the distance from the
/// charge distribution.
///
/// This tests the long-range behaviour, which no reduction-based check reaches,
/// and it is a genuinely independent statement about the integral.
#[test]
fn distant_third_centre_approaches_the_point_charge_limit() {
    let a = primitive(1, 0, 0, 1.4);
    let b = primitive(1, 0, 0, 1.4);
    let separation = 1.2;
    let position_a = [0.0, 0.0, 0.0];
    let position_b = [0.0, 0.0, separation];
    let charge = 1.0;

    let overlap = overlap_two_centre(&a, &b, separation, AxisConvention::CommonFrame);

    // Place the charge far away, perpendicular to the bond and through its
    // midpoint, so the distance to the centroid of the distribution is exact.
    let mut previous_error = f64::INFINITY;
    for distance in [40.0_f64, 80.0, 160.0] {
        let position_c = [distance, 0.0, separation / 2.0];
        let value = nuclear_attraction_three_centre(
            &a,
            position_a,
            &b,
            position_b,
            position_c,
            charge,
            [1, 1, 1],
            test_grid(),
        )
        .expect("grid construction must succeed")
        .value;
        let point_charge = -charge * overlap / distance;
        let error = ((value - point_charge) / point_charge).abs();
        assert!(
            error < previous_error,
            "point-charge limit should improve with distance: {error:.3e} at d = {distance}"
        );
        previous_error = error;
    }
    assert!(
        previous_error < 1.0e-3,
        "should be close to the point-charge limit at 160 bohr, relative error {previous_error:.3e}"
    );
}

/// Reports the measured accuracy of the three-centre quadrature against the
/// analytic reduction, as a function of grid size.
///
/// Ignored by default because it takes about twenty seconds. Run with
/// `cargo test --lib three_centre_convergence_table -- --ignored --nocapture`
/// to regenerate the table quoted in [`super::three_centre`].
#[test]
#[ignore]
fn three_centre_convergence_table() {
    let separation = 1.5;
    let charge = 3.0;
    println!("{:>6} {:>5} {:>9}  {:>12}  {:>12}  {:>9}", "shells","Lmax","points","1s|1s C=A","2p|2p C=B","secs");
    for (shells, exact_deg) in [(70,23),(90,29),(120,35),(160,41),(200,47)] {
        let g = ThreeCentreGrid { radial_shells: shells, angular_exactness: exact_deg };
        let (a1,b1) = (primitive(1,0,0,1.6), primitive(1,0,0,1.1));
        let e1 = nuclear_attraction_on_centre_a(&a1,&b1,separation,charge,AxisConvention::CommonFrame);
        let n1 = nuclear_attraction_three_centre(&a1,[0.0,0.0,0.0],&b1,[0.0,0.0,separation],
                    [0.0,0.0,0.0],charge,[3,3,3],g).unwrap();
        let (a2,b2) = (primitive(2,1,0,1.6), primitive(2,1,0,1.1));
        let e2 = nuclear_attraction_on_centre_b(&a2,&b2,separation,charge,AxisConvention::CommonFrame);
        let n2 = nuclear_attraction_three_centre(&a2,[0.0,0.0,0.0],&b2,[0.0,0.0,separation],
                    [0.0,0.0,separation],charge,[3,3,3],g).unwrap();
        println!("{:>6} {:>5} {:>9}  {:>12.3e}  {:>12.3e}  {:>9.2}", shells, exact_deg, n1.grid_points,
                 ((n1.value-e1)/e1).abs(), ((n2.value-e2)/e2).abs(),
                 n1.grid_build_seconds+n1.accumulation_seconds);
    }
}

// ---------------------------------------------------------------------------
// Convention bridge to nao_engine
// ---------------------------------------------------------------------------

/// This module's real harmonics must equal `nao_engine`'s, component for
/// component, once the index bijection is applied.
///
/// [`super::gaunt`] delegates to `nao_engine`'s Gaunt table, which is only
/// legitimate if the two modules mean the same function by `Z_l^m`. Given how
/// much of this module documents convention traps, that is checked rather than
/// assumed.
#[test]
fn harmonics_agree_with_the_nao_engine_convention() {
    use crate::integrals::nao_engine::conventions::spherical_component_index;
    use crate::integrals::nao_engine::solid_harmonics;

    let directions: [[f64; 3]; 4] = [
        [0.3, -0.5, 0.81],
        [0.9, 0.2, -0.35],
        [0.0, 0.0, 1.0],
        [0.6, -0.6, 0.52],
    ];
    for l in 0..=4usize {
        for m in -(l as i32)..=(l as i32) {
            let component = spherical_component_index(l, m as isize);
            for direction in directions {
                let norm = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2))
                    .sqrt();
                let unit = [
                    direction[0] / norm,
                    direction[1] / norm,
                    direction[2] / norm,
                ];
                let mine = real_spherical_harmonic(l as i32, m, unit);
                // nao_engine stores r^l Y_lm; on the unit sphere the two coincide.
                let theirs = solid_harmonics::component(l, component).value(unit);
                assert!(
                    (mine - theirs).abs() < 1.0e-14,
                    "l={l} m={m}: {mine:.17e} vs nao_engine {theirs:.17e}"
                );
            }
        }
    }
}

/// The delegated Gaunt coefficients must match an independent quadrature
/// written purely in this module's own harmonics.
///
/// This is the test that licenses [`super::gaunt`] to reuse `nao_engine`'s
/// table: the two share no code, so agreement pins the index bijection and the
/// phase convention together.
#[test]
fn delegated_gaunt_coefficients_match_independent_quadrature() {
    use super::gaunt::{real_gaunt, real_gaunt_by_quadrature};

    let mut checked = 0;
    for l1 in 0..=2i32 {
        for l2 in 0..=2i32 {
            for big_l in 0..=4i32 {
                for m1 in -l1..=l1 {
                    for m2 in -l2..=l2 {
                        for big_m in -big_l..=big_l {
                            let delegated = real_gaunt(l1, m1, l2, m2, big_l, big_m);
                            let quadrature =
                                real_gaunt_by_quadrature(l1, m1, l2, m2, big_l, big_m);
                            assert!(
                                (delegated - quadrature).abs() < 1.0e-12,
                                "G({l1}{m1};{l2}{m2};{big_l}{big_m}): \
                                 delegated {delegated:.17e} vs quadrature {quadrature:.17e}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 2000, "only {checked} couplings checked");
}

// ---------------------------------------------------------------------------
// Multipole integrals
// ---------------------------------------------------------------------------

use super::multipole::{
    dipole_block, dipole_on_centre_a, second_moments_on_centre_a,
    solid_harmonic_multipole_on_centre_a,
};

/// Numerical oracle: integrates `f(r) * chi_a(r - A) * chi_b(r - B)` on the
/// same atom-centred grid the three-centre routine uses.
///
/// Shares no code with the Gaunt reduction, so agreement pins the reduction,
/// the harmonic conventions and the normalisations together.
fn grid_integral<F: Fn([f64; 3]) -> f64>(
    a: &SlaterPrimitive,
    position_a: [f64; 3],
    b: &SlaterPrimitive,
    position_b: [f64; 3],
    operator: F,
) -> f64 {
    use crate::integrals::nao_engine::grid::molecular_grid::{NaoGrid, NaoGridOptions};
    use super::harmonics::evaluate_primitive;

    let options = NaoGridOptions {
        radial_shells: 140,
        angular_exactness: 35,
        ..NaoGridOptions::default()
    }
    .covering([40.0 / a.zeta.min(b.zeta)]);
    let grid = NaoGrid::build(&[position_a, position_b], &[3, 3], &options)
        .expect("oracle grid must build");

    let mut total = 0.0;
    for (point, &weight) in grid.points().iter().zip(grid.weights().iter()) {
        if weight == 0.0 {
            continue;
        }
        let offset_a = [
            point[0] - position_a[0],
            point[1] - position_a[1],
            point[2] - position_a[2],
        ];
        let value_a = evaluate_primitive(a, offset_a);
        if value_a == 0.0 {
            continue;
        }
        let offset_b = [
            point[0] - position_b[0],
            point[1] - position_b[1],
            point[2] - position_b[2],
        ];
        total += weight * operator(*point) * value_a * evaluate_primitive(b, offset_b);
    }
    total
}

/// `<1s(zeta)| z |2p_0(zeta)>` on one centre is exactly `1 / zeta`.
///
/// Derivation: `z = sqrt(4 pi / 3) r Z_1^0`, the angular factor collapses to
/// `1 / sqrt(3)` by orthonormality, and the radial integral is
/// `4! / (2 zeta)^5` against `N_1(zeta) N_2(zeta)`. Everything cancels.
#[test]
fn one_centre_dipole_matches_its_closed_form() {
    for zeta in [0.7, 1.0, 2.3, 5.5] {
        let s = primitive(1, 0, 0, zeta);
        let p = primitive(2, 1, 0, zeta);
        let dipole = dipole_on_centre_a(&s, &p, 0.0, AxisConvention::CommonFrame);
        assert_relative(
            dipole[2],
            1.0 / zeta,
            1.0e-13,
            &format!("<1s|z|2p0> at zeta = {zeta}"),
        );
        // x and y are forbidden by the magnetic selection rule.
        assert!(dipole[0].abs() < 1.0e-15 && dipole[1].abs() < 1.0e-15);
    }
}

/// A one-centre diagonal dipole vanishes by parity.
///
/// `<Z_l^m| r Z_1^M |Z_l^m>` has `l + 1 + l` odd, so every Gaunt coefficient in
/// the reduction is zero. This checks the parity screen is actually applied.
#[test]
fn one_centre_diagonal_dipole_vanishes_by_parity() {
    for (n, l, m) in [(1, 0, 0), (2, 1, 0), (2, 1, 1), (3, 2, -2), (3, 2, 1)] {
        let a = primitive(n, l, m, 1.4);
        let dipole = dipole_on_centre_a(&a, &a, 0.0, AxisConvention::CommonFrame);
        for (axis, value) in dipole.iter().enumerate() {
            assert!(
                value.abs() < 1.0e-14,
                "diagonal dipole axis {axis} of ({n}{l}{m}) = {value}, expected 0"
            );
        }
    }
}

/// Two-centre dipole against the numerical grid oracle.
#[test]
fn two_centre_dipole_matches_the_grid_oracle() {
    let separation = 1.6;
    let position_a = [0.0, 0.0, 0.0];
    let position_b = [0.0, 0.0, separation];
    for (n_a, l_a, n_b, l_b, m) in [(1, 0, 1, 0, 0), (1, 0, 2, 1, 0), (2, 1, 2, 1, 0), (2, 1, 2, 1, 1)] {
        let a = primitive(n_a, l_a, m, 1.7);
        let b = primitive(n_b, l_b, m, 1.1);
        let analytic = dipole_on_centre_a(&a, &b, separation, AxisConvention::CommonFrame);
        // The diatomic frame here IS the global frame: A at the origin, B on +z.
        let numerical = grid_integral(&a, position_a, &b, position_b, |r| r[2]);
        assert_relative(
            analytic[2],
            numerical,
            5.0e-8,
            &format!("<{n_a}{l_a}|z|{n_b}{l_b}> m={m} vs grid"),
        );
    }
}

/// Second moments against the grid oracle, including the trace identity.
#[test]
fn second_moments_match_the_grid_oracle() {
    let separation = 1.5;
    let position_a = [0.0, 0.0, 0.0];
    let position_b = [0.0, 0.0, separation];
    let a = primitive(2, 1, 0, 1.5);
    let b = primitive(2, 1, 0, 1.2);
    let moments = second_moments_on_centre_a(&a, &b, separation, AxisConvention::CommonFrame);

    let zz = grid_integral(&a, position_a, &b, position_b, |r| r[2] * r[2]);
    let xx = grid_integral(&a, position_a, &b, position_b, |r| r[0] * r[0]);
    let yy = grid_integral(&a, position_a, &b, position_b, |r| r[1] * r[1]);
    assert_relative(moments[0], xx, 5.0e-7, "xx vs grid");
    assert_relative(moments[1], yy, 5.0e-7, "yy vs grid");
    assert_relative(moments[2], zz, 5.0e-7, "zz vs grid");
    // x and y are equivalent for a sigma pair about the z axis.
    assert_relative(moments[0], moments[1], 1.0e-12, "xx equals yy for a sigma pair");
    // Off-diagonal moments vanish for this symmetry.
    for (index, label) in [(3, "xy"), (4, "xz"), (5, "yz")] {
        assert!(
            moments[index].abs() < 1.0e-13,
            "{label} should vanish for a sigma pair, got {}",
            moments[index]
        );
    }
}

/// Shifting the multipole origin must shift the dipole by `(O1 - O2) * S`.
///
/// This is an exact algebraic identity, so it holds to round-off and pins the
/// origin handling independently of the kernel.
#[test]
fn dipole_origin_shift_is_exact() {
    let a = SlaterShell { n: 2, l: 1, zeta: 1.6, position: [0.2, -0.3, 0.1] };
    let b = SlaterShell { n: 3, l: 2, zeta: 1.1, position: [0.9, 0.7, -1.2] };
    let overlap = two_centre_block(&a, &b, TwoCentreOperator::Overlap);

    let first = [0.0, 0.0, 0.0];
    let second = [-0.4, 1.3, 0.8];
    let block_first = dipole_block(&a, &b, first);
    let block_second = dipole_block(&a, &b, second);

    for mu in 0..a.len() {
        for nu in 0..b.len() {
            for axis in 0..3 {
                let expected =
                    block_first[mu][nu][axis] + (first[axis] - second[axis]) * overlap[mu][nu];
                assert!(
                    (block_second[mu][nu][axis] - expected).abs() < 1.0e-12,
                    "origin shift [{mu}][{nu}][{axis}]: {} vs {expected}",
                    block_second[mu][nu][axis]
                );
            }
        }
    }
}

/// Rotating the geometry must rotate both the orbital indices and the Cartesian
/// operator index: `D(U) = T_a D T_b^T` contracted with `U` on the operator.
///
/// This is the multipole analogue of `rotating_the_geometry_rotates_the_block`,
/// and it is the test that catches an operator index rotated with the wrong
/// matrix or left unrotated.
#[test]
fn rotating_the_geometry_rotates_the_dipole_block() {
    let q = sample_rotation();
    let displacement = [0.6, 1.3, -0.8];
    for (n_a, l_a, n_b, l_b) in [(2, 1, 2, 1), (1, 0, 2, 1), (3, 2, 2, 1)] {
        let a = SlaterShell { n: n_a, l: l_a, zeta: 1.8, position: [0.0, 0.0, 0.0] };
        let b = SlaterShell { n: n_b, l: l_b, zeta: 1.1, position: displacement };
        let b_rotated = SlaterShell { position: apply(q, displacement), ..b };
        let t_a = harmonic_rotation_matrix(l_a, q);
        let t_b = harmonic_rotation_matrix(l_b, q);

        // Origin at centre A in both cases, so no shift term interferes.
        let original = dipole_block(&a, &b, [0.0, 0.0, 0.0]);
        let rotated = dipole_block(&a, &b_rotated, [0.0, 0.0, 0.0]);

        for mu in 0..a.len() {
            for nu in 0..b.len() {
                for axis in 0..3 {
                    let mut expected = 0.0;
                    for p in 0..a.len() {
                        for r in 0..b.len() {
                            for beta in 0..3 {
                                expected += t_a[mu][p]
                                    * t_b[nu][r]
                                    * q[axis][beta]
                                    * original[p][r][beta];
                            }
                        }
                    }
                    assert!(
                        (rotated[mu][nu][axis] - expected).abs() < 1.0e-11,
                        "dipole covariance ({l_a}|{l_b}) [{mu}][{nu}][{axis}]: {} vs {expected}",
                        rotated[mu][nu][axis]
                    );
                }
            }
        }
    }
}

/// A general solid-harmonic multipole must reject a non-polynomial request.
#[test]
#[should_panic(expected = "not a Cartesian polynomial")]
fn odd_radial_power_is_rejected() {
    let a = primitive(2, 1, 0, 1.0);
    let b = primitive(2, 1, 0, 1.0);
    // p = 1 with L = 2 violates p >= L.
    solid_harmonic_multipole_on_centre_a(&a, &b, 1.0, 1, 2, 0, AxisConvention::CommonFrame);
}


// ---------------------------------------------------------------------------
// Analytic radial derivatives
// ---------------------------------------------------------------------------

use super::overlap::overlap_two_centre_derivative;

/// Central finite difference of a function of the separation.
fn finite_difference<F: Fn(f64) -> f64>(f: F, at: f64, step: f64) -> f64 {
    (f(at + step) - f(at - step)) / (2.0 * step)
}

/// `dS/dR` against central finite differences of `S` itself.
///
/// A derivative has an unambiguous oracle, so this is checked across a sweep of
/// quantum numbers, exponents and separations rather than at a single point.
#[test]
fn overlap_radial_derivative_matches_finite_differences() {
    let step = 1.0e-5;
    for (n_a, l_a, n_b, l_b, m) in [
        (1, 0, 1, 0, 0),
        (1, 0, 2, 1, 0),
        (2, 1, 2, 1, 0),
        (2, 1, 2, 1, 1),
        (3, 2, 2, 1, 0),
        (3, 2, 3, 2, 1),
        (3, 2, 3, 2, 2),
        (4, 0, 4, 1, 0),
    ] {
        for separation in [0.8, 1.5, 3.0, 6.0] {
            for (zeta_a, zeta_b) in [(1.7, 1.1), (2.4, 2.4), (0.9, 3.8)] {
                let a = primitive(n_a, l_a, m, zeta_a);
                let b = primitive(n_b, l_b, m, zeta_b);
                let analytic =
                    overlap_two_centre_derivative(&a, &b, separation, AxisConvention::CommonFrame);
                let numerical = finite_difference(
                    |r| overlap_two_centre(&a, &b, r, AxisConvention::CommonFrame),
                    separation,
                    step,
                );
                let scale = numerical.abs().max(1.0e-10);
                assert!(
                    (analytic - numerical).abs() / scale < 1.0e-7,
                    "dS/dR ({n_a}{l_a}|{n_b}{l_b}) m={m} R={separation} \
                     zeta=({zeta_a},{zeta_b}): analytic {analytic:.12e} vs FD {numerical:.12e}"
                );
            }
        }
    }
}

/// The 1s-1s overlap derivative has a closed form.
///
/// Differentiating `S = exp(-x)(1 + x + x^2/3)` with `x = zeta R`:
///
/// ```text
/// dS/dx = -exp(-x)(1 + x + x^2/3) + exp(-x)(1 + 2x/3)
///       = -(exp(-x)/3) x (1 + x)
/// dS/dR = zeta dS/dx
/// ```
#[test]
fn one_s_overlap_derivative_matches_its_closed_form() {
    for zeta in [0.8_f64, 1.0, 2.2] {
        let a = primitive(1, 0, 0, zeta);
        let b = primitive(1, 0, 0, zeta);
        for separation in [0.5_f64, 1.4, 3.0, 7.0] {
            let x = zeta * separation;
            let expected = -zeta * (-x).exp() * x * (1.0 + x) / 3.0;
            let analytic =
                overlap_two_centre_derivative(&a, &b, separation, AxisConvention::CommonFrame);
            assert_relative(
                analytic,
                expected,
                1.0e-12,
                &format!("closed-form dS/dR at zeta={zeta}, R={separation}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Invariant channel expansion and Cartesian block gradients
// ---------------------------------------------------------------------------

use super::block_gradient::{
    channel_angular_momenta, two_centre_block_from_channels, two_centre_block_gradient,
};

/// The invariant expansion must reproduce the rotated block exactly.
///
/// Checked before anything is differentiated through it: if the closed-form
/// Slater-Koster reconstruction disagrees with the frame-rotation construction,
/// the gradient built on it is meaningless no matter how well it matches finite
/// differences of itself.
#[test]
fn channel_expansion_reproduces_the_rotated_block() {
    let displacement = [0.7, -0.9, 1.1];
    let operators = [
        TwoCentreOperator::Overlap,
        TwoCentreOperator::Kinetic,
        TwoCentreOperator::NuclearAttractionOnA { charge: 4.0 },
        TwoCentreOperator::NuclearAttractionOnB { charge: 4.0 },
    ];
    for (n_a, l_a, n_b, l_b) in [
        (1, 0, 1, 0),
        (1, 0, 2, 1),
        (2, 1, 2, 1),
        (3, 2, 2, 1),
        (3, 2, 3, 2),
        (2, 1, 3, 2),
    ] {
        let a = SlaterShell { n: n_a, l: l_a, zeta: 1.8, position: [0.0, 0.0, 0.0] };
        let b = SlaterShell { n: n_b, l: l_b, zeta: 1.1, position: displacement };
        // The channel count must equal the number of sigma/pi/delta values.
        assert_eq!(
            channel_angular_momenta(l_a, l_b).len(),
            (l_a.min(l_b) + 1) as usize,
            "channel count for ({l_a}|{l_b})"
        );
        for operator in operators {
            let rotated = two_centre_block(&a, &b, operator);
            let expanded = two_centre_block_from_channels(&a, &b, operator);
            for mu in 0..a.len() {
                for nu in 0..b.len() {
                    assert!(
                        (rotated[mu][nu] - expanded[mu][nu]).abs() < 1.0e-11,
                        "{operator:?} ({l_a}|{l_b}) [{mu}][{nu}]: rotation {} vs channels {}",
                        rotated[mu][nu],
                        expanded[mu][nu]
                    );
                }
            }
        }
    }
}

/// Analytic Cartesian block gradient against central finite differences.
///
/// The finite difference moves centre B along each axis and re-evaluates the
/// *rotated* block, so the oracle shares no code with the channel expansion the
/// gradient is built from.
#[test]
fn block_gradient_matches_finite_differences() {
    let step = 1.0e-5;
    let displacement = [0.7, -0.9, 1.1];
    let operators = [
        TwoCentreOperator::Overlap,
        TwoCentreOperator::Kinetic,
        TwoCentreOperator::NuclearAttractionOnA { charge: 4.0 },
        TwoCentreOperator::NuclearAttractionOnB { charge: 4.0 },
    ];
    for (n_a, l_a, n_b, l_b) in [
        (1, 0, 1, 0),
        (1, 0, 2, 1),
        (2, 1, 2, 1),
        (3, 2, 2, 1),
        (3, 2, 3, 2),
    ] {
        let a = SlaterShell { n: n_a, l: l_a, zeta: 1.8, position: [0.0, 0.0, 0.0] };
        let b = SlaterShell { n: n_b, l: l_b, zeta: 1.1, position: displacement };
        for operator in operators {
            let analytic = two_centre_block_gradient(&a, &b, operator);
            for axis in 0..3 {
                let mut shifted_up = b;
                let mut shifted_down = b;
                shifted_up.position[axis] += step;
                shifted_down.position[axis] -= step;
                let up = two_centre_block(&a, &shifted_up, operator);
                let down = two_centre_block(&a, &shifted_down, operator);
                for mu in 0..a.len() {
                    for nu in 0..b.len() {
                        let numerical = (up[mu][nu] - down[mu][nu]) / (2.0 * step);
                        let scale = numerical.abs().max(1.0e-8);
                        assert!(
                            (analytic[axis][mu][nu] - numerical).abs() / scale < 1.0e-6,
                            "{operator:?} ({l_a}|{l_b}) axis {axis} [{mu}][{nu}]: \
                             analytic {:.12e} vs FD {numerical:.12e}",
                            analytic[axis][mu][nu]
                        );
                    }
                }
            }
        }
    }
}

/// The block depends only on `B - A`, so the two centre gradients must cancel.
///
/// This is the translational-invariance / zero-net-force condition, and it is
/// exact by construction here rather than an accident of cancellation.
#[test]
fn block_gradient_is_translationally_invariant() {
    let step = 1.0e-5;
    let a = SlaterShell { n: 2, l: 1, zeta: 1.7, position: [0.3, -0.2, 0.4] };
    let b = SlaterShell { n: 3, l: 2, zeta: 1.2, position: [1.0, 0.8, -0.6] };
    let analytic = two_centre_block_gradient(&a, &b, TwoCentreOperator::Overlap);

    for axis in 0..3 {
        // Move centre A instead of B; the derivative must be the exact negative.
        let mut up = a;
        let mut down = a;
        up.position[axis] += step;
        down.position[axis] -= step;
        let block_up = two_centre_block(&up, &b, TwoCentreOperator::Overlap);
        let block_down = two_centre_block(&down, &b, TwoCentreOperator::Overlap);
        for mu in 0..a.len() {
            for nu in 0..b.len() {
                let numerical = (block_up[mu][nu] - block_down[mu][nu]) / (2.0 * step);
                let scale = numerical.abs().max(1.0e-8);
                assert!(
                    (numerical + analytic[axis][mu][nu]).abs() / scale < 1.0e-6,
                    "zero net force axis {axis} [{mu}][{nu}]: dA {numerical:.12e} \
                     vs -dB {:.12e}",
                    -analytic[axis][mu][nu]
                );
            }
        }
    }
}

/// Analytic dipole-block gradient against central finite differences of
/// [`super::multipole::dipole_block`].
///
/// The oracle is the existing dipole block, which is built by a completely
/// different route — three-index frame rotation rather than a Gaunt-weighted
/// sum of overlap blocks — so agreement validates both constructions at once.
#[test]
fn dipole_block_gradient_matches_finite_differences() {
    use super::block_gradient::dipole_block_gradient;

    let step = 1.0e-5;
    let displacement = [0.7, -0.9, 1.1];
    for (n_a, l_a, n_b, l_b) in [(1, 0, 1, 0), (2, 1, 1, 0), (2, 1, 2, 1), (3, 2, 2, 1)] {
        for origin in [[0.0, 0.0, 0.0], [-0.4, 1.3, 0.8]] {
            let a = SlaterShell { n: n_a, l: l_a, zeta: 1.8, position: [0.1, -0.2, 0.3] };
            let b = SlaterShell {
                n: n_b,
                l: l_b,
                zeta: 1.1,
                position: [
                    a.position[0] + displacement[0],
                    a.position[1] + displacement[1],
                    a.position[2] + displacement[2],
                ],
            };
            let analytic = dipole_block_gradient(&a, &b, origin);
            for axis in 0..3 {
                let mut up = b;
                let mut down = b;
                up.position[axis] += step;
                down.position[axis] -= step;
                let block_up = dipole_block(&a, &up, origin);
                let block_down = dipole_block(&a, &down, origin);
                for mu in 0..a.len() {
                    for nu in 0..b.len() {
                        for component in 0..3 {
                            let numerical = (block_up[mu][nu][component]
                                - block_down[mu][nu][component])
                                / (2.0 * step);
                            let scale = numerical.abs().max(1.0e-7);
                            assert!(
                                (analytic[axis][mu][nu][component] - numerical).abs() / scale
                                    < 1.0e-5,
                                "dipole gradient ({l_a}|{l_b}) axis {axis} [{mu}][{nu}][{component}]: \
                                 analytic {:.12e} vs FD {numerical:.12e}",
                                analytic[axis][mu][nu][component]
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The radial derivatives of the operator reductions against finite differences.
///
/// `dT/dR`, `dV_A/dR` and `dV_B/dR` all reuse the overlap derivative through
/// separation-independent coefficients, so this confirms the coefficients were
/// carried across unchanged.
#[test]
fn operator_radial_derivatives_match_finite_differences() {
    use super::kinetic::kinetic_two_centre_derivative;
    use super::multipole::dipole_on_centre_a_derivative;
    use super::nuclear::{
        nuclear_attraction_on_centre_a_derivative, nuclear_attraction_on_centre_b_derivative,
    };

    let step = 1.0e-5;
    let frame = AxisConvention::CommonFrame;
    let charge = 5.0;
    for (n_a, l_a, n_b, l_b, m) in [
        (1, 0, 1, 0, 0),
        (1, 0, 2, 1, 0),
        (2, 1, 2, 1, 0),
        (2, 1, 2, 1, 1),
        (3, 2, 3, 2, 1),
        (3, 0, 2, 1, 0),
    ] {
        for separation in [1.0, 2.2, 4.5] {
            let a = primitive(n_a, l_a, m, 1.9);
            let b = primitive(n_b, l_b, m, 1.2);

            let checks: [(&str, f64, Box<dyn Fn(f64) -> f64>); 4] = [
                (
                    "kinetic",
                    kinetic_two_centre_derivative(&a, &b, separation, frame),
                    Box::new(|r| kinetic_two_centre(&a, &b, r, frame)),
                ),
                (
                    "nuclear on A",
                    nuclear_attraction_on_centre_a_derivative(&a, &b, separation, charge, frame),
                    Box::new(|r| nuclear_attraction_on_centre_a(&a, &b, r, charge, frame)),
                ),
                (
                    "nuclear on B",
                    nuclear_attraction_on_centre_b_derivative(&a, &b, separation, charge, frame),
                    Box::new(|r| nuclear_attraction_on_centre_b(&a, &b, r, charge, frame)),
                ),
                (
                    "dipole z",
                    dipole_on_centre_a_derivative(&a, &b, separation, frame)[2],
                    Box::new(|r| dipole_on_centre_a(&a, &b, r, frame)[2]),
                ),
            ];

            for (label, analytic, value) in checks {
                let numerical = finite_difference(value, separation, step);
                let scale = numerical.abs().max(1.0e-9);
                assert!(
                    (analytic - numerical).abs() / scale < 1.0e-6,
                    "{label} d/dR ({n_a}{l_a}|{n_b}{l_b}) m={m} R={separation}: \
                     analytic {analytic:.12e} vs FD {numerical:.12e}"
                );
            }
        }
    }
}
