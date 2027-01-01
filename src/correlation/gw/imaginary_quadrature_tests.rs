//! The quadrature, on integrals whose value is known exactly.

use super::imaginary_quadrature::{ImaginaryQuadrature, ImaginaryQuadratureOptions};

/// The integrand the contour-deformation self-energy actually has.
///
/// `integral_0^inf dw  D/(D^2 + w^2) = pi/2` for any positive `D`. This is not
/// a generic smoke test: it is the exact shape of every term in the
/// imaginary-axis part of `Sig_c`, so a quadrature that gets it right is
/// integrating the real thing correctly, and the `D`-independence of the
/// answer is what makes the test sharp across the range of gaps a real system
/// has.
#[test]
fn the_lorentzian_integrates_to_half_pi_for_every_gap() {
    let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions::default()).unwrap();
    for gap in [0.05, 0.2, 1.0, 3.0, 20.0] {
        let value = quadrature.integrate(|frequency| gap / (gap * gap + frequency * frequency));
        assert!(
            (value - std::f64::consts::FRAC_PI_2).abs() < 1.0e-6,
            "gap {gap}: got {value}, expected pi/2"
        );
    }
}

/// Convergence with the number of points, which is what justifies the default.
#[test]
fn the_rule_converges_as_points_are_added() {
    let exact = std::f64::consts::FRAC_PI_2;
    let error = |points: usize| {
        let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions {
            points,
            scale: 1.0,
        })
        .unwrap();
        (quadrature.integrate(|frequency| 1.0 / (1.0 + frequency * frequency)) - exact).abs()
    };
    let coarse = error(8);
    let fine = error(48);
    assert!(
        fine < coarse,
        "adding points made it worse: {coarse:.3e} then {fine:.3e}"
    );
    assert!(
        fine < 1.0e-9,
        "the default rule should be essentially exact on its own integrand, got {fine:.3e}"
    );
}

/// A second exactly-known integral with a different decay.
#[test]
fn a_squared_lorentzian_also_comes_out_right() {
    // integral_0^inf dw 1/(1+w^2)^2 = pi/4
    let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions::default()).unwrap();
    let value = quadrature.integrate(|frequency| {
        let denominator = 1.0 + frequency * frequency;
        1.0 / (denominator * denominator)
    });
    assert!(
        (value - std::f64::consts::FRAC_PI_4).abs() < 1.0e-8,
        "got {value}, expected pi/4"
    );
}

/// The scale moves the points but must not move the answer.
#[test]
fn the_clustering_scale_does_not_change_a_converged_integral() {
    let exact = std::f64::consts::FRAC_PI_2;
    for scale in [0.1, 1.0, 10.0] {
        let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions {
            points: 64,
            scale,
        })
        .unwrap();
        let value = quadrature.integrate(|frequency| 1.0 / (1.0 + frequency * frequency));
        assert!(
            (value - exact).abs() < 1.0e-6,
            "scale {scale}: got {value}, expected {exact}"
        );
    }
}

#[test]
fn a_degenerate_rule_is_refused() {
    for options in [
        ImaginaryQuadratureOptions {
            points: 0,
            scale: 1.0,
        },
        ImaginaryQuadratureOptions {
            points: 8,
            scale: 0.0,
        },
    ] {
        assert!(ImaginaryQuadrature::new(&options).is_err());
    }
}
