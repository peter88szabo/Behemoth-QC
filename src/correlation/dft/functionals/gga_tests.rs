//! Regression tests for generalized-gradient functional values and derivatives.

use super::{GgaFunctional, GgaOutput, Pbe, PbeCorrelation, PbeExchange};

/// Relative comparison with an absolute floor appropriate to unit-scale tests.
fn assert_close(got: f64, expected: f64, tolerance: f64, label: &str) {
    let scale = got.abs().max(expected.abs()).max(1.0);
    assert!(
        (got - expected).abs() <= tolerance * scale,
        "{label}: got {got:.16e}, expected {expected:.16e}"
    );
}

/// Spin-polarized (rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb) points
/// spanning low, moderate, and high density and gradient, including a fully
/// closed-shell point and a strongly polarized point.
fn spin_resolved_points() -> Vec<(f64, f64, f64, f64, f64)> {
    vec![
        (0.05, 0.05, 0.01, 0.01, 0.01),
        (0.5, 0.3, 0.2, 0.05, 0.15),
        (1.0, 1.0, 0.3, 0.3, 0.3),
        (2.0, 0.1, 1.5, 0.2, 0.05),
        (1.0e-3, 1.0e-3, 1.0e-5, 1.0e-5, 1.0e-5),
        (3.0, 2.0, 5.0, 1.0, 4.0),
    ]
}

/// Checks every analytic derivative of a spin-resolved GGA evaluation against
/// central finite differences of the energy density itself.
///
/// The displacement is scaled to each variable's own magnitude. A fixed
/// absolute step is wrong here because the gradient invariants span many
/// orders of magnitude across the test points: at sigma = 1e-5 an absolute
/// step of 1e-6 is a ten percent perturbation, whose truncation error swamps
/// the derivative being checked. A relative step keeps the central-difference
/// truncation error near its second-order floor at every point.
fn check_gradient_by_finite_difference<F: GgaFunctional>(functional: &F) {
    const RELATIVE_STEP: f64 = 1.0e-4;
    const ABSOLUTE_FLOOR: f64 = 1.0e-12;
    let displacement = |value: f64| (RELATIVE_STEP * value.abs()).max(ABSOLUTE_FLOOR);

    for (rho_a, rho_b, saa, sab, sbb) in spin_resolved_points() {
        let analytic = functional.evaluate(rho_a, rho_b, saa, sab, sbb);

        let energy_at = |ra: f64, rb: f64, aa: f64, ab: f64, bb: f64| -> f64 {
            functional.evaluate(ra, rb, aa, ab, bb).energy_density
        };

        let step_rho_a = displacement(rho_a);
        let numerical_alpha = (energy_at(rho_a + step_rho_a, rho_b, saa, sab, sbb)
            - energy_at(rho_a - step_rho_a, rho_b, saa, sab, sbb))
            / (2.0 * step_rho_a);
        let step_rho_b = displacement(rho_b);
        let numerical_beta = (energy_at(rho_a, rho_b + step_rho_b, saa, sab, sbb)
            - energy_at(rho_a, rho_b - step_rho_b, saa, sab, sbb))
            / (2.0 * step_rho_b);
        let step_saa = displacement(saa);
        let numerical_saa = (energy_at(rho_a, rho_b, saa + step_saa, sab, sbb)
            - energy_at(rho_a, rho_b, saa - step_saa, sab, sbb))
            / (2.0 * step_saa);
        let step_sab = displacement(sab);
        let numerical_sab = (energy_at(rho_a, rho_b, saa, sab + step_sab, sbb)
            - energy_at(rho_a, rho_b, saa, sab - step_sab, sbb))
            / (2.0 * step_sab);
        let step_sbb = displacement(sbb);
        let numerical_sbb = (energy_at(rho_a, rho_b, saa, sab, sbb + step_sbb)
            - energy_at(rho_a, rho_b, saa, sab, sbb - step_sbb))
            / (2.0 * step_sbb);

        let point_label = format!(
            "{}: rho_a={rho_a}, rho_b={rho_b}, saa={saa}, sab={sab}, sbb={sbb}",
            functional.name()
        );
        assert_close(
            analytic.potential_alpha,
            numerical_alpha,
            1.0e-7,
            &point_label,
        );
        assert_close(
            analytic.potential_beta,
            numerical_beta,
            1.0e-7,
            &point_label,
        );
        assert_close(
            analytic.potential_sigma_aa,
            numerical_saa,
            1.0e-7,
            &point_label,
        );
        assert_close(
            analytic.potential_sigma_ab,
            numerical_sab,
            1.0e-7,
            &point_label,
        );
        assert_close(
            analytic.potential_sigma_bb,
            numerical_sbb,
            1.0e-7,
            &point_label,
        );
    }
}

#[test]
fn pbe_exchange_potentials_match_finite_differences() {
    check_gradient_by_finite_difference(&PbeExchange);
}

#[test]
fn pbe_correlation_potentials_match_finite_differences() {
    check_gradient_by_finite_difference(&PbeCorrelation);
}

#[test]
fn pbe_exchange_restricted_matches_spin_resolved_split() {
    for (density, sigma_total) in [
        (0.1, 0.0),
        (0.1, 0.05),
        (1.0, 0.3),
        (2.5, 4.0),
        (1.0e-4, 1.0e-6),
        (5.0, 100.0),
    ] {
        let restricted = PbeExchange.evaluate_restricted(density, sigma_total);
        let spin_resolved = PbeExchange.evaluate(
            0.5 * density,
            0.5 * density,
            0.25 * sigma_total,
            0.25 * sigma_total,
            0.25 * sigma_total,
        );
        assert_close(
            restricted.energy_density,
            spin_resolved.energy_density,
            1.0e-14,
            "PBE_X restricted",
        );
        assert_close(
            restricted.potential_alpha,
            spin_resolved.potential_alpha,
            1.0e-14,
            "PBE_X restricted valpha",
        );
        assert_close(
            restricted.restricted_sigma_potential(),
            spin_resolved.restricted_sigma_potential(),
            1.0e-14,
            "PBE_X restricted vsigma",
        );
    }
}

#[test]
fn pbe_correlation_restricted_matches_spin_resolved_split() {
    for (density, sigma_total) in [
        (0.1, 0.0),
        (0.1, 0.05),
        (1.0, 0.3),
        (2.5, 4.0),
        (1.0e-4, 1.0e-6),
        (5.0, 100.0),
    ] {
        let restricted = PbeCorrelation.evaluate_restricted(density, sigma_total);
        let spin_resolved = PbeCorrelation.evaluate(
            0.5 * density,
            0.5 * density,
            0.25 * sigma_total,
            0.25 * sigma_total,
            0.25 * sigma_total,
        );
        assert_close(
            restricted.energy_density,
            spin_resolved.energy_density,
            1.0e-13,
            "PBE_C restricted",
        );
        assert_close(
            restricted.potential_alpha,
            spin_resolved.potential_alpha,
            1.0e-12,
            "PBE_C restricted valpha",
        );
    }
}

#[test]
fn pbe_functionals_have_exact_zero_density_limit() {
    for output in [
        PbeExchange.evaluate(0.0, 0.0, 0.0, 0.0, 0.0),
        PbeCorrelation.evaluate(0.0, 0.0, 0.0, 0.0, 0.0),
        PbeExchange.evaluate_restricted(0.0, 0.0),
        PbeCorrelation.evaluate_restricted(0.0, 0.0),
    ] {
        assert_eq!(output, GgaOutput::default());
    }
}

#[test]
fn pbe_exchange_zero_gradient_reduces_exactly_to_slater() {
    // At sigma = 0 the PBE enhancement factor is exactly 1, so PBE_X must
    // reduce bit-for-bit to the existing validated Slater-Dirac formula.
    use super::DiracExchange;
    use super::LdaFunctional;
    for (rho_a, rho_b) in [(0.1, 0.1), (0.5, 0.3), (2.0, 0.0), (1.0e-3, 2.0e-3)] {
        let pbe = PbeExchange.evaluate(rho_a, rho_b, 0.0, 0.0, 0.0);
        let slater = DiracExchange.evaluate(rho_a, rho_b);
        assert_close(
            pbe.energy_density,
            slater.energy_density,
            1.0e-14,
            "PBE_X sigma=0 energy",
        );
        assert_close(
            pbe.potential_alpha,
            slater.potential_alpha,
            1.0e-13,
            "PBE_X sigma=0 valpha",
        );
        assert_close(
            pbe.potential_beta,
            slater.potential_beta,
            1.0e-13,
            "PBE_X sigma=0 vbeta",
        );
    }
}

#[test]
fn pbe_correlation_zero_gradient_reduces_exactly_to_its_own_pw92_base() {
    // PBE correlation is built on a documented refinement of the PW92
    // coefficients (see `PBE_BASE_PARAMAGNETIC` and its neighbours in
    // pw92_correlation.rs), not on the original six-digit values used by
    // Behemoth's standalone `Pw92Correlation`. At zero gradient PBE_C must
    // therefore reduce exactly to that PBE-specific base, and only
    // approximately (to about four significant figures) to the ordinary
    // `Pw92Correlation` functional. Both invariants are checked so a future
    // change that accidentally points PBE_C back at the wrong coefficient
    // set is caught by the exact comparison, not only by the loose one.
    use super::pw92_correlation::epsilon_c_and_derivatives_pbe_base;
    use super::{LdaFunctional, Pw92Correlation};
    use std::f64::consts::PI;

    for (rho_a, rho_b) in [(0.1, 0.1), (0.5, 0.3), (1.5, 0.9), (1.0e-3, 2.0e-3)] {
        let pbe = PbeCorrelation.evaluate(rho_a, rho_b, 0.0, 0.0, 0.0);

        let density = rho_a + rho_b;
        let zeta = (rho_a - rho_b) / density;
        let rs = (3.0 / (4.0 * PI * density)).cbrt();
        let base = epsilon_c_and_derivatives_pbe_base(rs, zeta);
        let common = base.value - rs * base.derivative_rs / 3.0;
        let expected_potential_alpha = common + (1.0 - zeta) * base.derivative_zeta;
        let expected_potential_beta = common - (1.0 + zeta) * base.derivative_zeta;
        assert_close(
            pbe.energy_density,
            density * base.value,
            1.0e-12,
            "PBE_C sigma=0 vs its own base, energy",
        );
        assert_close(
            pbe.potential_alpha,
            expected_potential_alpha,
            1.0e-10,
            "PBE_C sigma=0 vs its own base, valpha",
        );
        assert_close(
            pbe.potential_beta,
            expected_potential_beta,
            1.0e-10,
            "PBE_C sigma=0 vs its own base, vbeta",
        );

        let pw92 = Pw92Correlation.evaluate(rho_a, rho_b);
        assert_close(
            pbe.energy_density,
            pw92.energy_density,
            2.0e-4,
            "PBE_C sigma=0 vs standard PW92, energy",
        );
    }
}

/// Independent reference values from PySCF 2.12.1 / libxc, computed via
/// `pyscf.dft.libxc.eval_xc('GGA_X_PBE,', ...)` and `eval_xc(',GGA_C_PBE',
/// ...)` for the restricted (spin=0) case. exc there is energy per electron;
/// energy_density here is energy per volume, so the comparison multiplies by
/// density. vsigma there is the single restricted total-density derivative,
/// matching `restricted_sigma_potential` here.
struct ExternalReferencePoint {
    density: f64,
    sigma_total: f64,
    exc_per_electron: f64,
    vrho: f64,
    vsigma: f64,
}

const PBE_X_REFERENCE: [ExternalReferencePoint; 6] = [
    ExternalReferencePoint {
        density: 0.1,
        sigma_total: 0.0,
        exc_per_electron: -3.428_086_123_006e-1,
        vrho: -4.570_781_497_341e-1,
        vsigma: -9.123_788_601_846e-2,
    },
    ExternalReferencePoint {
        density: 0.1,
        sigma_total: 0.05,
        exc_per_electron: -3.819_491_996_867e-1,
        vrho: -4.197_130_011_878e-1,
        vsigma: -6.716_444_879_586e-2,
    },
    ExternalReferencePoint {
        density: 1.0,
        sigma_total: 0.3,
        exc_per_electron: -7.398_265_202_207e-1,
        vrho: -9.830_619_010_690e-1,
        vsigma: -4.216_824_031_601e-3,
    },
    ExternalReferencePoint {
        density: 2.5,
        sigma_total: 4.0,
        exc_per_electron: -1.004_370_513_794,
        vrho: -1.333_861_680_598,
        vsigma: -1.241_954_170_449e-3,
    },
    ExternalReferencePoint {
        density: 1.0e-4,
        sigma_total: 1.0e-6,
        exc_per_electron: -6.175_966_366_924e-2,
        vrho: -8.212_552_493_943e-2,
        vsigma: -8.275_998_233_222e-3,
    },
    ExternalReferencePoint {
        density: 5.0,
        sigma_total: 100.0,
        exc_per_electron: -1.272_728_320_584,
        vrho: -1.671_062_279_427,
        vsigma: -4.857_902_753_538e-4,
    },
];

const PBE_C_REFERENCE: [ExternalReferencePoint; 6] = [
    ExternalReferencePoint {
        density: 0.1,
        sigma_total: 0.0,
        exc_per_electron: -5.325_090_691_547e-2,
        vrho: -6.055_395_856_472e-2,
        vsigma: 9.123_788_601_846e-2,
    },
    ExternalReferencePoint {
        density: 0.1,
        sigma_total: 0.05,
        exc_per_electron: -2.655_325_058_782e-2,
        vrho: -6.964_167_338_371e-2,
        vsigma: 3.123_774_949_253e-2,
    },
    ExternalReferencePoint {
        density: 1.0,
        sigma_total: 0.3,
        exc_per_electron: -6.995_488_988_568e-2,
        vrho: -8.105_958_708_593e-2,
        vsigma: 4.068_376_371_188e-3,
    },
    ExternalReferencePoint {
        density: 2.5,
        sigma_total: 4.0,
        exc_per_electron: -7.698_172_618_385e-2,
        vrho: -8.994_140_515_051e-2,
        vsigma: 1.172_683_512_934e-3,
    },
    ExternalReferencePoint {
        density: 1.0e-4,
        sigma_total: 1.0e-6,
        exc_per_electron: -5.679_150_971_022e-8,
        vrho: -3.641_723_890_611e-7,
        vsigma: 1.134_596_554_414e-5,
    },
    ExternalReferencePoint {
        density: 5.0,
        sigma_total: 100.0,
        exc_per_electron: -7.634_812_200_472e-2,
        vrho: -1.026_567_696_581e-1,
        vsigma: 3.751_355_360_649e-4,
    },
];

#[test]
fn pbe_exchange_matches_independent_pyscf_libxc_reference_values() {
    for point in PBE_X_REFERENCE {
        let output = PbeExchange.evaluate_restricted(point.density, point.sigma_total);
        let expected_energy_density = point.density * point.exc_per_electron;
        let label = format!("PBE_X rho={}, sigma={}", point.density, point.sigma_total);
        assert_close(
            output.energy_density,
            expected_energy_density,
            5.0e-9,
            &label,
        );
        assert_close(output.restricted_potential(), point.vrho, 5.0e-9, &label);
        assert_close(
            output.restricted_sigma_potential(),
            point.vsigma,
            5.0e-8,
            &label,
        );
    }
}

#[test]
fn pbe_correlation_matches_independent_pyscf_libxc_reference_values() {
    for point in PBE_C_REFERENCE {
        let output = PbeCorrelation.evaluate_restricted(point.density, point.sigma_total);
        let expected_energy_density = point.density * point.exc_per_electron;
        let label = format!("PBE_C rho={}, sigma={}", point.density, point.sigma_total);
        assert_close(
            output.energy_density,
            expected_energy_density,
            5.0e-8,
            &label,
        );
        assert_close(output.restricted_potential(), point.vrho, 5.0e-8, &label);
        assert_close(
            output.restricted_sigma_potential(),
            point.vsigma,
            5.0e-7,
            &label,
        );
    }
}

#[test]
fn fused_pbe_is_the_sum_of_its_components() {
    for (rho_a, rho_b, saa, sab, sbb) in spin_resolved_points() {
        let exchange = PbeExchange.evaluate(rho_a, rho_b, saa, sab, sbb);
        let correlation = PbeCorrelation.evaluate(rho_a, rho_b, saa, sab, sbb);
        let combined = Pbe.evaluate(rho_a, rho_b, saa, sab, sbb);
        assert_close(
            combined.energy_density,
            exchange.energy_density + correlation.energy_density,
            1.0e-14,
            "PBE fusion energy",
        );
        assert_close(
            combined.potential_alpha,
            exchange.potential_alpha + correlation.potential_alpha,
            1.0e-14,
            "PBE fusion valpha",
        );
        assert_close(
            combined.potential_sigma_aa,
            exchange.potential_sigma_aa + correlation.potential_sigma_aa,
            1.0e-14,
            "PBE fusion vsigma_aa",
        );
        assert_close(
            combined.potential_sigma_ab,
            exchange.potential_sigma_ab + correlation.potential_sigma_ab,
            1.0e-14,
            "PBE fusion vsigma_ab",
        );
    }
}

#[test]
fn fused_pbe_matches_independent_pyscf_libxc_reference_values() {
    for (x, c) in PBE_X_REFERENCE.iter().zip(PBE_C_REFERENCE.iter()) {
        assert_eq!(x.density, c.density);
        assert_eq!(x.sigma_total, c.sigma_total);
        let output = Pbe.evaluate_restricted(x.density, x.sigma_total);
        let expected_energy_density = x.density * (x.exc_per_electron + c.exc_per_electron);
        let label = format!("PBE rho={}, sigma={}", x.density, x.sigma_total);
        assert_close(
            output.energy_density,
            expected_energy_density,
            5.0e-8,
            &label,
        );
        assert_close(
            output.restricted_potential(),
            x.vrho + c.vrho,
            5.0e-8,
            &label,
        );
        assert_close(
            output.restricted_sigma_potential(),
            x.vsigma + c.vsigma,
            5.0e-7,
            &label,
        );
    }
}
