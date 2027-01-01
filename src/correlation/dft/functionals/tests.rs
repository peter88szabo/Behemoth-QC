//! Mathematical regression tests for local functional values and derivatives.

use super::{
    DiracExchange, LdaFunctional, LdaFunctionalChoice, Pw92Correlation, Spw92, Svwn5,
    Vwn5Correlation,
};

/// Relative comparison with an absolute floor appropriate to unit-scale tests.
fn assert_close(got: f64, expected: f64, tolerance: f64) {
    let scale = got.abs().max(expected.abs()).max(1.0);
    assert!(
        (got - expected).abs() <= tolerance * scale,
        "got {got:.16e}, expected {expected:.16e}"
    );
}

#[test]
fn dirac_restricted_formula_is_recovered() {
    let density = 0.37_f64;
    let output = DiracExchange.evaluate(0.5 * density, 0.5 * density);
    let expected_energy = -0.75 * (3.0 / std::f64::consts::PI).cbrt() * density.powf(4.0 / 3.0);
    let expected_potential = -(3.0 * density / std::f64::consts::PI).cbrt();
    assert_close(output.energy_density, expected_energy, 2.0e-15);
    assert_close(output.potential_alpha, expected_potential, 2.0e-15);
    assert_close(output.potential_beta, expected_potential, 2.0e-15);
    assert_close(output.restricted_potential(), expected_potential, 2.0e-15);
}

#[test]
fn functionals_have_exact_zero_density_limit() {
    for output in [
        DiracExchange.evaluate(0.0, 0.0),
        Vwn5Correlation.evaluate(0.0, 0.0),
        Svwn5.evaluate(0.0, 0.0),
        Pw92Correlation.evaluate(0.0, 0.0),
        Spw92.evaluate(0.0, 0.0),
    ] {
        assert_eq!(output.energy_density, 0.0);
        assert_eq!(output.potential_alpha, 0.0);
        assert_eq!(output.potential_beta, 0.0);
    }
}

#[test]
fn pw92_is_symmetric_under_spin_exchange() {
    for &(alpha, beta) in &[(0.2, 0.1), (1.0e-6, 0.4), (0.9, 0.0)] {
        let first = Pw92Correlation.evaluate(alpha, beta);
        let exchanged = Pw92Correlation.evaluate(beta, alpha);
        assert_close(first.energy_density, exchanged.energy_density, 2.0e-14);
        assert_close(first.potential_alpha, exchanged.potential_beta, 2.0e-14);
        assert_close(first.potential_beta, exchanged.potential_alpha, 2.0e-14);
    }
}

#[test]
fn analytic_pw92_potentials_match_density_finite_differences() {
    let functional = Pw92Correlation;
    for &(alpha, beta) in &[(0.2, 0.15), (0.8, 0.03), (1.0e-4, 2.0e-4)] {
        let output = functional.evaluate(alpha, beta);
        let step_alpha = 2.0e-6 * alpha.max(1.0e-3);
        let step_beta = 2.0e-6 * beta.max(1.0e-3);
        let derivative_alpha = (functional.evaluate(alpha + step_alpha, beta).energy_density
            - functional.evaluate(alpha - step_alpha, beta).energy_density)
            / (2.0 * step_alpha);
        let derivative_beta = (functional.evaluate(alpha, beta + step_beta).energy_density
            - functional.evaluate(alpha, beta - step_beta).energy_density)
            / (2.0 * step_beta);
        assert_close(output.potential_alpha, derivative_alpha, 2.0e-8);
        assert_close(output.potential_beta, derivative_beta, 2.0e-8);
    }
}

#[test]
fn spw92_matches_independent_reference_values() {
    // Independent LDA_X,LDA_C_PW values. The stored energy uses the explicit
    // energy-per-volume convention of this module.
    let references = [
        (
            0.2,
            0.15,
            -2.048_073_056_786_882e-1,
            -7.905_017_252_911_186e-1,
            -7.362_333_740_702_581e-1,
        ),
        (
            0.8,
            0.03,
            -7.359_929_589_012_838e-1,
            -1.194_608_135_439_930_5,
            -5.936_767_552_597_800e-1,
        ),
        (
            1.0e-4,
            2.0e-4,
            -2.082_054_024_343_036_2e-5,
            -8.657_848_975_712_426e-2,
            -9.210_973_882_849_979e-2,
        ),
    ];
    for &(alpha, beta, energy, potential_alpha, potential_beta) in &references {
        let output = Spw92.evaluate(alpha, beta);
        assert_close(output.energy_density, energy, 4.0e-7);
        assert_close(output.potential_alpha, potential_alpha, 4.0e-7);
        assert_close(output.potential_beta, potential_beta, 4.0e-7);
    }
}

#[test]
fn functional_selection_dispatches_without_changing_the_kernel_values() {
    let alpha = 0.2;
    let beta = 0.15;
    assert_eq!(
        LdaFunctionalChoice::Svwn5.evaluate(alpha, beta),
        Svwn5.evaluate(alpha, beta)
    );
    assert_eq!(
        LdaFunctionalChoice::SlaterPw92.evaluate(alpha, beta),
        Spw92.evaluate(alpha, beta)
    );
}

#[test]
fn restricted_fast_paths_match_spin_resolved_formulas() {
    for &density in &[0.0, 1.0e-20, 1.0e-8, 0.03, 0.7, 12.0] {
        for functional in [LdaFunctionalChoice::Svwn5, LdaFunctionalChoice::SlaterPw92] {
            let general = functional.evaluate(0.5 * density, 0.5 * density);
            let restricted = functional.evaluate_restricted(density);
            assert_close(restricted.energy_density, general.energy_density, 8.0e-15);
            assert_close(restricted.potential_alpha, general.potential_alpha, 8.0e-15);
            assert_close(restricted.potential_beta, general.potential_beta, 8.0e-15);
        }
    }
}

#[test]
fn vwn5_is_symmetric_under_spin_exchange() {
    for &(alpha, beta) in &[(0.2, 0.1), (1.0e-6, 0.4), (0.9, 0.0)] {
        let first = Vwn5Correlation.evaluate(alpha, beta);
        let exchanged = Vwn5Correlation.evaluate(beta, alpha);
        assert_close(first.energy_density, exchanged.energy_density, 2.0e-14);
        assert_close(first.potential_alpha, exchanged.potential_beta, 2.0e-14);
        assert_close(first.potential_beta, exchanged.potential_alpha, 2.0e-14);
    }
}

#[test]
fn analytic_vwn5_potentials_match_density_finite_differences() {
    let functional = Vwn5Correlation;
    for &(alpha, beta) in &[(0.2, 0.15), (0.8, 0.03), (1.0e-4, 2.0e-4)] {
        let output = functional.evaluate(alpha, beta);
        let step_alpha = 2.0e-6 * alpha.max(1.0e-3);
        let step_beta = 2.0e-6 * beta.max(1.0e-3);
        let derivative_alpha = (functional.evaluate(alpha + step_alpha, beta).energy_density
            - functional.evaluate(alpha - step_alpha, beta).energy_density)
            / (2.0 * step_alpha);
        let derivative_beta = (functional.evaluate(alpha, beta + step_beta).energy_density
            - functional.evaluate(alpha, beta - step_beta).energy_density)
            / (2.0 * step_beta);
        assert_close(output.potential_alpha, derivative_alpha, 2.0e-8);
        assert_close(output.potential_beta, derivative_beta, 2.0e-8);
    }
}

#[test]
fn fused_svwn5_is_the_sum_of_its_components() {
    for &(alpha, beta) in &[(0.1, 0.1), (0.3, 0.02), (1.2, 0.6)] {
        let exchange = DiracExchange.evaluate(alpha, beta);
        let correlation = Vwn5Correlation.evaluate(alpha, beta);
        let combined = Svwn5.evaluate(alpha, beta);
        assert_close(
            combined.energy_density,
            exchange.energy_density + correlation.energy_density,
            2.0e-15,
        );
        assert_close(
            combined.potential_alpha,
            exchange.potential_alpha + correlation.potential_alpha,
            2.0e-15,
        );
        assert_close(
            combined.potential_beta,
            exchange.potential_beta + correlation.potential_beta,
            2.0e-15,
        );
    }
}

#[test]
fn svwn5_matches_independent_reference_values() {
    // The stored references use rho times epsilon_xc to match Behemoth's
    // explicit volumetric-energy convention.
    let references = [
        (
            0.2,
            0.15,
            -2.049_097_916_183_409_7e-1,
            -0.790_967_483_875_291_4,
            -0.736_544_663_855_957_8,
        ),
        (
            0.8,
            0.03,
            -7.361_157_998_176_326e-1,
            -1.194_597_928_065_417,
            -0.598_257_569_688_154_1,
        ),
        (
            1.0e-4,
            2.0e-4,
            -2.082_268_879_628_951_8e-5,
            -0.086_231_232_409_815_28,
            -0.092_264_089_214_812_5,
        ),
    ];
    for &(alpha, beta, energy, potential_alpha, potential_beta) in &references {
        let output = Svwn5.evaluate(alpha, beta);
        assert_close(output.energy_density, energy, 3.0e-7);
        assert_close(output.potential_alpha, potential_alpha, 3.0e-7);
        assert_close(output.potential_beta, potential_beta, 3.0e-7);
    }
}
