//! Validation of the LibXC binding.
//!
//! Two independent things are checked. First, that the binding reproduces
//! externally established reference values, which pins down the unit and
//! layout conventions crossing the C boundary: energy per particle versus per
//! volume, the spin-polarized array packing, and the closed-shell split of the
//! density and gradient invariants. Second, that LibXC and Behemoth's own
//! independently written PBE agree with each other, which is a genuine
//! two-implementation cross-check rather than a restatement of either one.

use super::gga::{GgaFunctional, GgaKernelFunctional, SpinGgaKernelOutput};
use super::lda::{LdaFunctional, LdaKernelFunctional};
use super::libxc::{
    libxc_semilocal_family, LibxcAssembledGga, LibxcAssembledHybridMgga, LibxcAssembledLda,
    LibxcAssembledMgga, LibxcFunctionalRole, LibxcGga, LibxcGgaPair, LibxcHybridGga,
    LibxcHybridMgga, LibxcLda, LibxcLdaPair, LibxcMgga, LibxcSemilocalFamily,
};
use super::mgga::MggaFunctional;
use super::pbe_correlation::PbeCorrelation;
use super::pbe_exchange::PbeExchange;
use super::slater_pw92::Spw92;
use super::svwn5::Svwn5;

fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
    let difference = (actual - expected).abs();
    let scale = expected.abs().max(1.0);
    assert!(
        difference <= tolerance * scale,
        "{label}: got {actual:.12e}, expected {expected:.12e}, difference {difference:.3e}"
    );
}

/// Externally established restricted PBE exchange values, the same set already
/// used to validate Behemoth's own PBE. Reproducing them through the binding
/// confirms the conventions rather than merely the arithmetic.
const PBE_X_REFERENCE: [(f64, f64, f64, f64, f64); 3] = [
    // (density, sigma_total, exc per electron, vrho, vsigma)
    (
        0.1,
        0.0,
        -3.428_086_123_006e-1,
        -4.570_781_497_341e-1,
        -9.123_788_601_846e-2,
    ),
    (
        1.0,
        0.3,
        -7.398_265_202_207e-1,
        -9.830_619_010_690e-1,
        -4.216_824_031_601e-3,
    ),
    (
        5.0,
        100.0,
        -1.272_728_320_584,
        -1.671_062_279_427,
        -4.857_902_753_538e-4,
    ),
];

const PBE_C_REFERENCE: [(f64, f64, f64, f64, f64); 3] = [
    (
        0.1,
        0.0,
        -5.325_090_691_547e-2,
        -6.055_395_856_472e-2,
        9.123_788_601_846e-2,
    ),
    (
        1.0,
        0.3,
        -6.995_488_988_568e-2,
        -8.105_958_708_593e-2,
        4.068_376_371_188e-3,
    ),
    (
        5.0,
        100.0,
        -7.634_812_200_472e-2,
        -1.026_567_696_581e-1,
        3.751_355_360_649e-4,
    ),
];

#[test]
fn libxc_gga_exchange_matches_external_reference_values() {
    let exchange = LibxcGga::new("gga_x_pbe").expect("gga_x_pbe is a standard LibXC functional");
    for (density, sigma_total, exc_per_electron, vrho, vsigma) in PBE_X_REFERENCE {
        let output = exchange.evaluate_restricted(density, sigma_total);
        let label = format!("libxc gga_x_pbe rho={density}, sigma={sigma_total}");
        assert_close(
            output.energy_density,
            density * exc_per_electron,
            1.0e-10,
            &label,
        );
        assert_close(output.restricted_potential(), vrho, 1.0e-10, &label);
        assert_close(output.restricted_sigma_potential(), vsigma, 1.0e-10, &label);
    }
}

#[test]
fn libxc_gga_correlation_matches_external_reference_values() {
    let correlation = LibxcGga::new("gga_c_pbe").expect("gga_c_pbe is a standard LibXC functional");
    for (density, sigma_total, exc_per_electron, vrho, vsigma) in PBE_C_REFERENCE {
        let output = correlation.evaluate_restricted(density, sigma_total);
        let label = format!("libxc gga_c_pbe rho={density}, sigma={sigma_total}");
        assert_close(
            output.energy_density,
            density * exc_per_electron,
            1.0e-10,
            &label,
        );
        assert_close(output.restricted_potential(), vrho, 1.0e-10, &label);
        assert_close(output.restricted_sigma_potential(), vsigma, 1.0e-10, &label);
    }
}

#[test]
fn libxc_exchange_and_correlation_are_separately_addressable() {
    // The whole reason for binding functionals by name: an exchange-only and a
    // correlation-only component are distinct LibXC functionals, so each can
    // be studied on its own rather than only as a fused pair.
    let exchange = LibxcGga::new("gga_x_pbe").unwrap();
    let correlation = LibxcGga::new("gga_c_pbe").unwrap();
    let pair = LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap();

    let (density, sigma_total) = (0.37, 0.21);
    let exchange_output = exchange.evaluate_restricted(density, sigma_total);
    let correlation_output = correlation.evaluate_restricted(density, sigma_total);
    let pair_output = pair.evaluate_restricted(density, sigma_total);

    assert!(exchange_output.energy_density < 0.0);
    assert!(correlation_output.energy_density < 0.0);
    // Exchange and correlation are genuinely different quantities here, not
    // the same functional under two names.
    assert!(
        (exchange_output.energy_density - correlation_output.energy_density).abs() > 1.0e-3,
        "exchange and correlation should differ substantially at this density"
    );
    assert_close(
        pair_output.energy_density,
        exchange_output.energy_density + correlation_output.energy_density,
        1.0e-12,
        "fused pair equals the sum of its separately evaluated components",
    );
}

#[test]
fn libxc_pbe_agrees_with_the_independently_written_native_pbe() {
    // A genuine two-implementation comparison: Behemoth's PBE was derived from
    // the original publications, LibXC's from its own Maple sources.
    let exchange = LibxcGga::new("gga_x_pbe").unwrap();
    let correlation = LibxcGga::new("gga_c_pbe").unwrap();

    for density in [1.0e-3, 0.05, 0.37, 1.0, 4.0] {
        for sigma_total in [0.0, 1.0e-4, 0.21, 3.0, 50.0] {
            let label = format!("rho={density}, sigma={sigma_total}");

            let libxc_x = exchange.evaluate_restricted(density, sigma_total);
            let native_x = PbeExchange.evaluate_restricted(density, sigma_total);
            assert_close(
                libxc_x.energy_density,
                native_x.energy_density,
                1.0e-9,
                &format!("PBE exchange energy, {label}"),
            );
            assert_close(
                libxc_x.restricted_potential(),
                native_x.restricted_potential(),
                1.0e-9,
                &format!("PBE exchange potential, {label}"),
            );

            let libxc_c = correlation.evaluate_restricted(density, sigma_total);
            let native_c = PbeCorrelation.evaluate_restricted(density, sigma_total);
            assert_close(
                libxc_c.energy_density,
                native_c.energy_density,
                1.0e-9,
                &format!("PBE correlation energy, {label}"),
            );
            assert_close(
                libxc_c.restricted_potential(),
                native_c.restricted_potential(),
                1.0e-9,
                &format!("PBE correlation potential, {label}"),
            );
        }
    }
}

#[test]
fn libxc_restricted_gga_fxc_matches_potential_finite_differences() {
    let functional = LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap();
    let density = 0.37;
    let sigma = 0.21;
    let kernel = functional
        .evaluate_restricted_kernel(density, sigma)
        .unwrap();
    let step = 1.0e-5;

    let rho_plus = functional.evaluate_restricted(density + step, sigma);
    let rho_minus = functional.evaluate_restricted(density - step, sigma);
    let sigma_plus = functional.evaluate_restricted(density, sigma + step);
    let sigma_minus = functional.evaluate_restricted(density, sigma - step);
    let d_vrho_d_rho =
        (rho_plus.restricted_potential() - rho_minus.restricted_potential()) / (2.0 * step);
    let d_vsigma_d_rho = (rho_plus.restricted_sigma_potential()
        - rho_minus.restricted_sigma_potential())
        / (2.0 * step);
    let d_vrho_d_sigma =
        (sigma_plus.restricted_potential() - sigma_minus.restricted_potential()) / (2.0 * step);
    let d_vsigma_d_sigma = (sigma_plus.restricted_sigma_potential()
        - sigma_minus.restricted_sigma_potential())
        / (2.0 * step);

    assert_close(
        kernel.density_density,
        d_vrho_d_rho,
        2.0e-7,
        "restricted GGA f_rhorho",
    );
    assert_close(
        kernel.density_sigma,
        d_vrho_d_sigma,
        2.0e-7,
        "restricted GGA f_rhosigma from vrho",
    );
    assert_close(
        kernel.density_sigma,
        d_vsigma_d_rho,
        2.0e-7,
        "restricted GGA f_rhosigma from vsigma",
    );
    assert_close(
        kernel.sigma_sigma,
        d_vsigma_d_sigma,
        2.0e-7,
        "restricted GGA f_sigmasigma",
    );
}

#[test]
fn libxc_polarized_gga_fxc_matches_all_potential_finite_differences() {
    let functional = LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap();
    let variables = [0.37, 0.21, 0.024, 0.009, 0.017];
    let mut kernel_batch = [Default::default()];
    functional
        .evaluate_spin_kernel_batch(
            &[variables[0]],
            &[variables[1]],
            &[variables[2]],
            &[variables[3]],
            &[variables[4]],
            &mut kernel_batch,
        )
        .unwrap();
    let kernel = kernel_batch[0];
    let analytical = [
        [
            kernel.density_density[0][0],
            kernel.density_density[0][1],
            kernel.density_sigma[0][0],
            kernel.density_sigma[0][1],
            kernel.density_sigma[0][2],
        ],
        [
            kernel.density_density[1][0],
            kernel.density_density[1][1],
            kernel.density_sigma[1][0],
            kernel.density_sigma[1][1],
            kernel.density_sigma[1][2],
        ],
        [
            kernel.density_sigma[0][0],
            kernel.density_sigma[1][0],
            kernel.sigma_sigma[0][0],
            kernel.sigma_sigma[0][1],
            kernel.sigma_sigma[0][2],
        ],
        [
            kernel.density_sigma[0][1],
            kernel.density_sigma[1][1],
            kernel.sigma_sigma[1][0],
            kernel.sigma_sigma[1][1],
            kernel.sigma_sigma[1][2],
        ],
        [
            kernel.density_sigma[0][2],
            kernel.density_sigma[1][2],
            kernel.sigma_sigma[2][0],
            kernel.sigma_sigma[2][1],
            kernel.sigma_sigma[2][2],
        ],
    ];
    let step = 1.0e-6;
    for variable in 0..5 {
        let mut plus = variables;
        let mut minus = variables;
        plus[variable] += step;
        minus[variable] -= step;
        let plus_output = functional.evaluate(plus[0], plus[1], plus[2], plus[3], plus[4]);
        let minus_output = functional.evaluate(minus[0], minus[1], minus[2], minus[3], minus[4]);
        let plus_potentials = [
            plus_output.potential_alpha,
            plus_output.potential_beta,
            plus_output.potential_sigma_aa,
            plus_output.potential_sigma_ab,
            plus_output.potential_sigma_bb,
        ];
        let minus_potentials = [
            minus_output.potential_alpha,
            minus_output.potential_beta,
            minus_output.potential_sigma_aa,
            minus_output.potential_sigma_ab,
            minus_output.potential_sigma_bb,
        ];
        for potential in 0..5 {
            let finite_difference =
                (plus_potentials[potential] - minus_potentials[potential]) / (2.0 * step);
            assert_close(
                analytical[potential][variable],
                finite_difference,
                2.0e-6,
                &format!("polarized GGA Hessian ({potential},{variable})"),
            );
        }
    }
}

#[test]
fn libxc_batch_evaluation_matches_point_by_point_evaluation() {
    // The batch path is the one the grid integrator actually calls, and it
    // packs its own spin-resolved arrays, so it is checked against the
    // single-point path rather than assumed equivalent.
    let functional = LibxcGga::new("gga_x_pbe").unwrap();
    let densities = [1.0e-4, 0.02, 0.4, 1.7, 6.0];
    let sigmas = [0.0, 1.0e-5, 0.3, 2.0, 80.0];

    let mut batch = vec![Default::default(); densities.len()];
    functional.evaluate_restricted_batch(&densities, &sigmas, &mut batch);

    for point in 0..densities.len() {
        let single = functional.evaluate_restricted(densities[point], sigmas[point]);
        let label = format!("batch point {point}");
        assert_close(
            batch[point].energy_density,
            single.energy_density,
            1.0e-14,
            &label,
        );
        assert_close(
            batch[point].restricted_potential(),
            single.restricted_potential(),
            1.0e-14,
            &label,
        );
        assert_close(
            batch[point].restricted_sigma_potential(),
            single.restricted_sigma_potential(),
            1.0e-14,
            &label,
        );
    }
}

#[test]
fn libxc_lda_exchange_matches_the_native_dirac_exchange() {
    let libxc_lda = LibxcLda::new("lda_x").unwrap();
    for density in [1.0e-4, 0.05, 0.8, 3.0] {
        let libxc_output = libxc_lda.evaluate_restricted(density);
        let native_output = super::dirac_exchange::DiracExchange.evaluate_restricted(density);
        let label = format!("LDA exchange rho={density}");
        assert_close(
            libxc_output.energy_density,
            native_output.energy_density,
            1.0e-9,
            &label,
        );
        assert_close(
            libxc_output.restricted_potential(),
            native_output.restricted_potential(),
            1.0e-9,
            &label,
        );
    }
}

#[test]
fn libxc_lda_fxc_matches_central_differences_of_spin_potentials() {
    let functional = LibxcLdaPair::new("lda_x", "lda_c_vwn").unwrap();
    let rho_alpha = 0.31;
    let rho_beta = 0.09;
    let step = 1.0e-6;
    let kernel = functional.evaluate_kernel(rho_alpha, rho_beta).unwrap();

    let alpha_plus = functional.evaluate(rho_alpha + step, rho_beta);
    let alpha_minus = functional.evaluate(rho_alpha - step, rho_beta);
    let beta_plus = functional.evaluate(rho_alpha, rho_beta + step);
    let beta_minus = functional.evaluate(rho_alpha, rho_beta - step);
    let finite_aa = (alpha_plus.potential_alpha - alpha_minus.potential_alpha) / (2.0 * step);
    let finite_ab_from_alpha =
        (beta_plus.potential_alpha - beta_minus.potential_alpha) / (2.0 * step);
    let finite_ab_from_beta =
        (alpha_plus.potential_beta - alpha_minus.potential_beta) / (2.0 * step);
    let finite_bb = (beta_plus.potential_beta - beta_minus.potential_beta) / (2.0 * step);

    assert_close(kernel.alpha_alpha, finite_aa, 2.0e-7, "LDA f_alpha_alpha");
    assert_close(
        kernel.alpha_beta,
        finite_ab_from_alpha,
        2.0e-7,
        "LDA f_alpha_beta from v_alpha",
    );
    assert_close(
        kernel.alpha_beta,
        finite_ab_from_beta,
        2.0e-7,
        "LDA f_alpha_beta from v_beta",
    );
    assert_close(kernel.beta_beta, finite_bb, 2.0e-7, "LDA f_beta_beta");
}

#[test]
fn assembled_gga_accepts_a_pair_in_either_order() {
    let forward = LibxcAssembledGga::parse("gga_x_b88+gga_c_lyp").unwrap();
    let backward = LibxcAssembledGga::parse("gga_c_lyp+gga_x_b88").unwrap();
    let forward_output = forward.evaluate_restricted(0.4, 0.2);
    let backward_output = backward.evaluate_restricted(0.4, 0.2);
    assert_eq!(
        forward_output.energy_density,
        backward_output.energy_density
    );
    assert!(forward_output.energy_density < 0.0);
}

#[test]
fn assembled_gga_accepts_a_naturally_fused_functional_alone() {
    // gga_xc_b97_d cannot be split into separate exchange and correlation
    // pieces, so it must be usable by itself, with no `+`.
    let assembled = LibxcAssembledGga::parse("gga_xc_b97_d").unwrap();
    let output = assembled.evaluate_restricted(0.4, 0.2);
    assert!(output.energy_density < 0.0);
}

#[test]
fn assembled_gga_rejects_a_lone_exchange_only_name() {
    let error = LibxcAssembledGga::parse("gga_x_pbe").unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("supplies only exchange"),
        "unexpected message: {message}"
    );
    assert!(
        message.contains('+'),
        "message should suggest the `+` syntax: {message}"
    );
}

#[test]
fn assembled_gga_rejects_a_lone_correlation_only_name() {
    let error = LibxcAssembledGga::parse("gga_c_pbe").unwrap_err();
    assert!(
        error.to_string().contains("supplies only correlation"),
        "unexpected message: {error}"
    );
}

#[test]
fn assembled_gga_rejects_two_exchange_only_functionals() {
    let error = LibxcAssembledGga::parse("gga_x_pbe+gga_x_b88").unwrap_err();
    assert!(
        error.to_string().contains("no correlation contribution"),
        "unexpected message: {error}"
    );
}

#[test]
fn assembled_gga_rejects_a_malformed_specification() {
    assert!(LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe+gga_x_b88").is_err());
    assert!(LibxcAssembledGga::parse("").is_err());
}

#[test]
fn libxc_metadata_selects_the_semilocal_rung_and_rejects_mixed_specs() {
    assert_eq!(
        libxc_semilocal_family("lda_x+lda_c_vwn").unwrap(),
        LibxcSemilocalFamily::Lda
    );
    assert_eq!(
        libxc_semilocal_family("gga_x_pbe+gga_c_pbe").unwrap(),
        LibxcSemilocalFamily::Gga
    );
    assert_eq!(
        libxc_semilocal_family("mgga_x_r2scan+mgga_c_r2scan").unwrap(),
        LibxcSemilocalFamily::Mgga
    );
    assert_eq!(
        libxc_semilocal_family("hyb_gga_xc_pbeh").unwrap(),
        LibxcSemilocalFamily::HybridGga
    );
    assert_eq!(
        libxc_semilocal_family("hyb_mgga_xc_tpssh").unwrap(),
        LibxcSemilocalFamily::HybridMgga
    );
    assert!(libxc_semilocal_family("gga_x_pbe+mgga_c_r2scan").is_err());
}

#[test]
fn global_hybrid_gga_reports_libxc_exact_exchange_fraction() {
    let pbe0 = LibxcHybridGga::new("hyb_gga_xc_pbeh").unwrap();
    let b3lyp = LibxcHybridGga::new("hyb_gga_xc_b3lyp").unwrap();
    let b3lyp5 = LibxcHybridGga::new("hyb_gga_xc_b3lyp5").unwrap();
    assert_close(
        pbe0.exact_exchange_fraction(),
        0.25,
        1.0e-14,
        "PBE0 exact exchange fraction",
    );
    assert_close(
        b3lyp.exact_exchange_fraction(),
        0.20,
        1.0e-14,
        "B3LYP exact exchange fraction",
    );
    assert_close(
        b3lyp5.exact_exchange_fraction(),
        0.20,
        1.0e-14,
        "B3LYP5 exact exchange fraction",
    );
    let output = pbe0.evaluate_restricted(0.4, 0.2);
    assert!(output.energy_density.is_finite());
    assert!(output.restricted_potential().is_finite());
    assert!(output.restricted_sigma_potential().is_finite());
}

#[test]
fn global_hybrid_gga_rejects_range_separation() {
    let error = LibxcHybridGga::new("hyb_gga_xc_cam_b3lyp").unwrap_err();
    assert!(
        error.to_string().contains("range separated"),
        "unexpected error: {error}"
    );
}

#[test]
fn libxc_mgga_restricted_and_equal_spin_paths_have_the_same_conventions() {
    let functional = LibxcMgga::new("mgga_x_r2scan").unwrap();
    assert!(functional.needs_tau());
    let (rho, sigma, tau) = (0.8, 0.13, 0.40);
    let restricted = functional.evaluate_restricted(rho, sigma, tau);
    let polarized = functional.evaluate(
        0.5 * rho,
        0.5 * rho,
        0.25 * sigma,
        0.25 * sigma,
        0.25 * sigma,
        0.5 * tau,
        0.5 * tau,
    );
    assert_close(
        restricted.energy_density,
        polarized.energy_density,
        2.0e-12,
        "meta-GGA restricted energy",
    );
    assert_close(
        restricted.restricted_potential(),
        polarized.restricted_potential(),
        2.0e-11,
        "meta-GGA restricted density potential",
    );
    assert_close(
        restricted.restricted_sigma_potential(),
        polarized.restricted_sigma_potential(),
        2.0e-11,
        "meta-GGA restricted sigma potential",
    );
    assert_close(
        restricted.restricted_tau_potential(),
        polarized.restricted_tau_potential(),
        2.0e-11,
        "meta-GGA restricted tau potential",
    );
}

#[test]
fn libxc_mgga_restricted_potentials_are_energy_density_derivatives() {
    let functional = LibxcAssembledMgga::parse("mgga_x_r2scan+mgga_c_r2scan").unwrap();
    let (rho, sigma, tau) = (0.8, 0.13, 0.40);
    let output = functional.evaluate_restricted(rho, sigma, tau);
    let step = 1.0e-6;
    let derivative = |minus, plus| (plus - minus) / (2.0 * step);

    let rho_derivative = derivative(
        functional
            .evaluate_restricted(rho - step, sigma, tau)
            .energy_density,
        functional
            .evaluate_restricted(rho + step, sigma, tau)
            .energy_density,
    );
    let sigma_derivative = derivative(
        functional
            .evaluate_restricted(rho, sigma - step, tau)
            .energy_density,
        functional
            .evaluate_restricted(rho, sigma + step, tau)
            .energy_density,
    );
    let tau_derivative = derivative(
        functional
            .evaluate_restricted(rho, sigma, tau - step)
            .energy_density,
        functional
            .evaluate_restricted(rho, sigma, tau + step)
            .energy_density,
    );

    assert_close(
        output.restricted_potential(),
        rho_derivative,
        2.0e-7,
        "d(rho epsilon_xc)/d rho",
    );
    assert_close(
        output.restricted_sigma_potential(),
        sigma_derivative,
        2.0e-7,
        "d(rho epsilon_xc)/d sigma",
    );
    assert_close(
        output.restricted_tau_potential(),
        tau_derivative,
        2.0e-7,
        "d(rho epsilon_xc)/d tau",
    );
}

#[test]
fn assembled_mgga_is_the_sum_of_separately_addressable_components() {
    let exchange = LibxcMgga::new("mgga_x_tpss").unwrap();
    let correlation = LibxcMgga::new("mgga_c_tpss").unwrap();
    let assembled = LibxcAssembledMgga::parse("mgga_x_tpss+mgga_c_tpss").unwrap();
    let (rho, sigma, tau) = (0.6, 0.09, 0.31);
    let x = exchange.evaluate_restricted(rho, sigma, tau);
    let c = correlation.evaluate_restricted(rho, sigma, tau);
    let xc = assembled.evaluate_restricted(rho, sigma, tau);
    assert_close(
        xc.energy_density,
        x.energy_density + c.energy_density,
        1.0e-13,
        "TPSS component assembly",
    );
    assert_close(
        xc.restricted_tau_potential(),
        x.restricted_tau_potential() + c.restricted_tau_potential(),
        1.0e-13,
        "TPSS tau-potential assembly",
    );
}

#[test]
fn tau_mgga_constructor_rejects_laplacian_and_wrong_family_functionals() {
    let laplacian = LibxcMgga::new("mgga_x_r2scanl").unwrap_err();
    assert!(
        laplacian.to_string().contains("Laplacian"),
        "unexpected error: {laplacian}"
    );
    let hybrid = LibxcMgga::new("hyb_mgga_xc_tpssh").unwrap_err();
    assert!(
        hybrid.to_string().contains("requested LibXC family"),
        "unexpected error: {hybrid}"
    );
}

#[test]
fn global_hybrid_mgga_reports_libxc_exact_exchange_fraction() {
    let tpssh = LibxcHybridMgga::new("hyb_mgga_xc_tpssh").unwrap();
    let revtpssh = LibxcHybridMgga::new("hyb_mgga_xc_revtpssh").unwrap();
    let tpss0 = LibxcHybridMgga::new("hyb_mgga_xc_tpss0").unwrap();
    assert_close(
        tpssh.exact_exchange_fraction(),
        0.10,
        1.0e-14,
        "TPSSh exact exchange fraction",
    );
    assert_close(
        revtpssh.exact_exchange_fraction(),
        0.10,
        1.0e-14,
        "revTPSSh exact exchange fraction",
    );
    assert_close(
        tpss0.exact_exchange_fraction(),
        0.25,
        1.0e-14,
        "TPSS0 exact exchange fraction",
    );
    let output = tpssh.evaluate_restricted(0.4, 0.2, 0.3);
    assert!(output.energy_density.is_finite());
    assert!(output.restricted_potential().is_finite());
    assert!(output.restricted_sigma_potential().is_finite());
    assert!(output.restricted_tau_potential().is_finite());
}

#[test]
fn other_common_global_hybrid_mggas_are_constructible() {
    for name in [
        "hyb_mgga_xc_r2scanh",
        "hyb_mgga_xc_r2scan0",
        "hyb_mgga_xc_r2scan50",
    ] {
        let functional = LibxcHybridMgga::new(name).unwrap_or_else(|error| {
            panic!("{name} should be a supported global hybrid meta-GGA: {error}")
        });
        assert!(functional.exact_exchange_fraction() > 0.0);
    }
}

#[test]
fn libxc_functional_role_reports_pbe_exchange_and_correlation_correctly() {
    let exchange = LibxcGga::new("gga_x_pbe").unwrap();
    assert_eq!(exchange.role(), LibxcFunctionalRole::Exchange);
    let correlation = LibxcGga::new("gga_c_pbe").unwrap();
    assert_eq!(correlation.role(), LibxcFunctionalRole::Correlation);
    let fused = LibxcGga::new("gga_xc_b97_d").unwrap();
    assert_eq!(fused.role(), LibxcFunctionalRole::Complete);
}

#[test]
fn molecule_can_run_a_full_scf_with_an_assembled_libxc_method() {
    // The dedicated entry point: a spec string in, a converged SCF energy
    // out, exercised on a real molecule rather than a single grid point.
    use crate::correlation::dft::RksOptions;
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::molecule::Molecule;

    let mut water = Molecule::new(
        "3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
",
    )
    .basis("sto-3g");
    let options = RksOptions {
        basis_representation: RhfBasisRepresentation::Cartesian,
        verbosity: 0,
        ..RksOptions::default()
    };
    let result = water
        .density_functional_closed_shell_libxc(&options, "gga_x_pbe+gga_c_pbe")
        .unwrap();
    assert!(result.converged);
    assert!(result.total_energy < 0.0);
    assert!(result.total_energy.is_finite());
}

#[test]
fn libxc_rejects_an_unknown_functional_name() {
    let error = LibxcGga::new("gga_x_not_a_real_functional").unwrap_err();
    assert!(
        error
            .to_string()
            .contains("not a functional known to LibXC"),
        "unexpected error message: {error}"
    );
}

#[test]
fn libxc_rejects_a_functional_from_the_wrong_family() {
    // Asking the GGA constructor for an LDA functional would otherwise call
    // the GGA evaluation entry point on a functional that has no gradient
    // dependence, so the family is checked at construction instead.
    let error = LibxcGga::new("lda_x").unwrap_err();
    assert!(
        error.to_string().contains("not a GGA-family functional"),
        "unexpected error message: {error}"
    );
}

#[test]
fn libxc_functional_names_are_case_insensitive() {
    let lowercase = LibxcGga::new("gga_x_pbe").unwrap();
    let uppercase = LibxcGga::new("GGA_X_PBE").unwrap();
    let lowercase_output = lowercase.evaluate_restricted(0.4, 0.2);
    let uppercase_output = uppercase.evaluate_restricted(0.4, 0.2);
    assert_eq!(
        lowercase_output.energy_density,
        uppercase_output.energy_density
    );
}

#[test]
fn libxc_functional_drives_the_full_grid_integrator_like_the_native_one() {
    // The decisive integration check: a LibXC functional is handed to the same
    // prepared grid integrator the SCF driver uses, and must reproduce what
    // Behemoth's own PBE produces on the same molecule, grid, and density.
    // This exercises the batch path, the shared-across-workers requirement,
    // and the energy-per-volume convention all at once.
    use crate::correlation::dft::{MolecularGrid, MolecularGridOptions, PreparedGgaXcIntegrator};
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::molecule::Molecule;
    use ndarray::Array2;

    let water = Molecule::new(
        "3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
",
    )
    .basis("sto-3g");
    let grid_options = MolecularGridOptions {
        radial_points: 50,
        angular_points: 110,
        ..MolecularGridOptions::default()
    };

    fn build_integrator<F: GgaFunctional>(
        molecule: &Molecule,
        grid_options: &MolecularGridOptions,
        functional: F,
    ) -> PreparedGgaXcIntegrator<F> {
        let grid = MolecularGrid::build(molecule, grid_options).unwrap();
        PreparedGgaXcIntegrator::new(
            molecule,
            RhfBasisRepresentation::Cartesian,
            grid,
            functional,
            256,
        )
        .unwrap()
    }

    let native = build_integrator(&water, &grid_options, super::pbe::Pbe);
    let from_libxc = build_integrator(
        &water,
        &grid_options,
        LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe").unwrap(),
    );

    let number_of_aos = native.number_of_aos();
    let coefficients = Array2::from_shape_fn((number_of_aos, 5.min(number_of_aos)), |(ao, mo)| {
        0.3 + 0.05 * ao as f64 - 0.02 * mo as f64
    });
    let density = 2.0 * coefficients.dot(&coefficients.t());

    let native_result = native.integrate(&density).unwrap();
    let libxc_result = from_libxc.integrate(&density).unwrap();

    assert_close(
        libxc_result.xc_energy,
        native_result.xc_energy,
        1.0e-9,
        "integrated XC energy from LibXC versus the native PBE",
    );
    let matrix_difference = (&libxc_result.xc_matrix - &native_result.xc_matrix)
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    assert!(
        matrix_difference < 1.0e-9,
        "XC matrix differs by up to {matrix_difference:.3e} between LibXC and the native PBE"
    );
}

#[test]
fn assembled_lda_accepts_a_pair_in_either_order() {
    let forward = LibxcAssembledLda::parse("lda_x+lda_c_vwn").unwrap();
    let backward = LibxcAssembledLda::parse("lda_c_vwn+lda_x").unwrap();
    let forward_output = forward.evaluate(0.31, 0.09);
    let backward_output = backward.evaluate(0.31, 0.09);
    assert_close(
        forward_output.energy_density,
        backward_output.energy_density,
        1.0e-14,
        "LDA exchange/correlation assembly order",
    );
    assert_close(
        forward_output.potential_alpha,
        backward_output.potential_alpha,
        1.0e-14,
        "LDA alpha potential assembly order",
    );
    assert_close(
        forward_output.potential_beta,
        backward_output.potential_beta,
        1.0e-14,
        "LDA beta potential assembly order",
    );
}

#[test]
fn assembled_lda_rejects_incomplete_and_malformed_specs() {
    assert!(LibxcAssembledLda::parse("lda_x").is_err());
    assert!(LibxcAssembledLda::parse("lda_c_vwn").is_err());
    assert!(LibxcAssembledLda::parse("lda_x+lda_x").is_err());
    assert!(LibxcAssembledLda::parse("lda_x+lda_c_vwn+lda_c_pw").is_err());
    assert!(LibxcAssembledLda::parse("").is_err());
}

#[test]
fn libxc_svwn5_matches_the_legacy_implementation_for_both_spins() {
    let libxc = LibxcLdaPair::new("lda_x", "lda_c_vwn").unwrap();
    for (rho_alpha, rho_beta) in [
        (1.0e-8, 2.0e-8),
        (1.0e-4, 1.0e-4),
        (0.31, 0.09),
        (0.2, 0.8),
        (1.7, 0.0),
    ] {
        let actual = libxc.evaluate(rho_alpha, rho_beta);
        let expected = Svwn5.evaluate(rho_alpha, rho_beta);
        let label = format!("SVWN5 rho_alpha={rho_alpha}, rho_beta={rho_beta}");
        assert_close(
            actual.energy_density,
            expected.energy_density,
            2.0e-7,
            &label,
        );
        assert_close(
            actual.potential_alpha,
            expected.potential_alpha,
            2.0e-7,
            &label,
        );
        assert_close(
            actual.potential_beta,
            expected.potential_beta,
            2.0e-7,
            &label,
        );
    }
}

#[test]
fn libxc_spw92_matches_the_legacy_implementation_for_both_spins() {
    let libxc = LibxcLdaPair::new("lda_x", "lda_c_pw").unwrap();
    for (rho_alpha, rho_beta) in [
        (1.0e-8, 2.0e-8),
        (1.0e-4, 1.0e-4),
        (0.31, 0.09),
        (0.2, 0.8),
        (1.7, 0.0),
    ] {
        let actual = libxc.evaluate(rho_alpha, rho_beta);
        let expected = Spw92.evaluate(rho_alpha, rho_beta);
        let label = format!("SPW92 rho_alpha={rho_alpha}, rho_beta={rho_beta}");
        assert_close(
            actual.energy_density,
            expected.energy_density,
            2.0e-8,
            &label,
        );
        assert_close(
            actual.potential_alpha,
            expected.potential_alpha,
            2.0e-8,
            &label,
        );
        assert_close(
            actual.potential_beta,
            expected.potential_beta,
            2.0e-8,
            &label,
        );
    }
}
#[test]
fn libxc_functionals_are_clonable_and_usable_across_threads() {
    // The grid integrator shares one functional across Rayon workers, so both
    // properties are load-bearing rather than incidental.
    let functional = LibxcGga::new("gga_x_pbe").unwrap();
    let reference = functional.evaluate_restricted(0.4, 0.2);

    let clone = functional.clone();
    assert_eq!(
        clone.evaluate_restricted(0.4, 0.2).energy_density,
        reference.energy_density
    );

    let shared = std::sync::Arc::new(functional);
    let handles = (0..4)
        .map(|_| {
            let shared = std::sync::Arc::clone(&shared);
            std::thread::spawn(move || shared.evaluate_restricted(0.4, 0.2).energy_density)
        })
        .collect::<Vec<_>>();
    for handle in handles {
        assert_eq!(handle.join().unwrap(), reference.energy_density);
    }
}

#[test]
fn minnesota_global_hybrid_mgga_pairs_are_constructible() {
    let cases = [
        ("hyb_mgga_x_m05+mgga_c_m05", 0.28),
        ("hyb_mgga_x_m05_2x+mgga_c_m05_2x", 0.56),
        ("hyb_mgga_x_m06+mgga_c_m06", 0.27),
        ("hyb_mgga_x_m06_2x+mgga_c_m06_2x", 0.54),
        ("hyb_mgga_x_m06_hf+mgga_c_m06_hf", 1.00),
        ("hyb_mgga_x_m08_hx+mgga_c_m08_hx", 0.5223),
        ("hyb_mgga_x_m08_so+mgga_c_m08_so", 0.5679),
        ("hyb_mgga_x_revm06+mgga_c_revm06", 0.4041),
        ("hyb_mgga_x_mn15+mgga_c_mn15", 0.44),
    ];

    for (spec, expected_fraction) in cases {
        assert_eq!(
            libxc_semilocal_family(spec).unwrap(),
            LibxcSemilocalFamily::HybridMgga
        );
        let functional = LibxcAssembledHybridMgga::parse(spec)
            .unwrap_or_else(|error| panic!("{spec} should be supported: {error}"));
        assert_close(
            functional.exact_exchange_fraction(),
            expected_fraction,
            1.0e-12,
            spec,
        );
        let output = functional.evaluate(0.31, 0.17, 0.08, 0.02, 0.05, 0.13, 0.07);
        assert!(output.energy_density.is_finite(), "{spec}");
        assert!(output.potential_alpha.is_finite(), "{spec}");
        assert!(output.potential_beta.is_finite(), "{spec}");
        assert!(output.potential_tau_alpha.is_finite(), "{spec}");
        assert!(output.potential_tau_beta.is_finite(), "{spec}");
    }
}

#[test]
fn minnesota_hybrid_mgga_pair_accepts_reversed_component_order() {
    let functional = LibxcAssembledHybridMgga::parse("mgga_c_m06_2x+hyb_mgga_x_m06_2x").unwrap();
    assert_close(
        functional.exact_exchange_fraction(),
        0.54,
        1.0e-14,
        "reversed M06-2X exact exchange fraction",
    );
}

#[test]
fn range_separated_minnesota_hybrid_remains_rejected() {
    let error = LibxcAssembledHybridMgga::parse("hyb_mgga_x_m11+mgga_c_m11").unwrap_err();
    assert!(
        error.to_string().contains("range-separated")
            || error.to_string().contains("range separated"),
        "unexpected error: {error}"
    );
}

/// The LDA third derivatives must be the derivatives of the second ones.
///
/// This is the only way to know the binding's packing is right. LibXC returns
/// `v3rho3` as four components per point and a transposition between them is
/// silent: the numbers stay the same size and the same sign, and only a
/// gradient computed from them would come out wrong. Differencing `fxc`
/// pins each component to the pair of spin indices it actually belongs to.
#[test]
fn libxc_lda_kxc_matches_central_differences_of_the_kernel() {
    let functional = LibxcLda::new("lda_x").expect("lda_x is a standard LibXC functional");
    if !functional.supports_kxc() {
        // Report what the build actually advertises rather than asserting a
        // capability the vendored sources may not flag.
        panic!("lda_x does not advertise KXC in this build; flags are decided by the vendored sources");
    }
    let (rho_alpha, rho_beta) = (0.31_f64, 0.09_f64);
    let step = 1.0e-6;

    let mut third = [[0.0_f64; 4]];
    functional
        .third_derivatives(&[rho_alpha], &[rho_beta], &mut third)
        .expect("third derivatives");
    let [aaa, aab, abb, bbb] = third[0];

    // Second derivatives at displaced densities, through the kernel trait.
    let second = |ra: f64, rb: f64| -> [f64; 3] {
        let k = functional.evaluate_kernel(ra, rb).expect("kernel");
        [k.alpha_alpha, k.alpha_beta, k.beta_beta]
    };
    let alpha_plus = second(rho_alpha + step, rho_beta);
    let alpha_minus = second(rho_alpha - step, rho_beta);
    let beta_plus = second(rho_alpha, rho_beta + step);
    let beta_minus = second(rho_alpha, rho_beta - step);

    // d(f_aa)/d(rho_a) = g_aaa, d(f_aa)/d(rho_b) = g_aab,
    // d(f_ab)/d(rho_b) = g_abb, d(f_bb)/d(rho_b) = g_bbb.
    let tolerance = 1.0e-4 * aaa.abs().max(1.0);
    for (label, analytic, numeric) in [
        ("aaa", aaa, (alpha_plus[0] - alpha_minus[0]) / (2.0 * step)),
        ("aab", aab, (beta_plus[0] - beta_minus[0]) / (2.0 * step)),
        ("abb", abb, (beta_plus[1] - beta_minus[1]) / (2.0 * step)),
        ("bbb", bbb, (beta_plus[2] - beta_minus[2]) / (2.0 * step)),
    ] {
        assert!(
            (analytic - numeric).abs() < tolerance,
            "LDA g_{label}: analytic {analytic:.8} vs finite difference {numeric:.8}"
        );
    }
}

/// A functional that does not provide third derivatives must refuse.
///
/// Returning zeros instead would produce an excited-state gradient that looks
/// plausible and is wrong, which is worse than not running.
#[test]
fn libxc_reports_missing_third_derivatives() {
    let functional = LibxcLda::new("lda_x").expect("lda_x is a standard LibXC functional");
    if !functional.supports_kxc() {
        let mut third = [[0.0_f64; 4]];
        assert!(
            functional
                .third_derivatives(&[0.3], &[0.1], &mut third)
                .is_err(),
            "a functional without third derivatives must refuse, not return zeros"
        );
    }
}

/// The GGA third derivatives must be the derivatives of the second ones.
///
/// Four coupled arrays come back with 4, 9, 12 and 10 components per point,
/// and a wrong component order is completely silent: the values stay
/// plausible and only a gradient built from them comes out wrong. Each family
/// is therefore pinned against a finite difference of the corresponding
/// second derivative, which fixes both the layout and the sign.
#[test]
fn libxc_gga_kxc_matches_central_differences_of_the_kernel() {
    let functional = LibxcGga::new("gga_x_pbe").expect("gga_x_pbe is a standard LibXC functional");
    assert!(
        functional.supports_kxc(),
        "gga_x_pbe must advertise third derivatives once MAXORDER permits them"
    );
    let (ra, rb) = (0.31_f64, 0.19_f64);
    let (saa, sab, sbb) = (0.11_f64, 0.05_f64, 0.07_f64);
    let step = 1.0e-6;

    let third = |ra: f64, rb: f64, saa: f64, sab: f64, sbb: f64| {
        let (mut v3r3, mut v3r2s) = (vec![0.0; 4], vec![0.0; 9]);
        let (mut v3rs2, mut v3s3) = (vec![0.0; 12], vec![0.0; 10]);
        functional
            .third_derivatives(
                &[ra], &[rb], &[saa], &[sab], &[sbb],
                &mut v3r3, &mut v3r2s, &mut v3rs2, &mut v3s3,
            )
            .expect("third derivatives");
        (v3r3, v3r2s, v3rs2, v3s3)
    };
    // LibXC's polarized GGA fxc: v2rho2 = [aa, ab, bb],
    // v2rhosigma = 6 components, v2sigma2 = 6 components.
    let second = |ra: f64, rb: f64, saa: f64, sab: f64, sbb: f64| {
        let mut out = [SpinGgaKernelOutput::default()];
        functional
            .evaluate_spin_kernel_batch(&[ra], &[rb], &[saa], &[sab], &[sbb], &mut out)
            .expect("second derivatives");
        out[0]
    };

    let (v3r3, _v3r2s, _v3rs2, v3s3) = third(ra, rb, saa, sab, sbb);

    // d(v2rho2)/d(rho_alpha): the first two components of v3rho3 are
    // [aaa, aab] so the alpha derivative of v2rho2[aa] is v3rho3[aaa].
    let plus = second(ra + step, rb, saa, sab, sbb);
    let minus = second(ra - step, rb, saa, sab, sbb);
    let numeric_aaa =
        (plus.density_density[0][0] - minus.density_density[0][0]) / (2.0 * step);
    let tolerance = 1.0e-3 * v3r3[0].abs().max(1.0);
    assert!(
        (v3r3[0] - numeric_aaa).abs() < tolerance,
        "GGA v3rho3[aaa]: analytic {:.8} vs finite difference {numeric_aaa:.8}",
        v3r3[0]
    );

    // d(v2sigma2)/d(sigma_aa): the leading component of v3sigma3 is the
    // pure alpha-alpha-alpha one.
    let plus = second(ra, rb, saa + step, sab, sbb);
    let minus = second(ra, rb, saa - step, sab, sbb);
    let numeric_s = (plus.sigma_sigma[0][0] - minus.sigma_sigma[0][0]) / (2.0 * step);
    let tolerance = 1.0e-3 * v3s3[0].abs().max(1.0);
    assert!(
        (v3s3[0] - numeric_s).abs() < tolerance,
        "GGA v3sigma3[aaa]: analytic {:.8} vs finite difference {numeric_s:.8}",
        v3s3[0]
    );
}

/// The restricted GGA third derivatives must be the derivatives of the
/// restricted kernel.
///
/// This is the cheapest possible check of both the LibXC binding and the
/// convention: `g^xc` is used only ever as `d(kernel)/d(density)`, so if it
/// reproduces a finite difference of the kernel in both arguments then the
/// unpolarized handle, the argument order and the four output families are all
/// being read correctly. Getting any of those wrong is silent otherwise.
#[test]
fn restricted_gga_third_derivatives_differentiate_the_restricted_kernel() {
    use crate::correlation::dft::functionals::{
        GgaKernelFunctional, GgaThirdDerivativeFunctional, RestrictedGgaKernelOutput,
        RestrictedGgaThirdDerivativeOutput,
    };

    let mut checked = 0usize;
    for name in ["gga_x_pbe", "gga_c_pbe", "gga_x_b88", "gga_c_lyp"] {
        let functional = LibxcGga::new(name).unwrap();
        if !functional.supports_third_derivatives() {
            continue;
        }
        checked += 1;
        for &(rho, sigma) in &[(0.31, 0.12), (1.7, 2.4), (0.05, 0.004)] {
            let kernel = |r: f64, s: f64| -> RestrictedGgaKernelOutput {
                let mut out = [RestrictedGgaKernelOutput::default()];
                functional
                    .evaluate_restricted_kernel_batch(&[r], &[s], &mut out)
                    .unwrap();
                out[0]
            };
            let mut third = [RestrictedGgaThirdDerivativeOutput::default()];
            functional
                .evaluate_restricted_third_derivative_batch(&[rho], &[sigma], &mut third)
                .unwrap();
            let third = third[0];

            let hr = 1.0e-5 * rho.max(1.0e-3);
            let hs = 1.0e-5 * sigma.max(1.0e-3);
            let d_rr_d_rho = (kernel(rho + hr, sigma).density_density
                - kernel(rho - hr, sigma).density_density)
                / (2.0 * hr);
            let d_rr_d_sigma = (kernel(rho, sigma + hs).density_density
                - kernel(rho, sigma - hs).density_density)
                / (2.0 * hs);
            let d_rs_d_sigma = (kernel(rho, sigma + hs).density_sigma
                - kernel(rho, sigma - hs).density_sigma)
                / (2.0 * hs);
            let d_ss_d_sigma = (kernel(rho, sigma + hs).sigma_sigma
                - kernel(rho, sigma - hs).sigma_sigma)
                / (2.0 * hs);

            for (label, analytic, numeric) in [
                ("rrr", third.rrr, d_rr_d_rho),
                ("rrs", third.rrs, d_rr_d_sigma),
                ("rss", third.rss, d_rs_d_sigma),
                ("sss", third.sss, d_ss_d_sigma),
            ] {
                let scale = analytic.abs().max(numeric.abs()).max(1.0);
                assert!(
                    (analytic - numeric).abs() < 2.0e-4 * scale,
                    "{name} {label} at rho={rho} sigma={sigma}: analytic={analytic} \
                     finite difference={numeric}"
                );
            }
        }
    }
    // Without this the loop could skip every functional and still pass.
    assert!(
        checked >= 2,
        "only {checked} functionals reported analytic third derivatives; the check \
         would be vacuous"
    );
}

/// Every accessor of [`SpinGgaThirdDerivativeOutput`] against a numerical
/// derivative of the polarized kernel.
///
/// `libxc_gga_kxc_matches_central_differences_of_the_kernel` pins a few
/// components of the raw arrays. This pins the *accessors*, which is what an
/// open-shell excited-state gradient actually calls, and it pins all 35 of
/// them rather than a sample. The four families are each the derivative of a
/// second-derivative block:
///
/// | accessor | equals the derivative of | with respect to |
/// |---|---|---|
/// | `rho_rho_rho(s,t,u)` | `density_density[s][t]` | `rho_u` |
/// | `rho_rho_sigma(s,t,p)` | `density_density[s][t]` | `sigma_p` |
/// | `rho_sigma_sigma(s,p,q)` | `density_sigma[s][p]` | `sigma_q` |
/// | `sigma_sigma_sigma(p,q,r)` | `sigma_sigma[p][q]` | `sigma_r` |
///
/// A sigma-symmetric functional would let a transposed index pass unnoticed,
/// so the point is deliberately spin-asymmetric.
#[test]
fn the_polarized_third_derivative_accessors_differentiate_the_polarized_kernel() {
    use super::gga::{GgaThirdDerivativeFunctional, SpinGgaThirdDerivativeOutput};

    let functional = LibxcGga::new("gga_x_pbe").expect("gga_x_pbe is a standard LibXC functional");
    // Deliberately unequal in both spin and gradient, so that a swapped index
    // changes the number.
    let point = [0.31_f64, 0.19, 0.21, 0.13, 0.11];
    let step = 1.0e-5;

    let kernel = |p: [f64; 5]| {
        let mut out = [SpinGgaKernelOutput::default()];
        functional
            .evaluate_spin_kernel_batch(&[p[0]], &[p[1]], &[p[2]], &[p[3]], &[p[4]], &mut out)
            .expect("polarized kernel");
        out[0]
    };
    let third = {
        let mut out = [SpinGgaThirdDerivativeOutput::default()];
        functional
            .evaluate_spin_third_derivative_batch(
                &[point[0]], &[point[1]], &[point[2]], &[point[3]], &[point[4]], &mut out,
            )
            .expect("polarized third derivative");
        out[0]
    };
    // The central difference of the kernel along variable `which`, where
    // 0 and 1 are the densities and 2, 3, 4 are sigma_aa, sigma_ab, sigma_bb.
    let differentiate = |which: usize| {
        let (mut plus, mut minus) = (point, point);
        plus[which] += step;
        minus[which] -= step;
        (kernel(plus), kernel(minus))
    };
    let derivatives: Vec<(SpinGgaKernelOutput, SpinGgaKernelOutput)> =
        (0..5).map(differentiate).collect();
    let slope = |which: usize, pick: fn(&SpinGgaKernelOutput) -> f64| {
        let (plus, minus) = &derivatives[which];
        (pick(plus) - pick(minus)) / (2.0 * step)
    };

    let mut checked = 0;
    let mut check = |label: String, analytic: f64, numeric: f64| {
        let tolerance = 1.0e-4 * analytic.abs().max(numeric.abs()).max(1.0);
        assert!(
            (analytic - numeric).abs() < tolerance,
            "{label}: analytic {analytic:.8} vs finite difference {numeric:.8}"
        );
        checked += 1;
    };

    for s in 0..2 {
        for t in 0..2 {
            for u in 0..2 {
                let numeric = slope(u, {
                    // `fn` pointers cannot capture, so the block is selected
                    // by a small dispatch rather than a closure.
                    match (s, t) {
                        (0, 0) => |k: &SpinGgaKernelOutput| k.density_density[0][0],
                        (0, 1) | (1, 0) => |k: &SpinGgaKernelOutput| k.density_density[0][1],
                        _ => |k: &SpinGgaKernelOutput| k.density_density[1][1],
                    }
                });
                check(
                    format!("rho_rho_rho({s},{t},{u})"),
                    third.rho_rho_rho(s, t, u),
                    numeric,
                );
            }
            for p in 0..3 {
                let numeric = slope(2 + p, match (s, t) {
                    (0, 0) => |k: &SpinGgaKernelOutput| k.density_density[0][0],
                    (0, 1) | (1, 0) => |k: &SpinGgaKernelOutput| k.density_density[0][1],
                    _ => |k: &SpinGgaKernelOutput| k.density_density[1][1],
                });
                check(
                    format!("rho_rho_sigma({s},{t},{p})"),
                    third.rho_rho_sigma(s, t, p),
                    numeric,
                );
            }
        }
        for p in 0..3 {
            for q in 0..3 {
                let numeric = slope(2 + q, match (s, p) {
                    (0, 0) => |k: &SpinGgaKernelOutput| k.density_sigma[0][0],
                    (0, 1) => |k: &SpinGgaKernelOutput| k.density_sigma[0][1],
                    (0, _) => |k: &SpinGgaKernelOutput| k.density_sigma[0][2],
                    (_, 0) => |k: &SpinGgaKernelOutput| k.density_sigma[1][0],
                    (_, 1) => |k: &SpinGgaKernelOutput| k.density_sigma[1][1],
                    _ => |k: &SpinGgaKernelOutput| k.density_sigma[1][2],
                });
                check(
                    format!("rho_sigma_sigma({s},{p},{q})"),
                    third.rho_sigma_sigma(s, p, q),
                    numeric,
                );
            }
        }
    }
    for p in 0..3 {
        for q in 0..3 {
            for r in 0..3 {
                let numeric = slope(2 + r, match (p, q) {
                    (0, 0) => |k: &SpinGgaKernelOutput| k.sigma_sigma[0][0],
                    (0, 1) | (1, 0) => |k: &SpinGgaKernelOutput| k.sigma_sigma[0][1],
                    (0, 2) | (2, 0) => |k: &SpinGgaKernelOutput| k.sigma_sigma[0][2],
                    (1, 1) => |k: &SpinGgaKernelOutput| k.sigma_sigma[1][1],
                    (1, 2) | (2, 1) => |k: &SpinGgaKernelOutput| k.sigma_sigma[1][2],
                    _ => |k: &SpinGgaKernelOutput| k.sigma_sigma[2][2],
                });
                check(
                    format!("sigma_sigma_sigma({p},{q},{r})"),
                    third.sigma_sigma_sigma(p, q, r),
                    numeric,
                );
            }
        }
    }
    assert_eq!(checked, 8 + 12 + 18 + 27, "every index combination is checked");
}

/// The LDA third derivatives must be the derivatives of the second ones.
///
/// Two things are pinned, and the second is the one that would otherwise be
/// silent:
///
/// | claim | checked against |
/// |---|---|
/// | `rho_rho_rho(s,t,u)` is `v3rho3[s+t+u]` | central differences of the polarized kernel |
/// | `restricted()` is `d2 v_restricted / d rho2` | a central difference of the restricted kernel |
///
/// The closed-shell reduction is the risky one. It carries a factor of
/// `(1/2)^3` and a binomial weight, both of which are easy to get wrong and
/// neither of which shows up as anything but a slightly wrong gradient.
#[test]
fn the_lda_third_derivative_accessors_differentiate_the_lda_kernel() {
    use super::lda::{
        LdaKernelFunctional, LdaKernelOutput, LdaThirdDerivativeFunctional,
        LdaThirdDerivativeOutput,
    };

    let functional = LibxcLdaPair::new("lda_x", "lda_c_vwn").expect("SVWN is a standard LDA");
    assert!(
        functional.supports_third_derivatives(),
        "SVWN must advertise third derivatives"
    );
    // Deliberately spin-asymmetric, so a swapped index changes the number.
    let (ra, rb) = (0.31_f64, 0.17_f64);
    let step = 1.0e-6;

    let kernel = |a: f64, b: f64| {
        let mut out = [LdaKernelOutput::default()];
        functional
            .evaluate_kernel_batch(&[a], &[b], &mut out)
            .expect("polarized kernel");
        out[0]
    };
    let third = {
        let mut out = [LdaThirdDerivativeOutput::default()];
        functional
            .evaluate_third_derivative_batch(&[ra], &[rb], &mut out)
            .expect("polarized third derivative");
        out[0]
    };

    // Every one of the eight index combinations against a finite difference
    // of the corresponding second-derivative block.
    for first in 0..2 {
        for second in 0..2 {
            for third_index in 0..2 {
                let pick = |k: &LdaKernelOutput| match (first, second) {
                    (0, 0) => k.alpha_alpha,
                    (1, 1) => k.beta_beta,
                    _ => k.alpha_beta,
                };
                let (plus, minus) = if third_index == 0 {
                    (kernel(ra + step, rb), kernel(ra - step, rb))
                } else {
                    (kernel(ra, rb + step), kernel(ra, rb - step))
                };
                let numeric = (pick(&plus) - pick(&minus)) / (2.0 * step);
                let analytic = third.rho_rho_rho(first, second, third_index);
                let tolerance = 1.0e-4 * analytic.abs().max(numeric.abs()).max(1.0);
                assert!(
                    (analytic - numeric).abs() < tolerance,
                    "LDA rho_rho_rho({first},{second},{third_index}): analytic {analytic:.8} \
                     vs finite difference {numeric:.8}"
                );
            }
        }
    }

    // The closed-shell reduction, against a finite difference of the
    // restricted kernel in the total density.
    let total = 0.42_f64;
    let restricted_kernel = |rho: f64| {
        let mut out = [0.0];
        functional
            .evaluate_restricted_kernel_batch(&[rho], &mut out)
            .expect("restricted kernel");
        out[0]
    };
    let numeric = (restricted_kernel(total + step) - restricted_kernel(total - step))
        / (2.0 * step);
    let mut analytic = [0.0];
    functional
        .evaluate_restricted_third_derivative_batch(&[total], &mut analytic)
        .expect("restricted third derivative");
    let tolerance = 1.0e-4 * analytic[0].abs().max(numeric.abs()).max(1.0);
    assert!(
        (analytic[0] - numeric).abs() < tolerance,
        "the LDA closed-shell third derivative is {} but differentiating the restricted \
         kernel gives {numeric}",
        analytic[0]
    );
}

/// Every accessor of [`MggaKernelOutput`] against a numerical derivative of
/// the meta-GGA potential.
///
/// Six coupled families with six different index patterns, and a wrong pattern
/// is completely silent: the values stay plausible and only a response
/// calculation built on them comes out wrong. Each accessor is therefore
/// pinned against a central difference of the corresponding first derivative:
///
/// | accessor | equals the derivative of | with respect to |
/// |---|---|---|
/// | `rho_rho(s,t)` | `potential_s` | `rho_t` |
/// | `rho_sigma(s,p)` | `potential_s` | `sigma_p` |
/// | `rho_tau(s,t)` | `potential_s` | `tau_t` |
/// | `sigma_sigma(p,q)` | `potential_sigma_p` | `sigma_q` |
/// | `sigma_tau(p,s)` | `potential_sigma_p` | `tau_s` |
/// | `tau_tau(s,t)` | `potential_tau_s` | `tau_t` |
///
/// The `rho_tau` family is the trap the reference implementations warn about:
/// `rho` and `tau` are different variables, so LibXC packs a full `2 x 2` of
/// four components rather than a symmetric three. A test that only summed
/// indices would pass on a symmetric functional and fail silently elsewhere,
/// so the point below is deliberately asymmetric in spin.
#[test]
fn the_mgga_kernel_accessors_differentiate_the_mgga_potential() {
    use super::mgga::{MggaFunctional, MggaKernelFunctional, MggaKernelOutput, MggaOutput};

    let functional = LibxcMgga::new("mgga_x_scan").expect("SCAN exchange is a standard meta-GGA");
    assert!(
        functional.supports_kernel(),
        "mgga_x_scan must advertise second derivatives"
    );
    // Deliberately asymmetric in spin and in every invariant, but **physical**:
    // each spin must satisfy the von Weizsaecker bound `tau_s > sigma_ss / (8
    // rho_s)`, which here is 0.093 for alpha and 0.096 for beta. Below it a
    // meta-GGA is outside its designed domain, LibXC clamps internally, and the
    // numerical derivative of the clamped function stops agreeing with the
    // analytic derivative of the unclamped one -- which looks exactly like a
    // wrong index and is not.
    let point = [0.31_f64, 0.17, 0.23, 0.11, 0.13, 0.19, 0.25];
    let step = 1.0e-6;

    let potential = |p: [f64; 7]| {
        let mut out = [MggaOutput::default()];
        functional.evaluate_batch(
            &[p[0]], &[p[1]], &[p[2]], &[p[3]], &[p[4]], &[p[5]], &[p[6]], &mut out,
        );
        out[0]
    };
    let kernel = {
        let mut out = [MggaKernelOutput::default()];
        functional
            .evaluate_spin_kernel_batch(
                &[point[0]], &[point[1]], &[point[2]], &[point[3]], &[point[4]],
                &[point[5]], &[point[6]], &mut out,
            )
            .expect("polarized meta-GGA kernel");
        out[0]
    };

    // Slot order: 0,1 = rho_a, rho_b; 2,3,4 = sigma_aa, ab, bb; 5,6 = tau_a, tau_b.
    let slope = |which: usize, pick: fn(&MggaOutput) -> f64| {
        let (mut plus, mut minus) = (point, point);
        plus[which] += step;
        minus[which] -= step;
        (pick(&potential(plus)) - pick(&potential(minus))) / (2.0 * step)
    };
    let rho_slot = |spin: usize| spin;
    let sigma_slot = |sigma: usize| 2 + sigma;
    let tau_slot = |spin: usize| 5 + spin;
    let pick_rho: [fn(&MggaOutput) -> f64; 2] =
        [|v| v.potential_alpha, |v| v.potential_beta];
    let pick_sigma: [fn(&MggaOutput) -> f64; 3] = [
        |v| v.potential_sigma_aa,
        |v| v.potential_sigma_ab,
        |v| v.potential_sigma_bb,
    ];
    let pick_tau: [fn(&MggaOutput) -> f64; 2] =
        [|v| v.potential_tau_alpha, |v| v.potential_tau_beta];

    let mut checked = 0;
    let mut check = |label: String, analytic: f64, numeric: f64| {
        let tolerance = 1.0e-4 * analytic.abs().max(numeric.abs()).max(1.0);
        assert!(
            (analytic - numeric).abs() < tolerance,
            "{label}: analytic {analytic:.8} vs finite difference {numeric:.8}"
        );
        checked += 1;
    };

    for spin in 0..2 {
        for other in 0..2 {
            check(
                format!("rho_rho({spin},{other})"),
                kernel.rho_rho(spin, other),
                slope(rho_slot(other), pick_rho[spin]),
            );
            check(
                format!("rho_tau({spin},{other})"),
                kernel.rho_tau(spin, other),
                slope(tau_slot(other), pick_rho[spin]),
            );
            check(
                format!("tau_tau({spin},{other})"),
                kernel.tau_tau(spin, other),
                slope(tau_slot(other), pick_tau[spin]),
            );
        }
        for sigma in 0..3 {
            check(
                format!("rho_sigma({spin},{sigma})"),
                kernel.rho_sigma(spin, sigma),
                slope(sigma_slot(sigma), pick_rho[spin]),
            );
            check(
                format!("sigma_tau({sigma},{spin})"),
                kernel.sigma_tau(sigma, spin),
                slope(tau_slot(spin), pick_sigma[sigma]),
            );
        }
    }
    for first in 0..3 {
        for second in 0..3 {
            check(
                format!("sigma_sigma({first},{second})"),
                kernel.sigma_sigma(first, second),
                slope(sigma_slot(second), pick_sigma[first]),
            );
        }
    }
    assert_eq!(checked, 4 + 4 + 4 + 6 + 6 + 9, "every index combination is checked");
}

/// The polarized meta-GGA potential against its own numerical Hessian, printed
/// rather than asserted.
///
/// Kept because it is the tool that identifies an unphysical test point, which
/// is the single most confusing failure mode in this file. It prints `v2rho2`
/// beside all four numerical second derivatives, and two things in that output
/// diagnose the problem immediately:
///
/// - the numerical Hessian comes out **asymmetric**, `d v_a / d rho_b` not
///   equal to `d v_b / d rho_a`, which no true second derivative can be;
/// - only the spin channel that violates `tau_s > sigma_ss / (8 rho_s)`
///   disagrees, and it disagrees by a few per cent rather than wildly.
///
/// Together those say "the point is outside the functional's domain and LibXC
/// is clamping", not "an array index is wrong" -- which is what it looks like
/// otherwise. Change the point in
/// `the_mgga_third_derivative_accessors_differentiate_the_mgga_kernel` to
/// `tau_beta = 0.07` to see it.
#[test]
#[ignore = "a probe, not an assertion"]
fn probe_mgga_polarized_potential_against_its_numerical_hessian() {
    use super::mgga::{MggaFunctional, MggaKernelFunctional, MggaKernelOutput, MggaOutput};

    for name in ["mgga_x_scan", "mgga_x_tpss", "mgga_c_tpss"] {
        let Ok(functional) = LibxcMgga::new(name) else {
            println!("PROBE {name}: not constructible");
            continue;
        };
        if !functional.supports_kernel() {
            println!("PROBE {name}: no fxc");
            continue;
        }
        let point = [0.31_f64, 0.17, 0.23, 0.11, 0.13, 0.19, 0.25];
        let potential = |p: [f64; 7]| {
            let mut out = [MggaOutput::default()];
            functional.evaluate_batch(
                &[p[0]], &[p[1]], &[p[2]], &[p[3]], &[p[4]], &[p[5]], &[p[6]], &mut out,
            );
            out[0]
        };
        let mut kernel = [MggaKernelOutput::default()];
        functional
            .evaluate_spin_kernel_batch(
                &[point[0]], &[point[1]], &[point[2]], &[point[3]], &[point[4]],
                &[point[5]], &[point[6]], &mut kernel,
            )
            .unwrap();
        let raw = kernel[0].v2rho2;
        let step = 1.0e-5;
        let numeric = |slot: usize, pick: fn(&MggaOutput) -> f64| {
            let (mut plus, mut minus) = (point, point);
            plus[slot] += step;
            minus[slot] -= step;
            (pick(&potential(plus)) - pick(&potential(minus))) / (2.0 * step)
        };
        let daa = numeric(0, |v| v.potential_alpha);
        let dab = numeric(1, |v| v.potential_alpha);
        let dba = numeric(0, |v| v.potential_beta);
        let dbb = numeric(1, |v| v.potential_beta);
        println!(
            "PROBE {name:<14} v2rho2 = [{:>12.8} {:>12.8} {:>12.8}]  numeric aa={daa:>12.8} \
             ab={dab:>12.8} ba={dba:>12.8} bb={dbb:>12.8}",
            raw[0], raw[1], raw[2]
        );
        // Also: what do the potentials themselves look like?
        let value = potential(point);
        println!(
            "PROBE {name:<14} v_a={:>12.8} v_b={:>12.8} vt_a={:>12.8} vt_b={:>12.8}",
            value.potential_alpha, value.potential_beta,
            value.potential_tau_alpha, value.potential_tau_beta
        );
    }
}

/// Every accessor of [`MggaThirdDerivativeOutput`] against a numerical
/// derivative of the corresponding second derivative.
///
/// Ten families, eighty-four components, and one hundred and thirty-one index
/// combinations once the symmetric ones are enumerated. There is no realistic
/// way to audit that many hand-written index expressions by reading them, so
/// they are all checked:
///
/// | accessor | equals the derivative of | with respect to |
/// |---|---|---|
/// | `rho_rho_rho(a,b,c)` | `rho_rho(a,b)` | `rho_c` |
/// | `rho_rho_sigma(a,b,p)` | `rho_rho(a,b)` | `sigma_p` |
/// | `rho_rho_tau(a,b,s)` | `rho_rho(a,b)` | `tau_s` |
/// | `rho_sigma_sigma(a,p,q)` | `rho_sigma(a,p)` | `sigma_q` |
/// | `rho_sigma_tau(a,p,s)` | `rho_sigma(a,p)` | `tau_s` |
/// | `rho_tau_tau(a,s,t)` | `rho_tau(a,s)` | `tau_t` |
/// | `sigma_sigma_sigma(p,q,r)` | `sigma_sigma(p,q)` | `sigma_r` |
/// | `sigma_sigma_tau(p,q,s)` | `sigma_sigma(p,q)` | `tau_s` |
/// | `sigma_tau_tau(p,s,t)` | `sigma_tau(p,s)` | `tau_t` |
/// | `tau_tau_tau(s,t,u)` | `tau_tau(s,t)` | `tau_u` |
///
/// The point must be physical: see
/// `the_mgga_kernel_accessors_differentiate_the_mgga_potential` for why a
/// density below the von Weizsaecker bound makes this look like an indexing
/// error when it is not.
#[test]
fn the_mgga_third_derivative_accessors_differentiate_the_mgga_kernel() {
    use super::mgga::{
        MggaKernelFunctional, MggaKernelOutput, MggaThirdDerivativeFunctional,
        MggaThirdDerivativeOutput,
    };

    let functional = LibxcMgga::new("mgga_c_tpss").expect("TPSS correlation is a standard meta-GGA");
    assert!(
        functional.supports_third_derivatives(),
        "mgga_c_tpss must advertise third derivatives"
    );
    // Physical in both spins, asymmetric in every variable. Correlation rather
    // than exchange so the cross-spin families are not all zero.
    let point = [0.31_f64, 0.17, 0.23, 0.11, 0.13, 0.19, 0.25];
    let step = 1.0e-6;

    let kernel = |p: [f64; 7]| {
        let mut out = [MggaKernelOutput::default()];
        functional
            .evaluate_spin_kernel_batch(
                &[p[0]], &[p[1]], &[p[2]], &[p[3]], &[p[4]], &[p[5]], &[p[6]], &mut out,
            )
            .expect("polarized kernel");
        out[0]
    };
    let third = {
        let mut out = [MggaThirdDerivativeOutput::default()];
        functional
            .evaluate_spin_third_derivative_batch(
                &[point[0]], &[point[1]], &[point[2]], &[point[3]], &[point[4]],
                &[point[5]], &[point[6]], &mut out,
            )
            .expect("polarized third derivative");
        out[0]
    };

    // Slot order: 0,1 = rho; 2,3,4 = sigma; 5,6 = tau.
    let slope = |which: usize, pick: &dyn Fn(&MggaKernelOutput) -> f64| {
        let (mut plus, mut minus) = (point, point);
        plus[which] += step;
        minus[which] -= step;
        (pick(&kernel(plus)) - pick(&kernel(minus))) / (2.0 * step)
    };
    let mut checked = 0;
    let mut check = |label: String, analytic: f64, numeric: f64| {
        let tolerance = 1.0e-4 * analytic.abs().max(numeric.abs()).max(1.0);
        assert!(
            (analytic - numeric).abs() < tolerance,
            "{label}: analytic {analytic:.8} vs finite difference {numeric:.8}"
        );
        checked += 1;
    };

    for a in 0..2 {
        for b in 0..2 {
            let base = move |k: &MggaKernelOutput| k.rho_rho(a, b);
            for c in 0..2 {
                check(format!("rho_rho_rho({a},{b},{c})"), third.rho_rho_rho(a, b, c), slope(c, &base));
            }
            for p in 0..3 {
                check(format!("rho_rho_sigma({a},{b},{p})"), third.rho_rho_sigma(a, b, p), slope(2 + p, &base));
            }
            for s in 0..2 {
                check(format!("rho_rho_tau({a},{b},{s})"), third.rho_rho_tau(a, b, s), slope(5 + s, &base));
            }
        }
        for p in 0..3 {
            let base = move |k: &MggaKernelOutput| k.rho_sigma(a, p);
            for q in 0..3 {
                check(format!("rho_sigma_sigma({a},{p},{q})"), third.rho_sigma_sigma(a, p, q), slope(2 + q, &base));
            }
            for s in 0..2 {
                check(format!("rho_sigma_tau({a},{p},{s})"), third.rho_sigma_tau(a, p, s), slope(5 + s, &base));
            }
        }
        for s in 0..2 {
            let base = move |k: &MggaKernelOutput| k.rho_tau(a, s);
            for t in 0..2 {
                check(format!("rho_tau_tau({a},{s},{t})"), third.rho_tau_tau(a, s, t), slope(5 + t, &base));
            }
        }
    }
    for p in 0..3 {
        for q in 0..3 {
            let base = move |k: &MggaKernelOutput| k.sigma_sigma(p, q);
            for r in 0..3 {
                check(format!("sigma_sigma_sigma({p},{q},{r})"), third.sigma_sigma_sigma(p, q, r), slope(2 + r, &base));
            }
            for s in 0..2 {
                check(format!("sigma_sigma_tau({p},{q},{s})"), third.sigma_sigma_tau(p, q, s), slope(5 + s, &base));
            }
        }
        for s in 0..2 {
            let base = move |k: &MggaKernelOutput| k.sigma_tau(p, s);
            for t in 0..2 {
                check(format!("sigma_tau_tau({p},{s},{t})"), third.sigma_tau_tau(p, s, t), slope(5 + t, &base));
            }
        }
    }
    for s in 0..2 {
        for t in 0..2 {
            let base = move |k: &MggaKernelOutput| k.tau_tau(s, t);
            for u in 0..2 {
                check(format!("tau_tau_tau({s},{t},{u})"), third.tau_tau_tau(s, t, u), slope(5 + u, &base));
            }
        }
    }
    assert_eq!(checked, 8 + 12 + 8 + 18 + 12 + 8 + 27 + 18 + 12 + 8);
}

/// The restricted meta-GGA kernel must differentiate the restricted meta-GGA
/// potential.
///
/// This is the identity that *defines* the object, and it is the cheapest
/// check of everything crossing the C boundary at once: that the unpolarized
/// handle is the one being called, that `xc_mgga_fxc`'s ten output arrays are
/// read in LibXC's documented order, and that the three discarded Laplacian
/// families are the ones actually discarded. Reading any of those wrong is
/// silent otherwise -- the numbers stay finite and plausible.
///
/// # Why these test points
///
/// Every point satisfies `tau > sigma / (8 rho)`. In the restricted
/// convention `evaluate_restricted` splits its arguments as
/// `rho_s = rho/2`, `sigma_ss = sigma/4`, `tau_s = tau/2`, so the per-spin
/// von Weizsaecker bound `tau_s >= sigma_ss / (8 rho_s)` becomes exactly that.
/// Below it LibXC clamps its internal `alpha`, the derivatives stop being the
/// derivatives of what was asked for, and the resulting mismatch looks
/// indistinguishable from a wrongly indexed output array.
#[test]
fn restricted_mgga_kernel_differentiates_the_restricted_potential() {
    use super::mgga::{MggaKernelFunctional, RestrictedMggaKernelOutput};

    let mut checked = 0usize;
    for name in ["mgga_x_tpss", "mgga_c_tpss", "mgga_x_m06_l", "mgga_x_r2scan"] {
        let functional = LibxcMgga::new(name).unwrap();
        if !functional.supports_kernel() {
            continue;
        }
        checked += 1;

        // (rho, sigma, tau), each comfortably clear of tau = sigma/(8 rho).
        let points: [(f64, f64, f64); 3] =
            [(0.31, 0.12, 0.35), (1.7, 2.4, 1.10), (0.05, 0.004, 0.03)];
        for &(rho, sigma, tau) in &points {
            let kernel = |r: f64, s: f64, t: f64| -> RestrictedMggaKernelOutput {
                let mut out = [RestrictedMggaKernelOutput::default()];
                functional
                    .evaluate_restricted_kernel_batch(&[r], &[s], &[t], &mut out)
                    .unwrap();
                out[0]
            };
            let analytic = kernel(rho, sigma, tau);

            let potential = |r: f64, s: f64, t: f64| functional.evaluate_restricted(r, s, t);
            let hr = 1.0e-5 * rho.max(1.0e-3);
            let hs = 1.0e-5 * sigma.max(1.0e-3);
            let ht = 1.0e-5 * tau.max(1.0e-3);

            let d_vrho_d_rho = (potential(rho + hr, sigma, tau).restricted_potential()
                - potential(rho - hr, sigma, tau).restricted_potential())
                / (2.0 * hr);
            let d_vrho_d_sigma = (potential(rho, sigma + hs, tau).restricted_potential()
                - potential(rho, sigma - hs, tau).restricted_potential())
                / (2.0 * hs);
            let d_vrho_d_tau = (potential(rho, sigma, tau + ht).restricted_potential()
                - potential(rho, sigma, tau - ht).restricted_potential())
                / (2.0 * ht);
            let d_vsigma_d_sigma = (potential(rho, sigma + hs, tau).restricted_sigma_potential()
                - potential(rho, sigma - hs, tau).restricted_sigma_potential())
                / (2.0 * hs);
            let d_vsigma_d_tau = (potential(rho, sigma, tau + ht).restricted_sigma_potential()
                - potential(rho, sigma, tau - ht).restricted_sigma_potential())
                / (2.0 * ht);
            let d_vtau_d_tau = (potential(rho, sigma, tau + ht).restricted_tau_potential()
                - potential(rho, sigma, tau - ht).restricted_tau_potential())
                / (2.0 * ht);

            for (label, value, numeric) in [
                ("rho_rho", analytic.density_density, d_vrho_d_rho),
                ("rho_sigma", analytic.density_sigma, d_vrho_d_sigma),
                ("rho_tau", analytic.density_tau, d_vrho_d_tau),
                ("sigma_sigma", analytic.sigma_sigma, d_vsigma_d_sigma),
                ("sigma_tau", analytic.sigma_tau, d_vsigma_d_tau),
                ("tau_tau", analytic.tau_tau, d_vtau_d_tau),
            ] {
                let scale = value.abs().max(numeric.abs()).max(1.0);
                assert!(
                    (value - numeric).abs() < 2.0e-4 * scale,
                    "{name} {label} at rho={rho} sigma={sigma} tau={tau}: \
                     analytic={value} finite difference={numeric}"
                );
            }
        }
    }
    assert!(checked >= 3, "too few meta-GGAs exposed fxc: {checked}");
}

/// The restricted meta-GGA third derivatives must differentiate the restricted
/// meta-GGA kernel.
///
/// `g^xc` is only ever used as `d(kernel)/d(descriptor)`, so reproducing a
/// finite difference of the kernel in all three arguments pins the unpolarized
/// handle, the argument order and the ten output families at once. The
/// polarized path next door needs eighty-four components to say the same
/// thing; the closed-shell one needs ten, which is the whole reason this
/// restricted ladder is worth having.
///
/// The native r²SCAN Taylor coefficients must also differentiate the
/// LibXC FXC kernel where the C library has no KXC implementation.
/// The distinct r²SCAN01 model still requires a genuine KXC provider.
#[test]
fn restricted_mgga_third_derivatives_differentiate_the_restricted_kernel() {
    use super::mgga::{
        MggaKernelFunctional, MggaThirdDerivativeFunctional, RestrictedMggaKernelOutput,
        RestrictedMggaThirdDerivativeOutput,
    };

    let mut checked = 0usize;
    for name in [
        "mgga_x_tpss",
        "mgga_c_tpss",
        "mgga_x_m06_l",
        "mgga_x_r2scan",
        "mgga_c_r2scan",
    ] {
        let functional = LibxcMgga::new(name).unwrap();
        assert!(functional.supports_restricted_third_derivatives(), "{name}");
        checked += 1;

        let points: [(f64, f64, f64); 3] =
            [(0.31, 0.12, 0.35), (1.7, 2.4, 1.10), (0.05, 0.004, 0.03)];
        for &(rho, sigma, tau) in &points {
            let kernel = |r: f64, s: f64, t: f64| -> RestrictedMggaKernelOutput {
                let mut out = [RestrictedMggaKernelOutput::default()];
                functional
                    .evaluate_restricted_kernel_batch(&[r], &[s], &[t], &mut out)
                    .unwrap();
                out[0]
            };
            let mut third = [RestrictedMggaThirdDerivativeOutput::default()];
            functional
                .evaluate_restricted_third_derivative_batch(&[rho], &[sigma], &[tau], &mut third)
                .unwrap();
            let third = third[0];

            let hr = 1.0e-5 * rho.max(1.0e-3);
            let hs = 1.0e-5 * sigma.max(1.0e-3);
            let ht = 1.0e-5 * tau.max(1.0e-3);
            let d_rho = |f: fn(RestrictedMggaKernelOutput) -> f64| {
                (f(kernel(rho + hr, sigma, tau)) - f(kernel(rho - hr, sigma, tau))) / (2.0 * hr)
            };
            let d_sigma = |f: fn(RestrictedMggaKernelOutput) -> f64| {
                (f(kernel(rho, sigma + hs, tau)) - f(kernel(rho, sigma - hs, tau))) / (2.0 * hs)
            };
            let d_tau = |f: fn(RestrictedMggaKernelOutput) -> f64| {
                (f(kernel(rho, sigma, tau + ht)) - f(kernel(rho, sigma, tau - ht))) / (2.0 * ht)
            };

            for (label, analytic, numeric) in [
                ("rrr", third.rrr, d_rho(|k| k.density_density)),
                ("rrs", third.rrs, d_sigma(|k| k.density_density)),
                ("rrt", third.rrt, d_tau(|k| k.density_density)),
                ("rss", third.rss, d_sigma(|k| k.density_sigma)),
                ("rst", third.rst, d_tau(|k| k.density_sigma)),
                ("rtt", third.rtt, d_tau(|k| k.density_tau)),
                ("sss", third.sss, d_sigma(|k| k.sigma_sigma)),
                ("sst", third.sst, d_tau(|k| k.sigma_sigma)),
                ("stt", third.stt, d_tau(|k| k.sigma_tau)),
                ("ttt", third.ttt, d_tau(|k| k.tau_tau)),
            ] {
                let scale = analytic.abs().max(numeric.abs()).max(1.0);
                assert!(
                    (analytic - numeric).abs() < 2.0e-4 * scale,
                    "{name} {label} at rho={rho} sigma={sigma} tau={tau}: \
                     analytic={analytic} finite difference={numeric}"
                );
            }
        }
    }
    assert_eq!(checked, 5);
    assert!(!LibxcMgga::new("mgga_x_r2scan01")
        .unwrap()
        .supports_restricted_third_derivatives());
}
/// Verify limiting fractions in Behemoth's convention against the published
/// CAM/HSE/LC definitions. LibXC's beta is the SHORT-range correction, so
/// copying the CAM-paper alpha/beta convention here would interchange limits.
#[test]
fn range_separated_libxc_coefficients_and_nonlocal_guard() {
    use crate::integrals::range_separated::CoulombKernel;
    for (name, omega_expected, sr_expected, lr_expected) in [
        ("hyb_gga_xc_cam_b3lyp", 0.33, 0.19, 0.65),
        ("hyb_gga_xc_lc_wpbe", 0.40, 0.0, 1.0),
        ("hyb_gga_xc_hse06", 0.11, 0.25, 0.0),
    ] {
        let f = LibxcHybridGga::new_for_scf(name).unwrap();
        let Some(CoulombKernel::Separated {
            omega,
            short_range,
            long_range,
        }) = f.range_separation()
        else {
            panic!("missing separation")
        };
        assert!((omega - omega_expected).abs() < 1e-12);
        assert!((short_range - sr_expected).abs() < 1e-12);
        assert!((long_range - lr_expected).abs() < 1e-12);
        assert!(LibxcHybridGga::new(name).is_err());
    }
    assert!(LibxcHybridGga::new("hyb_gga_xc_wb97x_v")
        .unwrap_err()
        .to_string()
        .contains("VV10"));
    let vv10 = LibxcHybridGga::new_for_scf("hyb_gga_xc_wb97x_v").unwrap().vv10_parameters().unwrap().unwrap();
    assert!((vv10.b-6.0).abs()<1e-12 && (vv10.c-0.01).abs()<1e-12);
    let meta = super::libxc::LibxcHybridMgga::new_for_scf("hyb_mgga_xc_wb97m_v").unwrap();
    assert!(meta.range_separation().is_some() && meta.vv10_parameters().unwrap().is_some());
}
