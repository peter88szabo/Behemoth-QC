//! Independent tests with a real doublet, unequal occupied subspaces
//! and both spin-conserving excitation channels.
use super::*;
use crate::hamiltonian::tddft::unrestricted_kohn_sham_excited_state_gradient;
/// Off-symmetry UKS amidogen. The step argument is the first H atom's y
/// displacement in bohr. Convert it with the XYZ parser's own inverse
/// scale so file rounding does not bias the finite-difference reference.
pub(super) fn radical(step: f64) -> Molecule {
    Molecule::new(&format!(
        "\
N 0.0000 0.0000 0.1173
H 0.0910 {:.14} -0.4692
H 0.0000 -0.7572 -0.4785",
        0.77 + step * crate::utils::xyzparser::XYZ_BOHR_TO_ANGSTROM
    ))
    .name("spin_hessian_radical")
    .charge(0)
    .multi(2)
    .basis("sto-3g")
}

/// Compare every element of one Hessian column and dipole-Jacobian row
/// against independently relaxed derivatives. Test translational
/// invariance before any projection of external modes.
fn check(spec: &str, mode: ExactResponseMode, root: usize) -> Result<()> {
    compare(
        spec,
        mode,
        root,
        settings(),
        crate::hamiltonian::tddft::ResponseIntegralSource::Exact,
    )
}

/// Keep the same (possibly distinct) fitting models in all five
/// calculations. The displacements use independent SCFs and Z solves.
fn compare(
    spec: &str,
    mode: ExactResponseMode,
    root: usize,
    o: RksOptions,
    source: crate::hamiltonian::tddft::ResponseIntegralSource,
) -> Result<()> {
    let opts = ExactResponseOptions {
        spin_channel: ExactSpinChannel::Unrestricted,
        response_mode: mode,
        integral_source: source,
        number_of_roots: Some(root + 1),
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        ..ExactResponseOptions::default()
    };
    let a = unrestricted_kohn_sham_excited_state_hessian(
        &mut radical(0.),
        &o,
        &opts,
        spec,
        root,
        true,
    )?;
    let delta = 5e-4;
    let at = |dx| {
        unrestricted_kohn_sham_excited_state_gradient(
            &mut radical(dx),
            &o,
            &opts,
            spec,
            auxiliary(&opts),
            root,
        )
    };
    let hi = at(delta)?;
    let lo = at(-delta)?;
    // Eliminate O(delta^2) truncation, which matters for the close
    // pair of low spin-conserving roots in this small basis. Keep both residuals
    // visible so a step-independent error cannot be mistaken for it.
    let half_hi = at(0.5 * delta)?;
    let half_lo = at(-0.5 * delta)?;
    let mut coarse = 0.0_f64;
    let mut fine = 0.0_f64;
    let mut dh = 0.0_f64;
    let mut dd = 0.0_f64;
    let mut trans = 0.0_f64;
    let dip = a.dipole_derivatives.as_ref().unwrap();
    for x in 0..9 {
        let v = (hi.total[x / 3][x % 3] - lo.total[x / 3][x % 3]) / (2. * delta);
        let half = (half_hi.total[x / 3][x % 3] - half_lo.total[x / 3][x % 3]) / delta;
        coarse = coarse.max((v - a.hessian[(x, 4)]).abs());
        fine = fine.max((half - a.hessian[(x, 4)]).abs());
        let v = (4. * half - v) / 3.;
        let d = a.hessian[(x, 4)] - v;
        dh = dh.max(d.abs());
        if d.abs() > 1e-6 {
            eprintln!("H({x},4) {} vs {v} diff {d}", a.hessian[(x, 4)]);
        }
        for i in 0..3 {
            trans = trans.max((0..3).map(|j| a.hessian[(x, 3 * j + i)]).sum::<f64>().abs());
        }
    }
    for k in 0..3 {
        let v = (hi.dipole.excited_state[k] - lo.dipole.excited_state[k]) / (2. * delta);
        let half = (half_hi.dipole.excited_state[k] - half_lo.dipole.excited_state[k]) / delta;
        let v = (4. * half - v) / 3.;
        dd = dd.max((dip[(4, k)] - v).abs());
    }
    eprintln!("{spec} {mode:?} root {root} H step {coarse:.3e}/{fine:.3e}, max H {dh:.3e}, dipole {dd:.3e}, translation {trans:.3e}, first {:.3e}, eig {:.3e}, CPKS {:.3e}, amplitude {:.3e}",
        a.first_derivative_error,a.root_residual,a.cpks_residual,a.amplitude_residual);
    assert!(a.first_derivative_error < 1e-6 && a.reciprocity_error < 1e-10);
    assert!(trans < 1e-8 && dh < 3e-7 && dd < 3e-7);
    Ok(())
}
#[test]
fn analytical_uks_lda_tda() -> Result<()> {
    check("lda_x+lda_c_vwn", ExactResponseMode::Tda, 0)
}
#[test]
fn analytical_uks_pbe() -> Result<()> {
    check("gga_x_pbe+gga_c_pbe", ExactResponseMode::Coupled, 0)
}
#[test]
fn analytical_uks_pbe0() -> Result<()> {
    // Displaced NH2 at PBE0 is sensitive to small residual rotations.
    // The error is amplified by 1/h in the dipole difference. Converge
    // both spin projectors more tightly, retaining the same comparison
    // tolerances, geometries and differentiation steps as the other UKS tests.
    let mut o = settings();
    o.density_tolerance = 1e-12;
    o.orbital_gradient_tolerance = 1e-12;
    compare(
        "hyb_gga_xc_pbeh",
        ExactResponseMode::Coupled,
        0,
        o,
        crate::hamiltonian::tddft::ResponseIntegralSource::Exact,
    )
}
#[test]
fn analytical_uks_cam() -> Result<()> {
    check("hyb_gga_xc_cam_b3lyp", ExactResponseMode::Coupled, 0)
}
#[test]
fn analytical_uks_m06_2x() -> Result<()> {
    check("hyb_mgga_x_m06_2x+mgga_c_m06_2x", ExactResponseMode::Tda, 0)
}

#[test]
fn analytical_spin_fitted_jk_hybrid() -> Result<()> {
    let (o, source) = fitted(true);
    compare("hyb_gga_xc_pbeh", ExactResponseMode::Coupled, 0, o, source)
}
#[test]
fn analytical_spin_fitted_response() -> Result<()> {
    let (o, source) = fitted(false);
    compare("gga_x_pbe+gga_c_pbe", ExactResponseMode::Tda, 0, o, source)
}

#[test]
fn analytical_uks_tpss() -> Result<()> {
    check("mgga_x_tpss+mgga_c_tpss", ExactResponseMode::Coupled, 0)
}
#[test]
fn analytical_uks_r2scan0() -> Result<()> {
    check("hyb_mgga_xc_r2scan0", ExactResponseMode::Tda, 0)
}
#[test]
fn spin_scan_requires_numerical_state_curvature() {
    // At the NH2 test geometry raw polarized SCAN LXC gives a spurious
    // curvature of order 10^2 Eh/bohr². Both spin channels must decline
    // it *before* starting the analytical solver, even in a full LXC build.
    for spin_channel in [ExactSpinChannel::Unrestricted, ExactSpinChannel::Triplet] {
        let opts = ExactResponseOptions {
            spin_channel,
            ..Default::default()
        };
        for spec in ["mgga_x_scan+mgga_c_scan", "hyb_mgga_x_scan0+mgga_c_scan"] {
            let reason = check_excited_state_hessian(&radical(0.), &settings(), &opts, spec)
                .unwrap_err()
                .to_string();
            assert!(
                reason.contains("unstable") || reason.contains("unavailable"),
                "{reason}"
            );
        }
    }
}
