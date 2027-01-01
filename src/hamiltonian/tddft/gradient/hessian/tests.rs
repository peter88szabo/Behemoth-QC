//! Independent tests of singlet state derivatives in Hartree atomic units.
//! Use asymmetric water with a small *fixed*, unpruned quadrature. A
//! derivative of the same discretized functional is tested, not convergence
//! to the basis or grid limit. End-to-end cc-pVDZ checks are documented
//! separately. Each difference uses new molecules and fresh SCF solutions.

mod degenerate;
mod iterative;
mod optical;
mod solvent;
mod spin;

use super::super::restricted_kohn_sham_driver::restricted_kohn_sham_excited_state_gradient;
use super::*;
use crate::correlation::dft::{GridPruning, MolecularGridOptions};

/// Off-symmetry RKS water. The step argument is the first H atom's y
/// displacement in bohr. Convert it with the XYZ parser's own inverse
/// scale so file rounding does not bias the finite-difference reference.
fn water(step: f64) -> Molecule {
    Molecule::new(&format!(
        "\
O 0.0000 0.0000 0.1173
H 0.0910 {:.14} -0.4692
H 0.0000 -0.7572 -0.4785",
        0.77 + step * crate::utils::xyzparser::XYZ_BOHR_TO_ANGSTROM
    ))
    .name("singlet_hessian_water")
    .charge(0)
    .multi(1)
    .basis("sto-3g")
}

/// Tight thresholds make the residual force error small compared with
/// a central difference over 0.001 bohr.
fn settings() -> RksOptions {
    RksOptions {
        two_electron_mode: DftTwoElectronMode::Exact,
        grid_response: true,
        verbosity: 0,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-10,
        grid: MolecularGridOptions {
            radial_points: 28,
            angular_points: 50,
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
        ..RksOptions::default()
    }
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
    compare_channel(spec, mode, root, o, source, ExactSpinChannel::Singlet)
}

/// The spin label is part of the target state. A restricted triplet
/// has no electric transition strength, but a permanent dipole can
/// still vary with nuclear coordinates.
fn compare_channel(
    spec: &str,
    mode: ExactResponseMode,
    root: usize,
    o: RksOptions,
    source: crate::hamiltonian::tddft::ResponseIntegralSource,
    channel: ExactSpinChannel,
) -> Result<()> {
    let opts = ExactResponseOptions {
        response_mode: mode,
        spin_channel: channel,
        integral_source: source,
        number_of_roots: Some(root + 1),
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        ..ExactResponseOptions::default()
    };
    let a =
        restricted_kohn_sham_excited_state_hessian(&mut water(0.), &o, &opts, spec, root, true)?;
    if channel == ExactSpinChannel::Triplet {
        assert_eq!(a.gradient.oscillator_strength, 0.);
    }
    let delta = 5e-4;
    let at = |dx| {
        restricted_kohn_sham_excited_state_gradient(
            &mut water(dx),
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
    // pair of lowest singlets of this small basis. Keep both residuals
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

/// Check the total-density factors of the spin-polarized LDA third
/// and fourth derivatives against independently relaxed SVWN forces.
#[test]
fn analytical_singlet_lda_svwn() -> Result<()> {
    check("lda_x+lda_c_vwn", ExactResponseMode::Coupled, 0)
}

/// Exercise another correlation functional with the Euclidean TDA border.
#[test]
fn analytical_singlet_lda_pw_tda() -> Result<()> {
    check("lda_x+lda_c_pw", ExactResponseMode::Tda, 1)
}

/// A pure GGA isolates grid and Hartree curvature in coupled TDDFT.
#[test]
fn analytical_singlet_pbe() -> Result<()> {
    check("gga_x_pbe+gga_c_pbe", ExactResponseMode::Coupled, 0)
}

/// Test both signs of exact exchange in coupled TDDFT.
#[test]
fn analytical_singlet_pbe0() -> Result<()> {
    check("hyb_gga_xc_pbeh", ExactResponseMode::Coupled, 0)
}

/// Test the Euclidean TDA border and a higher, nondegenerate root.
#[test]
fn analytical_singlet_b3lyp_tda() -> Result<()> {
    check("hyb_gga_xc_b3lyp", ExactResponseMode::Tda, 1)
}

/// The fixed-omega kernel and its derivatives must use identical weights.
#[test]
fn analytical_singlet_cam() -> Result<()> {
    check("hyb_gga_xc_cam_b3lyp", ExactResponseMode::Coupled, 0)
}

/// Removing the field right hand sides must leave every nuclear
/// contraction unchanged. Exercise the pure Hessian route separately.
#[test]
fn analytical_singlet_hessian_without_fields() -> Result<()> {
    let opts = ExactResponseOptions {
        number_of_roots: Some(2),
        response_mode: ExactResponseMode::Tda,
        ..ExactResponseOptions::default()
    };
    let run = |ir| {
        restricted_kohn_sham_excited_state_hessian(
            &mut water(0.),
            &settings(),
            &opts,
            "gga_x_pbe+gga_c_pbe",
            0,
            ir,
        )
    };
    let bare = run(false)?;
    let fields = run(true)?;
    assert!(bare.dipole_derivatives.is_none() && fields.dipole_derivatives.is_some());
    assert!(response::maximum(&(bare.hessian - fields.hessian)) < 1e-9);
    Ok(())
}

/// A second independent vector at the target eigenvalue makes the
/// normalization border insufficient. Never discard such directions.
#[test]
fn analytical_singlet_degenerate_block_is_rejected() {
    let zero = Mat::zeros((2, 2));
    let err = response::solve(
        &LinAlg::new(crate::numeric::linalg::Backend::Auto).unwrap(),
        &zero,
        &zero,
        "degenerate root",
    )
    .unwrap_err();
    assert!(err.to_string().contains("singular"));
}

/// Check pure tau-dependent exchange and correlation in full TDDFT.
#[test]
fn analytical_singlet_tau_m06_l() -> Result<()> {
    check("mgga_x_m06_l+mgga_c_m06_l", ExactResponseMode::Coupled, 0)
}

/// Check the iso-orbital interpolation in a higher singlet TDA root.
#[test]
fn analytical_singlet_tau_scan() -> Result<()> {
    check("mgga_x_scan+mgga_c_scan", ExactResponseMode::Tda, 1)
}

/// Check a single-ID global hybrid with tau-dependent correlation.
#[test]
fn analytical_singlet_tau_b1b95() -> Result<()> {
    check("hyb_mgga_xc_b88b95", ExactResponseMode::Coupled, 0)
}

/// Check a two-component global hybrid and the TDA normalization.
#[test]
fn analytical_singlet_tau_m06_2x() -> Result<()> {
    check("hyb_mgga_x_m06_2x+mgga_c_m06_2x", ExactResponseMode::Tda, 0)
}

/// Check short- and long-range Fock derivatives with the tau response.
#[test]
fn analytical_singlet_tau_m11() -> Result<()> {
    check("hyb_mgga_x_m11+mgga_c_m11", ExactResponseMode::Coupled, 0)
}

/// Check the analytical TPSS correlation extension in coupled TDDFT.
#[test]
fn analytical_singlet_tau_tpss() -> Result<()> {
    check("mgga_x_tpss+mgga_c_tpss", ExactResponseMode::Coupled, 0)
}

/// Test the exchange fraction in the LibXC TPSS hybrid.
#[test]
fn analytical_singlet_tau_tpssh() -> Result<()> {
    check("hyb_mgga_xc_tpssh", ExactResponseMode::Tda, 0)
}

/// Check density-dependent beta and exact exchange in revTPSSh.
#[test]
fn analytical_singlet_tau_revtpssh() -> Result<()> {
    check("hyb_mgga_xc_revtpssh", ExactResponseMode::Coupled, 0)
}

/// Check the regularized switch and all four semilocal derivatives on water.
#[test]
fn analytical_singlet_tau_r2scan() -> Result<()> {
    check("mgga_x_r2scan+mgga_c_r2scan", ExactResponseMode::Coupled, 0)
}

/// Test the hybrid r²SCAN0 weights with nonzero exact exchange.
#[test]
fn analytical_singlet_tau_r2scan0() -> Result<()> {
    check("hyb_mgga_xc_r2scan0", ExactResponseMode::Tda, 0)
}

/// MN12-SX has short-range exchange only. Check both exchange derivatives.
#[test]
fn analytical_singlet_tau_mn12_sx() -> Result<()> {
    check(
        "hyb_mgga_x_mn12_sx+mgga_c_mn12_sx",
        ExactResponseMode::Coupled,
        0,
    )
}

/// Check the long-range-only exchange channel with the combined XC handle.
#[test]
fn analytical_singlet_tau_lc_tmlyp() -> Result<()> {
    check("hyb_mgga_xc_lc_tmlyp", ExactResponseMode::Tda, 0)
}

/// Mix LibXC range-separated exchange derivatives with the native r²SCAN correlation.
#[test]
fn analytical_singlet_tau_wr2scan() -> Result<()> {
    check(
        "hyb_mgga_x_wr2scan+mgga_c_r2scan",
        ExactResponseMode::Coupled,
        0,
    )
}

/// Test the hybrid weight also in SCAN's Pauli-coordinate chain rule.
#[test]
fn analytical_singlet_tau_scan0() -> Result<()> {
    check(
        "hyb_mgga_x_scan0+mgga_c_scan",
        ExactResponseMode::Coupled,
        0,
    )
}

/// Check screened M06 exchange and tau correlation under TDA.
#[test]
fn analytical_singlet_tau_m06_sx() -> Result<()> {
    check("hyb_mgga_x_m06_sx+mgga_c_m06_sx", ExactResponseMode::Tda, 0)
}

/// Differentiate a second long-range corrected hybrid in coupled response.
#[test]
fn analytical_singlet_tau_revm11() -> Result<()> {
    check(
        "hyb_mgga_x_revm11+mgga_c_revm11",
        ExactResponseMode::Coupled,
        0,
    )
}

/// Automatic selection is deliberately narrower than the spectrum.
/// The grid must move. The charge and spin sectors may have different
/// availability of high-order functional derivatives.
#[test]
fn analytical_singlet_tau_eligibility() {
    use crate::hamiltonian::tddft::ResponseIntegralSource;
    let mol = water(0.);
    let mut scf = settings();
    let mut opt = ExactResponseOptions::default();
    let can = |s: &RksOptions, o: &ExactResponseOptions, model: &str| {
        supports_restricted_excited_state_hessian(&mol, s, o, model)
    };
    let tau = "mgga_x_r2scan+mgga_c_r2scan";
    assert!(can(&scf, &opt, tau));
    assert!(can(&scf, &opt, "hyb_mgga_x_m11+mgga_c_m11"));
    assert!(!can(&scf, &opt, "mgga_x_r2scan01+mgga_c_r2scan01"));
    assert!(!can(&scf, &opt, "hyb_mgga_xc_wb97m_v"));
    assert!(!can(&scf, &opt, "mgga_x_br89+mgga_c_tpss"));
    scf.grid_response = false;
    assert!(!can(&scf, &opt, tau));
    scf.grid_response = true;
    opt.spin_channel = ExactSpinChannel::Triplet;
    assert!(can(&scf, &opt, tau));
    opt.spin_channel = ExactSpinChannel::Singlet;
    opt.integral_source = ResponseIntegralSource::Fitted {
        auxiliary_basis: "def2-universal-jkfit".into(),
    };
    assert!(can(&scf, &opt, tau));
    assert!(!can(&scf, &opt, "hyb_gga_xc_cam_b3lyp"));
    assert!(!can(&scf, &opt, "hyb_mgga_x_m11+mgga_c_m11"));
}

/// Compare the first two singlet energies in Hartree and their dimensionless
/// oscillator strengths for the explicit dense and iterative input paths.
/// Use the same water orbitals and grid throughout. TPSS checks the tau
/// kernel, M11 also checks a preweighted range-separated exchange operator.
#[test]
fn analytical_singlet_tau_dense_spectrum() -> Result<()> {
    use crate::hamiltonian::tddft::{
        hybrid_mgga_tddft_from_rks, mgga_tddft_from_rks, ExactResponseSolver,
    };
    let scf = settings();
    for spec in ["mgga_x_tpss+mgga_c_tpss", "hyb_mgga_x_m11+mgga_c_m11"] {
        let mut molecule = water(0.);
        let ks = molecule.density_functional_closed_shell_libxc(&scf, spec)?;
        let solve = if spec.starts_with("hyb") {
            hybrid_mgga_tddft_from_rks
        } else {
            mgga_tddft_from_rks
        };
        for response_mode in [ExactResponseMode::Tda, ExactResponseMode::Coupled] {
            let mut run = |solver| {
                solve(
                    &mut molecule,
                    &ks,
                    &scf,
                    spec,
                    ExactResponseOptions {
                        response_mode,
                        solver,
                        number_of_roots: Some(2),
                        davidson_tolerance: 1e-10,
                        ..ExactResponseOptions::default()
                    },
                )
            };
            let dense = run(ExactResponseSolver::Dense)?;
            let iterative = run(ExactResponseSolver::Auto)?;
            assert_eq!(dense.excitation_energies.len(), 2);
            assert_eq!(iterative.excitation_energies.len(), 2);
            for root in 0..2 {
                let de = dense.excitation_energies[root] - iterative.excitation_energies[root];
                let df = dense.oscillator_strengths.as_ref().unwrap()[root]
                    - iterative.oscillator_strengths.as_ref().unwrap()[root];
                assert!(
                    de.abs() < 1e-8 && df.abs() < 1e-8,
                    "{spec} {response_mode:?} root {root} errors {de} Eh and {df}"
                );
            }
        }
    }
    Ok(())
}

/// At any finite separation the restricted H2 determinant has only one
/// occupied spatial orbital. Its density has tau=tau_W at every physical
/// grid site. Test the one-sided derivative of the TPSS correlation clamp
/// with independent nuclear displacements. The second-H z component is the
/// bond curvature (Eh/bohr²), with no mass weighting or external projection.
#[test]
fn analytical_singlet_tau_single_orbital_tpss() -> Result<()> {
    let pair = |step: f64| {
        Molecule::new(&format!(
            "\
H 0 0 0
H 0 0 {:.15}",
            0.755 + step * crate::utils::xyzparser::XYZ_BOHR_TO_ANGSTROM
        ))
        .name("singlet_tau_single_orbital")
        .charge(0)
        .multi(1)
        .basis("cc-pvdz")
    };
    // The 28 x 50 grid used for water places a site almost on the
    // H2 midpoint and gives an unresolved excitation on the z axis.
    // Keep the demanding axial geometry with the 45 x 110 water grid.
    // This verifies the discrete surface, not convergence in grid order.
    let mut scf = settings();
    scf.grid.radial_points = 45;
    scf.grid.angular_points = 110;
    let options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        number_of_roots: Some(3),
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        ..ExactResponseOptions::default()
    };
    for spec in ["mgga_x_revtpss+mgga_c_revtpss", "hyb_mgga_xc_tpssh"] {
        let a = restricted_kohn_sham_excited_state_hessian(
            &mut pair(0.),
            &scf,
            &options,
            spec,
            0,
            true,
        )?;
        let eval = |dx| {
            restricted_kohn_sham_excited_state_gradient(&mut pair(dx), &scf, &options, spec, "", 0)
        };
        let mut d = [0.; 2];
        let mut g = [0.; 2];
        // The tau_W/tau partials vary rapidly near a zero of grad(phi).
        // Remain in the small-step regime of this particular quadrature.
        for (i, h) in [0.00015, 0.000075].into_iter().enumerate() {
            let p = eval(h)?;
            let m = eval(-h)?;
            d[i] = (p.total[1][2] - m.total[1][2]) / (2. * h);
            g[i] = ((p.ground_state_energy - m.ground_state_energy)
                + (p.excitation_energy - m.excitation_energy))
                / (2. * h);
        }
        let h_error = (a.hessian[(5, 5)] - (4. * d[1] - d[0]) / 3.).abs();
        let g_error = (a.gradient.total[1][2] - (4. * g[1] - g[0]) / 3.).abs();
        // Homonuclear H2 cannot acquire a permanent dipole along a stretch.
        let mu = a.dipole_derivatives.unwrap()[(5, 2)].abs();
        eprintln!("{spec} single orbital dH {h_error:.3e}, dG {g_error:.3e}, dipole {mu:.3e}");
        assert!(h_error < 3e-7 && g_error < 1e-7 && mu < 1e-8);
    }
    Ok(())
}

mod cc_pvdz;

#[test]
fn analytical_singlet_fitted_jk_hybrid() -> Result<()> {
    let (o, source) = fitted(true);
    compare("hyb_gga_xc_pbeh", ExactResponseMode::Coupled, 0, o, source)
}
#[test]
fn analytical_singlet_fitted_response() -> Result<()> {
    let (o, source) = fitted(false);
    compare("gga_x_pbe+gga_c_pbe", ExactResponseMode::Tda, 0, o, source)
}

/// A second auxiliary basis changes both the three-centre integrals
/// and their metric. Differentiating both kernels with a single fit
/// would also change the orbital relaxation in this example.
#[test]
fn analytical_singlet_distinct_fitting_domains() -> Result<()> {
    let (o, _) = fitted(true);
    let response = crate::hamiltonian::tddft::ResponseIntegralSource::Fitted {
        auxiliary_basis: "def2-sv(p)-jkfit".to_owned(),
    };
    compare(
        "hyb_gga_xc_pbeh",
        ExactResponseMode::Coupled,
        0,
        o,
        response,
    )
}

/// Select RI-TDDFT with the same fit as the SCF or on a four-centre
/// determinant. The latter must retain the four-centre CPKS operator.
fn fitted(
    reference: bool,
) -> (
    RksOptions,
    crate::hamiltonian::tddft::ResponseIntegralSource,
) {
    let mut o = settings();
    let name = "def2-universal-jkfit";
    if reference {
        o.two_electron_mode = DftTwoElectronMode::Rijk(crate::correlation::rijk::RiJkOptions {
            auxiliary_basis_name: name.to_owned(),
        });
    }
    (
        o,
        crate::hamiltonian::tddft::ResponseIntegralSource::Fitted {
            auxiliary_basis: name.to_owned(),
        },
    )
}

/// Test the odd XC kernel and the even orbital-response constraint.
fn triplet(spec: &str, mode: ExactResponseMode) -> Result<()> {
    compare_channel(
        spec,
        mode,
        0,
        settings(),
        crate::hamiltonian::tddft::ResponseIntegralSource::Exact,
        ExactSpinChannel::Triplet,
    )
}
#[test]
fn analytical_triplet_svwn() -> Result<()> {
    triplet("lda_x+lda_c_vwn", ExactResponseMode::Tda)
}
#[test]
fn analytical_triplet_pbe() -> Result<()> {
    triplet("gga_x_pbe+gga_c_pbe", ExactResponseMode::Coupled)
}
#[test]
fn analytical_triplet_cam() -> Result<()> {
    triplet("hyb_gga_xc_cam_b3lyp", ExactResponseMode::Coupled)
}
#[test]
fn analytical_triplet_m06() -> Result<()> {
    triplet("hyb_mgga_x_m06_2x+mgga_c_m06_2x", ExactResponseMode::Tda)
}
#[test]
fn analytical_triplet_fitted() -> Result<()> {
    let (o, fit) = fitted(true);
    compare_channel(
        "hyb_gga_xc_pbeh",
        ExactResponseMode::Coupled,
        0,
        o,
        fit,
        ExactSpinChannel::Triplet,
    )
}

#[test]
fn analytical_triplet_tpssh() -> Result<()> {
    triplet("hyb_mgga_xc_tpssh", ExactResponseMode::Tda)
}
#[test]
fn analytical_triplet_r2scan() -> Result<()> {
    triplet("mgga_x_r2scan+mgga_c_r2scan", ExactResponseMode::Coupled)
}
