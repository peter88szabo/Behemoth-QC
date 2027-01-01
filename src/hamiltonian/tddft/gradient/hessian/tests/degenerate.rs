//! Matrix-valued forces and curvatures at an exactly degenerate root.
//! Equal nuclear permutations and the spherical quadrature leave the
//! two lowest states of this equilateral H3+ triangle exactly degenerate.
use super::*;

fn triangle(step: f64) -> Molecule {
    Molecule::new(&format!(
        "\
H {:.15} 0 0
H 0 0.62 0
H 0 0 0.62",
        0.62 + step * crate::utils::xyzparser::XYZ_BOHR_TO_ANGSTROM
    ))
    .name("h3_plus_E")
    .charge(1)
    .multi(1)
    .basis("6-31g")
}

/// The order of the two eigenvalues interchanges at a linear splitting.
/// Compare the analytic slope and curvature to forces from independently
/// relaxed roots on each side. The trace has a smooth Cartesian Hessian
/// and a well-defined dipole Jacobian, including across this crossing.
fn verify_pair(spec: &str, mode: ExactResponseMode, channel: ExactSpinChannel) -> Result<()> {
    let o = settings();
    let mut opt = ExactResponseOptions {
        response_mode: mode,
        spin_channel: channel,
        number_of_roots: Some(2),
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        hessian_solver: StateHessianSolver::Dense,
        ..Default::default()
    };
    let a = degenerate_excited_state_hessian(&mut triangle(0.), &o, &opt, spec, 0, 2, true, None)?;
    let mut dir = [0.; 9];
    dir[0] = 1.;
    let s = a.directional(&dir)?;
    let m = a.centroid();
    eprintln!(
        "{spec} {mode:?} {channel:?} E' slopes and curvatures {s:?}, residuals {:?}",
        a.residuals
    );
    assert!((s[1].0 - s[0].0).abs() > 1e-4);
    let at = |dx, root| {
        restricted_kohn_sham_excited_state_gradient(
            &mut triangle(dx),
            &o,
            &opt,
            spec,
            auxiliary(&opt),
            root,
        )
    };
    let h = 2e-4;
    let mut trace = [0.; 9];
    let mut dip = [0.; 3];
    for i in 0..2 {
        let hi = at(h, i)?;
        let lo = at(-h, 1 - i)?;
        let slope = 0.5 * (hi.total[0][0] + lo.total[0][0]);
        let curv = (hi.total[0][0] - lo.total[0][0]) / (2. * h);
        eprintln!(
            "branch {i} errors {:.5e} {:.5e}",
            slope - s[i].0,
            curv - s[i].1
        );
        assert!((slope - s[i].0).abs() < 2e-6);
        assert!((curv - s[i].1).abs() < 2e-6);
        for j in 0..9 {
            trace[j] += (hi.total[j / 3][j % 3] - lo.total[j / 3][j % 3]) / (4. * h);
        }
        for j in 0..3 {
            dip[j] += (hi.dipole.excited_state[j] - lo.dipole.excited_state[j]) / (4. * h);
        }
    }
    for j in 0..9 {
        assert!((trace[j] - m.hessian[(0, j)]).abs() < 2e-6);
    }
    for j in 0..3 {
        assert!((dip[j] - m.dipole_derivatives.as_ref().unwrap()[(0, j)]).abs() < 2e-6);
    }
    opt.hessian_solver = StateHessianSolver::MatrixFree;
    let b = degenerate_excited_state_hessian(&mut triangle(0.), &o, &opt, spec, 0, 2, true, None)?;
    for v in [
        dir,
        [0.25, 0.12, -0.5, 0.1, -0.8, 0.02, 0.2, 0.7, -0.2],
        [1., 0., 0., 0., 1., 0., 0., 0., 1.],
    ] {
        for ((x, y), (p, q)) in a.directional(&v)?.iter().zip(b.directional(&v)?) {
            assert!(
                (x - p).abs() < 1e-8 && (y - q).abs() < 1e-8,
                "dense {x} {y} MF {p} {q}"
            );
        }
    }
    Ok(())
}

#[test]
fn h3_lda_tda_degenerate() -> Result<()> {
    verify_pair(
        "lda_x+lda_c_vwn",
        ExactResponseMode::Tda,
        ExactSpinChannel::Singlet,
    )
}
#[test]
fn h3_pbe_degenerate() -> Result<()> {
    verify_pair(
        "gga_x_pbe+gga_c_pbe",
        ExactResponseMode::Coupled,
        ExactSpinChannel::Singlet,
    )
}
#[test]
fn h3_triplet_degenerate() -> Result<()> {
    verify_pair(
        "hyb_gga_xc_pbeh",
        ExactResponseMode::Coupled,
        ExactSpinChannel::Triplet,
    )
}

#[test]
fn incomplete_and_split_spaces_are_rejected() {
    let o = settings();
    let opts = ExactResponseOptions {
        number_of_roots: Some(1),
        ..Default::default()
    };
    let spec = "lda_x+lda_c_vwn";
    let err =
        restricted_kohn_sham_excited_state_hessian(&mut triangle(0.), &o, &opts, spec, 0, false)
            .err()
            .unwrap()
            .to_string();
    assert!(err.contains("unresolved"), "{err}");
    let err = degenerate_excited_state_hessian(&mut water(0.), &o, &opts, spec, 0, 2, false, None)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("are split"), "{err}");
}

/// The two components of a Pi root of a linear radical stay degenerate
/// under bond extension. This exercises the equal-slope second diagonalization,
/// the UKS normalization border and both spin-resolved density responses.
#[test]
fn nh_spin_degenerate() -> Result<()> {
    use crate::hamiltonian::tddft::unrestricted_kohn_sham_excited_state_gradient;
    let geom = |x: f64| {
        Molecule::new(&format!(
            "\
N 0 0 0
H 0 0 {:.15}",
            1.04 + x * crate::utils::xyzparser::XYZ_BOHR_TO_ANGSTROM
        ))
        .name("nh_degenerate")
        .charge(0)
        .multi(3)
        .basis("sto-3g")
    };
    let o = settings();
    let mut opt = ExactResponseOptions {
        response_mode: ExactResponseMode::Tda,
        spin_channel: ExactSpinChannel::Unrestricted,
        number_of_roots: Some(3),
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        hessian_solver: StateHessianSolver::Dense,
        ..Default::default()
    };
    let spec = "gga_x_pbe+gga_c_pbe";
    let first = 0;
    let a = degenerate_excited_state_hessian(&mut geom(0.), &o, &opt, spec, first, 2, true, None)?;
    let v = [0., 0., 0., 0., 0., 1.];
    let dirs = a.directional(&v)?;
    let at = |dx| {
        unrestricted_kohn_sham_excited_state_gradient(
            &mut geom(dx),
            &o,
            &opt,
            spec,
            auxiliary(&opt),
            first,
        )
    };
    let h = 2e-4;
    let hi = at(h)?;
    let lo = at(-h)?;
    let fd = (hi.total[1][2] - lo.total[1][2]) / (2. * h);
    eprintln!("NH triplet reference with Pi excitation, branches {dirs:?}, axial derivative {fd}");
    opt.hessian_solver = StateHessianSolver::MatrixFree;
    let b = degenerate_excited_state_hessian(&mut geom(0.), &o, &opt, spec, first, 2, true, None)?;
    for ((s, c), (p, q)) in dirs.iter().zip(b.directional(&v)?) {
        assert!((s - p).abs() < 2e-8 && (c - q).abs() < 2e-8 && (c - fd).abs() < 2e-6);
    }
    Ok(())
}
