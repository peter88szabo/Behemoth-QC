//! Independent, phase-aligned finite displacements of the TD transition
//! dipole and the CPKS polarizability. Tests derivatives before projecting
//! rotations, choosing a vibrational basis or squaring any intensities.

use super::*;

/// Check one nontrivial displacement in bohr, every optical component and
/// all three rigid translations. The off-axis water geometry splits roots.
/// The field and the transition derivative have different normalization.
fn compare_properties(
    spec: &str,
    mode: ExactResponseMode,
    solver: StateHessianSolver,
) -> Result<()> {
    let opts = ExactResponseOptions {
        response_mode: mode,
        hessian_solver: solver,
        number_of_roots: Some(3),
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        ..Default::default()
    };
    let scf = settings();
    let at = |dx, raman| {
        restricted_kohn_sham_optical_hessian(&mut water(dx), &scf, &opts, spec, 0, raman)
    };
    let central = at(0., true)?;
    let base = central.optics.unwrap();
    let deriv = base.static_derivatives.unwrap();
    for k in 0..3 {
        assert!((central.gradient.transition_dipole[k] - base.transition_dipole[k]).abs() < 1e-8);
        for col in 0..3 {
            assert!(
                (0..3)
                    .map(|a| base.transition_derivatives[(a * 3 + col, k)])
                    .sum::<f64>()
                    .abs()
                    < 1e-7
            );
            for j in 0..3 {
                assert!((0..3).map(|a| deriv[a * 3 + col][k][j]).sum::<f64>().abs() < 1e-6);
            }
        }
    }
    let h = 1e-4;
    let displaced = |dx| -> Result<_> {
        let at = at(dx, false)?;
        let p = at.optics.unwrap();
        assert!(p.static_derivatives.is_none());
        let dot = at
            .gradient
            .transition_dipole
            .iter()
            .zip(base.transition_dipole)
            .map(|(x, y)| x * y)
            .sum::<f64>();
        assert!(dot.abs() > 1e-6);
        Ok((
            at.gradient.transition_dipole.map(|x| dot.signum() * x),
            p.static_polarizability,
        ))
    };
    let (a, b) = (displaced(h)?, displaced(-h)?);
    let (mut em, mut ea) = (0f64, 0f64);
    for j in 0..3 {
        em = em.max(((a.0[j] - b.0[j]) / (2. * h) - base.transition_derivatives[(4, j)]).abs());
        for k in 0..3 {
            ea = ea.max(((a.1[j][k] - b.1[j][k]) / (2. * h) - deriv[4][j][k]).abs());
        }
    }
    eprintln!("TD optical {spec} {mode:?} {solver:?} max |d mu| = {em:.5e}, |d alpha| = {ea:.5e}");
    assert!(em < 2e-6 && ea < 3e-6);
    Ok(())
}

#[test]
fn coupled_pbe0() -> Result<()> {
    compare_properties(
        "hyb_gga_xc_pbeh",
        ExactResponseMode::Coupled,
        StateHessianSolver::Dense,
    )
}

#[test]
fn tda_cam_b3lyp_matrix_free() -> Result<()> {
    compare_properties(
        "hyb_gga_xc_cam_b3lyp",
        ExactResponseMode::Tda,
        StateHessianSolver::MatrixFree,
    )
}
