//! Equilibrium checks rebuild the smooth cavity and relax its charges
//! from scratch on each side. The static dielectric enters both the
//! gradient's Z equation and its excitation operator.
use super::*;
use crate::hamiltonian::tddft::{
    restricted_kohn_sham_excited_state_gradient_in_continuum as rks,
    unrestricted_kohn_sham_excited_state_gradient_in_continuum as uks, ResponseIntegralSource,
};
use crate::solvation::CpcmOptions;

/// Include a shell-overlap region, where dA and d²A are both important.
/// This is a derivative test of the discretized model, not a basis or
/// solvent-surface convergence test.
fn check(spin: ExactSpinChannel, mode: ExactResponseMode, ri: bool, spec: &str) -> Result<()> {
    let c = CpcmOptions {
        points_per_sphere: 50,
        switching_width: 0.2,
        epsilon: 5.,
        energy_tolerance: 2e-12,
        potential_tolerance: 2e-11,
        charge_tolerance: 2e-11,
        max_iterations: 60,
        ..CpcmOptions::default()
    };
    let (o, source) = if ri {
        fitted(true)
    } else {
        (settings(), ResponseIntegralSource::Exact)
    };
    let opts = ExactResponseOptions {
        spin_channel: spin,
        response_mode: mode,
        integral_source: source,
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        number_of_roots: Some(1),
        solvent_response: Some(SolventResponse::Equilibrium),
        ..ExactResponseOptions::default()
    };
    let radical = spin == ExactSpinChannel::Unrestricted;
    let make = |step| {
        if radical {
            spin::radical(step)
        } else {
            water(step)
        }
    };
    let mut mol = make(0.);
    let solvent = ContinuumSolvation::new(&mol, c.clone())?;
    assert!(solvent
        .cavity()
        .tesserae
        .iter()
        .any(|t| !t.weight_gradient.is_empty()));
    let (h, d) = if radical {
        let a = unrestricted_kohn_sham_excited_state_hessian_in_continuum(
            &mut mol, &o, &opts, spec, 0, true, &solvent,
        )?;
        (a.hessian, a.dipole_derivatives.unwrap())
    } else {
        let a = restricted_kohn_sham_excited_state_hessian_in_continuum(
            &mut mol, &o, &opts, spec, 0, true, &solvent,
        )?;
        (a.hessian, a.dipole_derivatives.unwrap())
    };
    let at = |dx| -> Result<Vec<f64>> {
        let mut m = make(dx);
        let s = ContinuumSolvation::new(&m, c.clone())?;
        let (g, p) = if radical {
            let u = uks(
                &mut m,
                &o,
                &opts,
                spec,
                auxiliary(&opts),
                0,
                &s,
                c.epsilon,
                c.scaling,
                SolventResponse::Equilibrium,
            )?;
            (u.total, u.dipole.excited_state)
        } else {
            let u = rks(
                &mut m,
                &o,
                &opts,
                spec,
                auxiliary(&opts),
                0,
                &s,
                c.epsilon,
                c.scaling,
                SolventResponse::Equilibrium,
            )?;
            (u.total, u.dipole.excited_state)
        };
        Ok(g.into_iter().flatten().chain(p).collect())
    };
    // Two central stencils with Richardson extrapolation separate force
    // tolerance from step truncation at near-vanishing switched areas.
    let slope = |dx| -> Result<Vec<f64>> {
        Ok(at(dx)?
            .into_iter()
            .zip(at(-dx)?)
            .map(|(x, y)| (x - y) / (2. * dx))
            .collect())
    };
    let a = slope(4e-4)?;
    let b = slope(2e-4)?;
    let delta: Vec<_> = h
        .column(4)
        .iter()
        .chain(d.row(4).iter())
        .enumerate()
        .map(|(i, x)| x - (4. * b[i] - a[i]) / 3.)
        .collect();
    let err = |v: &[f64]| v.iter().map(|u| u.abs()).fold(0., f64::max);
    eprintln!(
        "CPCM {spin:?} {mode:?} fitted={ri} H {:.4e} dipole {:.4e}",
        err(&delta[..9]),
        err(&delta[9..])
    );
    assert!(delta.iter().all(|d| d.abs() < 5e-7), "{delta:?}");
    Ok(())
}
#[test]
fn analytical_solvent_rks() -> Result<()> {
    check(
        ExactSpinChannel::Singlet,
        ExactResponseMode::Coupled,
        false,
        "gga_x_pbe+gga_c_pbe",
    )
}
#[test]
fn analytical_solvent_uks() -> Result<()> {
    check(
        ExactSpinChannel::Unrestricted,
        ExactResponseMode::Tda,
        false,
        "lda_x+lda_c_vwn",
    )
}
#[test]
fn analytical_solvent_ri() -> Result<()> {
    check(
        ExactSpinChannel::Singlet,
        ExactResponseMode::Tda,
        true,
        "hyb_gga_xc_pbeh",
    )
}
#[test]
fn analytical_solvent_triplet() -> Result<()> {
    check(
        ExactSpinChannel::Triplet,
        ExactResponseMode::Coupled,
        false,
        "gga_x_pbe+gga_c_pbe",
    )
}

#[test]
fn analytical_solvent_cam_rks() -> Result<()> {
    check(
        ExactSpinChannel::Singlet,
        ExactResponseMode::Coupled,
        false,
        "hyb_gga_xc_cam_b3lyp",
    )
}
#[test]
fn analytical_solvent_cam_uks() -> Result<()> {
    check(
        ExactSpinChannel::Unrestricted,
        ExactResponseMode::Tda,
        false,
        "hyb_gga_xc_cam_b3lyp",
    )
}
#[test]
fn analytical_solvent_m11_uks() -> Result<()> {
    check(
        ExactSpinChannel::Unrestricted,
        ExactResponseMode::Tda,
        false,
        "hyb_mgga_x_m11+mgga_c_m11",
    )
}
