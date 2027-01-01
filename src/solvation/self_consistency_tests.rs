//! Fixed-point and energy/gradient closure checks for C-PCM and COSMO.

use super::{solute_potential, ContinuumSolvation, CpcmOptions, Scaling};
use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, restricted_hartree_fock_gradient, RhfBasisRepresentation, RhfOptions,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::array;

const CART: RhfBasisRepresentation = RhfBasisRepresentation::Cartesian;

/// Charge localized on either of two inversion-related atoms produces
/// identical scalar polarization energies and very different surface fields.
/// A small |dE| alone once certified this oscillation as converged. Run the
/// two vector checks separately by loosening one at a time.
#[test]
fn scalar_convergence_cannot_hide_a_surface_charge_cycle() -> Result<()> {
    for (charge_tolerance, potential_tolerance) in [(1e-10, 1e3), (1e3, 1e-10)] {
        let mut m = Molecule::new(
            "\
H 0 0 -0.5
H 0 0 0.5",
        )
        .basis("sto-3g");
        let medium = ContinuumSolvation::new(
            &m,
            CpcmOptions {
                points_per_sphere: 50,
                max_iterations: 4,
                charge_tolerance,
                potential_tolerance,
                ..Default::default()
            },
        )?;
        let points: Vec<_> = medium
            .cavity()
            .tesserae
            .iter()
            .map(|t| t.position)
            .collect();
        let left = array![[1., 0.], [0., 0.]];
        let right = array![[0., 0.], [0., 1.]];
        let mut calls = 0;
        let mut last_input = Vec::new();
        let result = medium.solve(&mut m, CART, |mol, env| {
            let p = if calls % 2 == 0 {
                left.clone()
            } else {
                right.clone()
            };
            calls += 1;
            mol.method.coulomb_embedding = env.cloned();
            if let Some(env) = env {
                last_input = env.charges().iter().map(|site| site.charge()).collect();
            }
            // Inversion also leaves the interaction with the previous
            // opposite charge distribution unchanged on consecutive steps.
            let v = solute_potential(mol, &p, CART, &points)?;
            let energy = -1.0 + v.iter().zip(&last_input).map(|(a, b)| a * b).sum::<f64>();
            Ok((energy, p))
        })?;
        assert_eq!(calls, 5);
        assert!(result.ensure_converged().is_err());
        assert!(result.polarization_change < 1e-11);
        assert!(result.free_energy_change.unwrap() < 1e-11);
        assert!(result.charge_residual > 1e-5 && result.potential_residual > 1e-5);
        assert_eq!(result.charges, last_input);
        assert!(m.method.coulomb_embedding.is_none());
        let v = solute_potential(&mut m, &right, CART, &points)?;
        let work = -0.5 * v.iter().zip(&last_input).map(|(a, b)| a * b).sum::<f64>();
        assert!((result.free_energy - result.scf_energy_in_field - work).abs() < 1e-12);
        let error = medium
            .gradient(&mut m, CART, &result.density, &result.charges)
            .unwrap_err()
            .to_string();
        let quantity = if charge_tolerance < 1e-5 {
            "|dq|"
        } else {
            "|dV|"
        };
        assert!(error.contains(quantity), "{error}");
    }
    Ok(())
}

/// Never leave a failed trial environment installed. This includes errors
/// from the callback as well as an exhausted outer budget.
#[test]
fn invalid_options_or_scf_data_cannot_form_a_reaction_field() -> Result<()> {
    let mut m = Molecule::new(
        "\
H 0 0 0
H 0 0 0.74",
    )
    .basis("sto-3g");
    for options in [
        CpcmOptions {
            energy_tolerance: 0.,
            ..Default::default()
        },
        CpcmOptions {
            potential_tolerance: f64::NAN,
            ..Default::default()
        },
        CpcmOptions {
            charge_tolerance: f64::INFINITY,
            ..Default::default()
        },
        CpcmOptions {
            max_iterations: 0,
            ..Default::default()
        },
    ] {
        assert!(ContinuumSolvation::new(&m, options).is_err());
    }
    let medium = ContinuumSolvation::new(
        &m,
        CpcmOptions {
            points_per_sphere: 50,
            ..Default::default()
        },
    )?;
    assert!(medium.check_model(5.0, Scaling::CPcm).is_err());
    let mut p = array![[1., 0.], [0., 1.]];
    let error = medium
        .solve(&mut m, CART, |mol, env| {
            mol.method.coulomb_embedding = env.cloned();
            if env.is_some() {
                p[(0, 0)] = f64::NAN;
            }
            Ok((-1.0, p.clone()))
        })
        .unwrap_err();
    assert!(error.to_string().contains("non-finite"));
    assert!(m.method.coulomb_embedding.is_none());
    Ok(())
}

/// A polar open shell exercises both occupied spin blocks. The density
/// and electronic energy of the fixed-charge force calculation must be
/// exactly those of the final field iteration. A second SCF with the
/// energy-only stopping test used to violate the potential tolerance.
#[cfg(feature = "libxc")]
#[test]
fn the_uks_force_uses_the_determinant_that_converged_the_surface() -> Result<()> {
    use crate::correlation::dft::functionals::LibxcGgaPair;
    use crate::correlation::dft::{DftTwoElectronMode, GridPruning, RksOptions, UksGradientResult};
    use crate::correlation::rijk::RiJkOptions;

    let mut m = Molecule::new(
        "\
He 0 0 0
H 0 0 1.0",
    )
    .multi(2)
    .basis("6-31g");
    let mut options = RksOptions {
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions {
            auxiliary_basis_name: "def2-universal-jkfit".into(),
        }),
        basis_representation: CART,
        verbosity: 0,
        grid_response: true,
        ..Default::default()
    };
    options.grid.radial_points = 22;
    options.grid.angular_points = 50;
    options.grid.pruning = GridPruning::None;
    let medium = ContinuumSolvation::new(
        &m,
        CpcmOptions {
            points_per_sphere: 50,
            switching_width: 0.2,
            verbosity: 0,
            ..Default::default()
        },
    )?;
    let (gradient, field) = UksGradientResult::gga_with_optional_solvent(
        &mut m,
        &options,
        LibxcGgaPair::new("gga_x_pbe", "gga_c_pbe")?,
        "gga_x_pbe+gga_c_pbe",
        None,
        Some(&medium),
    )?;
    let (cavity, state) = field.expect("a solvated UKS gradient needs its converged field");
    assert!(std::ptr::eq(cavity, &medium));
    state.ensure_converged()?;
    assert_eq!(gradient.uks.density, state.density);
    assert_eq!(
        gradient.uks.total_energy.to_bits(),
        state.scf_energy_in_field.to_bits()
    );
    assert_eq!(
        m.method.coulomb_embedding.as_ref(),
        Some(&medium.environment(&state.charges)?)
    );
    let surface = medium.gradient(&mut m, CART, &gradient.uks.density, &state.charges)?;
    assert_eq!(surface.len(), gradient.gradient.len());
    assert!(surface
        .iter()
        .chain(&gradient.gradient)
        .flatten()
        .all(|v| v.is_finite()));
    Ok(())
}

/// One HeH+ calculation at a bond length in angstrom. Check the applied
/// charges exactly and independently reconstruct their residual in e.
/// Return G (Eh) and optionally its axial derivative (Eh/bohr).
fn ion(distance: f64, scaling: Scaling, tol: f64, force: bool) -> Result<(f64, f64)> {
    let mut m = Molecule::new(&format!(
        "\
He 0 0 0
H 0 0 {distance:.12}"
    ))
    .charge(1)
    .multi(1)
    .basis("sto-3g");
    let options = RhfOptions {
        verbosity: 0,
        basis_representation: CART,
        energy_tolerance: (0.01 * tol).max(1e-13),
        density_tolerance: (0.1 * tol).max(1e-11),
        ..Default::default()
    };
    let medium = ContinuumSolvation::new(
        &m,
        CpcmOptions {
            scaling,
            energy_tolerance: tol,
            charge_tolerance: tol,
            potential_tolerance: tol,
            max_iterations: 50,
            points_per_sphere: 50,
            switching_width: 0.2,
            ..Default::default()
        },
    )?;
    let result = medium.solve(&mut m, CART, |mol, env| {
        mol.method.coulomb_embedding = env.cloned();
        let r = restricted_hartree_fock(mol, &options)?;
        ensure!(r.converged, "inner RHF did not converge");
        Ok((r.total_energy, r.density))
    })?;
    result.ensure_converged()?;
    assert_eq!(
        m.method.coulomb_embedding.as_ref(),
        Some(&medium.environment(&result.charges)?)
    );
    let points: Vec<_> = medium
        .cavity()
        .tesserae
        .iter()
        .map(|t| t.position)
        .collect();
    let v = solute_potential(&mut m, &result.density, CART, &points)?;
    let q = medium.charges_from_potential(&v)?;
    let residual = q
        .iter()
        .zip(&result.charges)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!((residual - result.charge_residual).abs() < 1e-13 && residual <= tol);
    assert!(result.potential_residual <= tol && result.polarization_change <= tol);
    let applied = medium
        .solver_for_tests()
        .applied_potential(&result.charges)?;
    let dv = v
        .iter()
        .zip(applied)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    assert!((dv - result.potential_residual).abs() < 1e-12);
    let mut derivative = 0.0;
    if force {
        let gradient = restricted_hartree_fock_gradient(&mut m, &options)?;
        medium.check_field_energy(&result, gradient.rhf.total_energy)?;
        let surface = medium.gradient(&mut m, CART, &gradient.rhf.density, &result.charges)?;
        derivative = gradient.gradient[1][2] + surface[1][2];
    }
    Ok((result.free_energy, derivative))
}

/// Tighten both loops and differentiate the complete variational energy
/// on re-built smooth cavities. The displacement is in angstrom.
#[test]
fn the_applied_field_and_gradient_close_under_tighter_tolerances() -> Result<()> {
    for scaling in [Scaling::CPcm, Scaling::Cosmo] {
        let r = 1.0;
        let loose = ion(r, scaling, 1e-7, true)?;
        let tight = ion(r, scaling, 1e-10, true)?;
        let h = 1e-4;
        let fd = (ion(r + h, scaling, 1e-10, false)?.0 - ion(r - h, scaling, 1e-10, false)?.0)
            / (2.0 * h * 1.889_725_988_6);
        println!(
            "{scaling:?} HeH+ G={:.12} dG={:.10} finite difference={fd:.10}",
            tight.0, tight.1
        );
        assert!((tight.0 - loose.0).abs() < 1e-7);
        assert!((tight.1 - loose.1).abs() < 2e-6);
        assert!(
            (tight.1 - fd).abs() < 2e-6,
            "{scaling:?} analytic {} versus {fd}",
            tight.1
        );
    }
    Ok(())
}
