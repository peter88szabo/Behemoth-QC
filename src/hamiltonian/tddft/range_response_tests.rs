//! Screened-response spin reduction, convergence and unsafe-consumer guards.
use super::*;
use crate::correlation::dft::functionals::LibxcHybridGga;
use crate::correlation::dft::{DftTwoElectronMode, GridPruning, RksOptions};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use anyhow::Result;

/// Deterministic unpruned quadrature for spin/solver checks, not grid accuracy.
fn scf_options() -> RksOptions {
    let mut o = RksOptions {
        max_memory_mb: 1024,
        verbosity: 0,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-10,
        basis_representation: RhfBasisRepresentation::Spherical,
        ..Default::default()
    };
    o.grid.radial_points = 75;
    o.grid.angular_points = 302;
    o.grid.pruning = GridPruning::None;
    o
}

/// A closed-shell UKS calculation includes singlet and triplet roots. Every
/// RKS singlet must appear with the same oscillator strength, while the other
/// roots are dark. This tests same-spin screened exchange and cross-spin full
/// Coulomb/XC independently of the external PySCF comparisons.
#[test]
fn separated_closed_shell_spin_reduction() -> Result<()> {
    let mut m = Molecule::new(
        "\
O 0 0 0
H 0 -.757 .587
H 0 .757 .587",
    )
    .basis("sto-3g");
    let o = scf_options();
    let spec = "hyb_gga_xc_cam_b3lyp";
    let r = m.density_functional_closed_shell_libxc(&o, spec)?;
    let u = m.density_functional_unrestricted_libxc(&o, spec)?;
    assert!((r.total_energy - u.total_energy).abs() < 2e-9);
    for mode in [ExactResponseMode::Tda, ExactResponseMode::Coupled] {
        let mut options = ExactResponseOptions {
            response_mode: mode,
            number_of_roots: None,
            max_memory_mb: 1024,
            ..Default::default()
        };
        let singlets = hybrid_gga_tddft_from_rks(&mut m, &r, &o, spec, options.clone())?;
        options.spin_channel = ExactSpinChannel::Unrestricted;
        let both = unrestricted_hybrid_gga_tddft_from_uks(&mut m, &u, &o, spec, options)?;
        let fs = singlets.oscillator_strengths.unwrap();
        let fu = both.oscillator_strengths.unwrap();
        let mut matched = vec![false; both.excitation_energies.len()];
        for (i, &e) in singlets.excitation_energies.iter().enumerate() {
            let j = both
                .excitation_energies
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - e).abs().total_cmp(&(b.1 - e).abs()))
                .unwrap()
                .0;
            assert!(!matched[j]);
            matched[j] = true;
            assert!((both.excitation_energies[j] - e).abs() < 2e-8);
            assert!((fu[j] - fs[i]).abs() < 2e-8);
        }
        for (matched, strength) in matched.iter().zip(fu) {
            if !matched {
                assert!(strength.abs() < 2e-10);
            }
        }
    }
    Ok(())
}

/// The coupled solver formerly discarded small correction vectors using an
/// absolute dependence floor and returned success at residuals up to 1e-6,
/// regardless of the requested target. This fixture exposed that behavior.
#[test]
fn separated_coupled_solver_honors_tight_residual() -> Result<()> {
    let mut m = Molecule::new(
        "\
O 0 0 0
H 0 -.757 .587
H 0 .757 .587",
    )
    .basis("def2-svp");
    let o = scf_options();
    let spec = "hyb_gga_xc_cam_b3lyp";
    let r = m.density_functional_closed_shell_libxc(&o, spec)?;
    let options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        solver: ExactResponseSolver::Davidson,
        number_of_roots: Some(3),
        max_memory_mb: 1024,
        davidson_tolerance: 1e-10,
        ..Default::default()
    };
    let response = hybrid_gga_tddft_from_rks(&mut m, &r, &o, spec, options)?;
    assert!(response.diagnostics.maximum_davidson_residual.unwrap() <= 1e-10);
    Ok(())
}

/// The separated ground-state RI-JK derivative uses its own two fitting
/// metrics. A matching RI-JK request must succeed and conserve translation
/// (Eh/bohr), while Cholesky and disguised references must fail. Neither
/// factorization supplies the exact tensors used by singlet response or
/// its analytical Hessian. Check both the selector and the public driver.
#[test]
fn separated_factor_reference_distinguishes_ground_gradient_and_response() -> Result<()> {
    let mut m = Molecule::new(
        "\
H 0 0 0
H 0 0 .74",
    )
    .basis("sto-3g");
    let spec = "hyb_gga_xc_cam_b3lyp";
    for cd in [false, true] {
        let mut o = scf_options();
        o.grid_response = true;
        let opts = ExactResponseOptions::default();
        assert!(supports_restricted_excited_state_hessian(&m, &o, &opts, spec));
        if cd {
            o.range_cholesky_threshold = Some(1e-10);
        } else {
            o.two_electron_mode = DftTwoElectronMode::Rijk(crate::correlation::rijk::RiJkOptions {
                auxiliary_basis_name: "def2-universal-jkfit".into(),
            });
        }
        let r = m.density_functional_closed_shell_libxc(&o, spec)?;
        for disguise in [false, true] {
            let mut request = o.clone();
            if disguise {
                request.two_electron_mode = DftTwoElectronMode::Exact;
                request.range_cholesky_threshold = None;
            }
            let result = crate::correlation::dft::restricted_kohn_sham_gga_gradient_from_result(
                &mut m,
                r.clone(),
                &request,
                LibxcHybridGga::new_for_scf(spec)?,
            );
            if !cd && !disguise {
                let g = result?.gradient;
                assert_eq!(g.len(), 2);
                for i in 0..3 {
                    assert!((g[0][i] + g[1][i]).abs() < 1e-8);
                }
                assert!(g[0][2].abs() > 1e-6);
            } else {
                let message = result.unwrap_err().to_string();
                let reason = if disguise { "SCF reference" } else { "pivoted Cholesky" };
                assert!(message.contains(reason), "{message}");
            }
        }
        assert!(!supports_restricted_excited_state_hessian(&m, &o, &opts, spec));
        let error = restricted_kohn_sham_excited_state_hessian(&mut m, &o, &opts, spec, 0, true)
            .err()
            .expect("a factorized reference cannot yield an exact singlet Hessian");
        let message = format!("{error:#}");
        let cause = if cd { "Cholesky" } else { "RI-JK reference" };
        assert!(message.contains(cause), "{message}");
        let error =
            hybrid_gga_tddft_from_rks(&mut m, &r, &o, spec, ExactResponseOptions::default())
                .unwrap_err();
        assert!(format!("{error:#}").contains("exact SCF"));
    }
    Ok(())
}
