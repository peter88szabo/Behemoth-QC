//! Compare all elements including the three mixed electric-field
//! derivatives. No displacement, rotation projection or frequency match
//! can hide an error in the normalization or spin conventions here.
use super::*;
use crate::hamiltonian::tddft::ResponseIntegralSource as Source;

/// Keep the gradient eigensolver identical. Test the actual solution
/// of both inhomogeneous equations independently of root selection.
fn compare_all<G>(dense: StateHessianResult<G>, it: StateHessianResult<G>) {
    assert_eq!(dense.solver, StateHessianSolver::Dense);
    assert_eq!(it.solver, StateHessianSolver::MatrixFree);
    assert!(it.cpks_iterations > 0 && it.amplitude_iterations > 0);
    let dh = response::maximum(&(&it.hessian - &dense.hessian));
    let dd =
        response::maximum(&(it.dipole_derivatives.unwrap() - dense.dipole_derivatives.unwrap()));
    eprintln!(
        "matrix-free/dense H {dh:.4e} dipole {dd:.4e}. Steps {}/{} residuals {:.2e}/{:.2e}",
        it.cpks_iterations, it.amplitude_iterations, it.cpks_residual, it.amplitude_residual
    );
    assert!(dh < 2e-8 && dd < 2e-8 && it.cpks_residual < 1e-8 && it.amplitude_residual < 1e-8);
}

/// Vary spin, approximate integral domain and kernel without changing
/// the selected root, representation or numerical grid.
fn check(
    spin: ExactSpinChannel,
    mode: ExactResponseMode,
    spec: &str,
    fit: Option<bool>,
    solution: bool,
) -> Result<()> {
    let (o, source) = fit.map_or_else(|| (settings(), Source::Exact), fitted);
    let mut opts = ExactResponseOptions {
        spin_channel: spin,
        response_mode: mode,
        integral_source: source,
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        number_of_roots: Some(2),
        solver: crate::hamiltonian::tddft::ExactResponseSolver::Auto,
        hessian_solver: StateHessianSolver::Dense,
        ..ExactResponseOptions::default()
    };
    if spin == ExactSpinChannel::Unrestricted {
        let run = |opts: &ExactResponseOptions| {
            unrestricted_kohn_sham_excited_state_hessian(
                &mut spin::radical(0.),
                &o,
                opts,
                spec,
                0,
                true,
            )
        };
        let reference = run(&opts)?;
        opts.hessian_solver = StateHessianSolver::MatrixFree;
        compare_all(reference, run(&opts)?);
    } else {
        if solution {
            opts.solvent_response = Some(SolventResponse::Equilibrium);
        }
        let run = |opts: &ExactResponseOptions| {
            let mut mol = water(0.);
            if solution {
                let medium = ContinuumSolvation::new(
                    &mol,
                    crate::solvation::CpcmOptions {
                        points_per_sphere: 26,
                        epsilon: 5.,
                        max_iterations: 40,
                        ..Default::default()
                    },
                )?;
                restricted_kohn_sham_excited_state_hessian_in_continuum(
                    &mut mol, &o, opts, spec, 0, true, &medium,
                )
            } else {
                restricted_kohn_sham_excited_state_hessian(&mut mol, &o, opts, spec, 0, true)
            }
        };
        let reference = run(&opts)?;
        opts.hessian_solver = StateHessianSolver::MatrixFree;
        compare_all(reference, run(&opts)?);
    }
    Ok(())
}
#[test]
fn analytical_matrix_free_pbe() -> Result<()> {
    check(
        ExactSpinChannel::Singlet,
        ExactResponseMode::Coupled,
        "gga_x_pbe+gga_c_pbe",
        None,
        false,
    )
}
#[test]
fn analytical_matrix_free_triplet() -> Result<()> {
    check(
        ExactSpinChannel::Triplet,
        ExactResponseMode::Coupled,
        "hyb_gga_xc_cam_b3lyp",
        None,
        false,
    )
}
#[test]
fn analytical_matrix_free_uks() -> Result<()> {
    check(
        ExactSpinChannel::Unrestricted,
        ExactResponseMode::Tda,
        "hyb_mgga_x_m06_2x+mgga_c_m06_2x",
        None,
        false,
    )
}
#[test]
fn analytical_matrix_free_ri() -> Result<()> {
    check(
        ExactSpinChannel::Unrestricted,
        ExactResponseMode::Coupled,
        "hyb_gga_xc_pbeh",
        Some(true),
        false,
    )
}
#[test]
fn analytical_matrix_free_solvent() -> Result<()> {
    check(
        ExactSpinChannel::Singlet,
        ExactResponseMode::Tda,
        "hyb_gga_xc_pbeh",
        Some(false),
        true,
    )
}

/// The automatic decision must respect large co-resident fitting
/// domains. Check both forced choices on the same response dimensions
/// without allocating the synthetic 512 MiB of working memory.
#[test]
fn analytical_matrix_free_memory_selection() -> Result<()> {
    let space = ResponseSpace {
        nao: 100,
        rotations: 1200,
        spins: 1,
        grid_points: 10_000,
        packed_ao: false,
        separated: false,
    };
    let mut opts = ExactResponseOptions {
        max_memory_mb: 512,
        ..Default::default()
    };
    let root = Target { first: 0, count: 1 };
    let resident = 160 * 1048576;
    let (dense, it) = space.plan(15, true, root, &opts, 0)?;
    assert!(!it);
    let (low, it) = space.plan(15, true, root, &opts, resident)?;
    assert!(it && low < dense + resident);
    opts.hessian_solver = StateHessianSolver::MatrixFree;
    assert_eq!(
        space.plan(15, true, root, &opts, 0)?,
        (low - resident, true)
    );
    opts.hessian_solver = StateHessianSolver::Dense;
    assert_eq!(
        space.plan(15, true, root, &opts, resident)?,
        (dense + resident, false)
    );
    Ok(())
}
