//! Compare direct and iterative response roots with nonzero coupling.
//! No SCF or finite-difference error enters these residual tests.

use super::super::coupled_operator::{AoResponses, CoupledOperator, CoupledProducts};
use super::super::types::{
    ExactConfiguration, ExactReferenceMethod, ExactResponseMode, ExactResponseOptions,
    ExactResponseSolver,
};
use super::response_solver::{solve_coupled_gradient, solver_name};
use super::tda::solve_tamm_dancoff_from;
use anyhow::Result;
use ndarray::{Array1, Array2};

/// A stable 12-configuration system. Every starting vector couples to
/// configurations outside the initial subspace so one iteration cannot
/// converge the first root. No AO-dependent operation is needed.
struct Model {
    gaps: Array1<f64>,
    plus: Array2<f64>,
    minus: Array2<f64>,
}

fn model() -> Model {
    let gaps = Array1::from_shape_fn(12, |p| 0.3 + p as f64 * 0.1);
    let minus = Array2::from_diag(&gaps);
    let plus =
        &minus + &Array2::from_shape_fn((12, 12), |(i, j)| 0.04 / (1 + i.abs_diff(j)) as f64);
    Model { gaps, plus, minus }
}

impl CoupledOperator for Model {
    fn dimension(&self) -> usize {
        self.gaps.len()
    }
    fn gaps(&self) -> &Array1<f64> {
        &self.gaps
    }
    fn configurations(&self) -> &[ExactConfiguration] {
        &[]
    }
    fn reference_method(&self) -> ExactReferenceMethod {
        ExactReferenceMethod::Gga
    }
    fn apply_block(&self, x: &Array2<f64>) -> Result<CoupledProducts> {
        Ok(CoupledProducts {
            plus: self.plus.dot(x),
            minus: self.minus.dot(x),
        })
    }
    fn ao_responses(&self, _: &Array2<f64>) -> Result<AoResponses> {
        unreachable!()
    }
    fn ao_response_to_density(&self, _: &[Array2<f64>]) -> Result<Vec<Array2<f64>>> {
        unreachable!()
    }
    fn occupied_orbitals_for(&self, _: usize) -> &Array2<f64> {
        unreachable!()
    }
    fn virtual_orbitals_for(&self, _: usize) -> &Array2<f64> {
        unreachable!()
    }
}

/// Both equations must honor a one-step limit, including a best-effort
/// result from either Hermitian Davidson routine.
#[test]
fn an_iteration_limit_cannot_publish_an_unconverged_gradient_root() {
    let model = model();
    let mut options = ExactResponseOptions {
        solver: ExactResponseSolver::Davidson,
        davidson_max_iterations: 1,
        gradient_response_tolerance: 1e-10,
        ..Default::default()
    };
    for solver in [
        ExactResponseSolver::Davidson,
        ExactResponseSolver::DavidsonLowMemory,
        ExactResponseSolver::Auto,
    ] {
        options.solver = solver;
        let error = solve_tamm_dancoff_from(&model, 1, &options, None)
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("limit 1"), "{error:#}");
    }
    options.response_mode = ExactResponseMode::Coupled;
    for solver in [ExactResponseSolver::Auto, ExactResponseSolver::Davidson] {
        options.solver = solver;
        let error = solve_coupled_gradient(&model, 1, &options, None)
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("in 1 iteration"), "{error:#}");
    }
    options.solver = ExactResponseSolver::DavidsonLowMemory;
    assert!(options.validate_gradient_solver().is_err());
}

/// Checking the first root alone never exercises deflation. Use a
/// non-diagonal operator so the second and third vectors also have to
/// converge against the full matrix in the original configuration space.
#[test]
fn low_memory_deflation_reproduces_three_dense_tda_roots() -> Result<()> {
    let model = model();
    let mut options = ExactResponseOptions {
        response_mode: ExactResponseMode::Tda,
        solver: ExactResponseSolver::Dense,
        gradient_response_tolerance: 1e-8,
        davidson_max_iterations: 100,
        ..Default::default()
    };
    let direct = solve_tamm_dancoff_from(&model, 3, &options, None)?;
    options.solver = ExactResponseSolver::DavidsonLowMemory;
    let sequential = solve_tamm_dancoff_from(&model, 3, &options, None)?;
    assert!(sequential.maximum_residual <= options.gradient_response_tolerance);
    for k in 0..3 {
        assert!((direct.excitation_energies[k] - sequential.excitation_energies[k]).abs() < 1e-10);
        let overlap = direct
            .amplitudes
            .column(k)
            .dot(&sequential.amplitudes.column(k));
        assert!((overlap.abs() - 1.0).abs() < 1e-8);
    }
    Ok(())
}

/// A dense solve is independent of the iterative cap. The phases of the
/// two eigenvectors can differ, so use energies, residuals and PᵀQ.
#[test]
fn dense_and_iterative_gradients_use_the_same_operator() -> Result<()> {
    let model = model();
    let mut options = ExactResponseOptions {
        solver: ExactResponseSolver::Dense,
        davidson_max_iterations: 1,
        gradient_response_tolerance: 1e-8,
        ..Default::default()
    };
    let direct = solve_tamm_dancoff_from(&model, 1, &options, None)?;
    assert_eq!(direct.iterations, 0);
    assert!(direct.maximum_residual < 1e-12);
    options.davidson_max_iterations = 100;
    for solver in [
        ExactResponseSolver::Davidson,
        ExactResponseSolver::DavidsonLowMemory,
    ] {
        options.solver = solver;
        let iterative = solve_tamm_dancoff_from(&model, 1, &options, None)?;
        assert!(iterative.iterations > 1);
        assert!(iterative.maximum_residual <= options.gradient_response_tolerance);
        assert!((iterative.excitation_energies[0] - direct.excitation_energies[0]).abs() < 1e-10);
    }

    options.response_mode = ExactResponseMode::Coupled;
    options.solver = ExactResponseSolver::Dense;
    options.davidson_max_iterations = 1;
    let direct = solve_coupled_gradient(&model, 2, &options, None)?;
    assert!(solver_name(&options).contains("dense"));
    assert_eq!(direct.iterations, 0);
    assert!(direct.maximum_residual < 1e-12);
    options.solver = ExactResponseSolver::Davidson;
    options.davidson_max_iterations = 100;
    let iterative = solve_coupled_gradient(&model, 2, &options, None)?;
    assert!(
        iterative.iterations > 1
            && iterative.maximum_residual <= options.gradient_response_tolerance
    );
    for root in 0..2 {
        assert!(
            (iterative.excitation_energies[root] - direct.excitation_energies[root]).abs() < 1e-10
        );
        assert!(
            (direct
                .x_plus_y
                .column(root)
                .dot(&direct.x_minus_y.column(root))
                - 1.0)
                .abs()
                < 1e-12
        );
    }
    options.solver = ExactResponseSolver::Dense;
    options.max_memory_mb = 0;
    assert!(solve_coupled_gradient(&model, 1, &options, None).is_err());
    Ok(())
}
