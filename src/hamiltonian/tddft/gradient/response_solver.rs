//! Response solver policy shared by analytic RKS and UKS gradients.
//!
//! Use the gradient's own operator, including the reference fitting domain,
//! exchange kernel and any solvent action. Explicit dense requests apply
//! that same operator to identity columns, avoiding a second Hamiltonian.

use anyhow::{ensure, Result};
use ndarray::{s, Array2};

use super::super::coupled_operator::{CoupledOperator, CoupledProducts};
use super::super::stratmann::{solve_stratmann_from, CoupledSolution, StratmannOptions};
use super::super::types::{ExactResponseMode, ExactResponseOptions, ExactResponseSolver};
use crate::numeric::linalg::{Backend, LinAlg};

/// The actual algorithm reported with the gradient. An iterative solver
/// acts directly on the fitted response operator in automatic mode.
pub(super) fn solver_name(options: &ExactResponseOptions) -> &'static str {
    match (options.response_mode, options.solver) {
        (ExactResponseMode::Tda, ExactResponseSolver::Dense) => "TDA, dense",
        (ExactResponseMode::Tda, ExactResponseSolver::DavidsonLowMemory) => {
            "TDA, low-memory Davidson"
        }
        (ExactResponseMode::Tda, _) => "TDA, Davidson",
        (ExactResponseMode::Coupled, ExactResponseSolver::Dense) => "coupled, dense Casida",
        (ExactResponseMode::Coupled, _) => "coupled, Stratmann Davidson",
    }
}

/// Form M+ = A+B and M− = A−B in the same occupied-virtual ordering as the
/// matrix-free solve. Eight columns per block bound the simultaneous AO
/// response buffers. The memory estimate covers dense matrices, temporaries
/// and diagonalization workspace in MiB, excluding the existing operator.
pub(super) fn dense_products(
    operator: &dyn CoupledOperator,
    options: &ExactResponseOptions,
) -> Result<CoupledProducts> {
    let n = operator.dimension();
    let arrays = if options.response_mode == ExactResponseMode::Tda {
        9usize
    } else {
        20
    };
    let bytes = n
        .saturating_mul(n)
        .saturating_mul(arrays * std::mem::size_of::<f64>());
    ensure!(bytes <= options.max_memory_mb.saturating_mul(1024 * 1024) && bytes < isize::MAX as usize,
        "dense gradient response needs about {:.1} MiB for {n} configurations, above the {} MiB target. Use auto or davidson",
        bytes as f64 / 1048576.0, options.max_memory_mb);
    let mut plus = Array2::zeros((n, n));
    let mut minus = Array2::zeros((n, n));
    for first in (0..n).step_by(8) {
        let end = (first + 8).min(n);
        let mut unit = Array2::zeros((n, end - first));
        for j in first..end {
            unit[(j, j - first)] = 1.0;
        }
        let block = operator.apply_block(&unit)?;
        ensure!(
            block.plus.dim() == unit.dim()
                && block.minus.dim() == unit.dim()
                && block
                    .plus
                    .iter()
                    .chain(block.minus.iter())
                    .all(|v| v.is_finite()),
            "invalid response product while building the dense gradient matrix"
        );
        plus.slice_mut(s![.., first..end]).assign(&block.plus);
        minus.slice_mut(s![.., first..end]).assign(&block.minus);
    }
    Ok(CoupledProducts { plus, minus })
}

/// Largest column norm of H V − W diag(omega) in Eh. For TDA W=V.
/// The coupled equations use opposite amplitude combinations for V and W.
pub(super) fn maximum_residual(
    products: &Array2<f64>,
    targets: &Array2<f64>,
    energies: &[f64],
) -> Result<f64> {
    ensure!(
        products.dim() == targets.dim() && targets.ncols() == energies.len(),
        "response residual dimension mismatch"
    );
    let mut largest = 0.0f64;
    for (i, &omega) in energies.iter().enumerate() {
        let residual = &products.column(i) - &(&targets.column(i) * omega);
        let norm = residual.dot(&residual).sqrt();
        ensure!(
            norm.is_finite(),
            "non-finite gradient response residual for root {}",
            i + 1
        );
        largest = largest.max(norm);
    }
    Ok(largest)
}

/// Solve the paired equations M+ P = omega Q and M− Q = omega P for
/// P=X+Y and Q=X−Y. The dense spectrum reduction returns P normalized to
/// PᵀQ=1. Recover Q by the first equation and check both residuals against
/// the original, unsymmetrized operator before returning any root.
pub(super) fn solve_coupled_gradient(
    operator: &dyn CoupledOperator,
    roots: usize,
    options: &ExactResponseOptions,
    guess: Option<&Array2<f64>>,
) -> Result<CoupledSolution> {
    options.validate_gradient_solver()?;
    ensure!(
        options.response_mode == ExactResponseMode::Coupled
            && roots > 0
            && roots <= operator.dimension(),
        "invalid mode or root count for the coupled gradient solve"
    );
    let tolerance = options.gradient_response_tolerance;
    if options.solver != ExactResponseSolver::Dense {
        return solve_stratmann_from(
            operator,
            roots,
            &StratmannOptions {
                tolerance,
                maximum_iterations: options.davidson_max_iterations,
                ..StratmannOptions::default()
            },
            guess,
        );
    }
    let products = dense_products(operator, options)?;
    let sym_plus = 0.5 * (&products.plus + &products.plus.t());
    let sym_minus = 0.5 * (&products.minus + &products.minus.t());
    let a = 0.5 * (&sym_plus + &sym_minus);
    let b = 0.5 * (&sym_plus - &sym_minus);
    drop((sym_plus, sym_minus));
    let (mut energies, p, smallest, _) = super::super::solver::solve_coupled(
        &LinAlg::new(Backend::Auto)?,
        &a,
        &b,
        options.stability_tolerance,
        "coupled gradient",
    )?;
    energies.truncate(roots);
    ensure!(
        energies
            .iter()
            .all(|e| e.is_finite() && *e > options.stability_tolerance),
        "a zero or unstable excitation cannot be normalized for a coupled gradient"
    );
    let x_plus_y = p.slice(s![.., ..roots]).to_owned();
    let plus_p = products.plus.dot(&x_plus_y);
    let mut x_minus_y = plus_p.clone();
    for (k, &omega) in energies.iter().enumerate() {
        x_minus_y.column_mut(k).mapv_inplace(|v| v / omega);
        let norm = x_plus_y.column(k).dot(&x_minus_y.column(k));
        ensure!(
            (norm - 1.0).abs() <= 1e-7,
            "invalid coupled gradient response norm {norm} for root {}",
            k + 1
        );
    }
    let residual = maximum_residual(&plus_p, &x_minus_y, &energies)?.max(maximum_residual(
        &products.minus.dot(&x_minus_y),
        &x_plus_y,
        &energies,
    )?);
    ensure!(
        residual <= tolerance,
        "dense coupled gradient residual {residual:.3e} exceeds {tolerance:.3e} Eh"
    );
    Ok(CoupledSolution {
        excitation_energies: energies,
        x_plus_y,
        x_minus_y,
        iterations: 0,
        maximum_residual: residual,
        minimum_a_minus_b: smallest
            .ok_or_else(|| anyhow::anyhow!("missing dense A-B stability diagnostic"))?,
    })
}
