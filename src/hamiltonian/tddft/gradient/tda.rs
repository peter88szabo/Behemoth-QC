//! The Tamm-Dancoff excited-state response, for the gradient path.
//!
//! # Why this exists separately
//!
//! The Lagrangian in [`super`] is written throughout in `X+Y` and `X-Y`, and
//! `assemble` solves the coupled response to obtain them. Tamm-Dancoff is the
//! case `Y = 0`, where
//!
//! ```text
//! (X+Y) = (X-Y) = X,    <X|X> = 1
//! ```
//!
//! and the RPA normalisation `<X+Y|X-Y> = 1` is satisfied automatically. So
//! the entire downstream machinery -- the unrelaxed difference density, the
//! Z-vector equation, the energy-weighted density, the two-particle
//! contraction -- is reused unchanged. Only the eigensolve differs, which is
//! what this file supplies.
//!
//! # Why TDA is worth having at all
//!
//! `A` alone is positive definite where `(A-B)` need not be. TDA therefore has
//! no triplet instabilities, does not return imaginary excitation energies,
//! and does not collapse near a conical intersection with the ground state.
//! For a large open-shell complex it is routinely the only one of the two that
//! converges to anything usable, which is why reference calculations on such
//! systems are so often run with it.
//!
//! # Getting `A` from a coupled operator
//!
//! [`CoupledOperator`] supplies `(A+B) b` and `(A-B) b`. Their mean is `A b`:
//!
//! ```text
//! A = (1/2) [ (A+B) + (A-B) ]
//! ```
//!
//! so no second operator, no second set of integrals and no second kernel
//! evaluation is needed -- one coupled application yields both halves, and the
//! same object already built for the gradient is reused. The cost per
//! iteration is that of a coupled application, which the design report notes
//! is about the cost of a TDA one anyway, because both halves come from the
//! single `K[half]` the operator already forms.

use anyhow::{ensure, Context, Result};
use ndarray::{Array1, Array2};

use super::super::coupled_operator::CoupledOperator;
use super::super::types::{ExactResponseMode, ExactResponseOptions, ExactResponseSolver};
use super::response_solver::{dense_products, maximum_residual};
use crate::numeric::davidson::{davidson_lowest_from, DavidsonOperator, DavidsonOptions};
use crate::numeric::davidson_lowmem::davidson_lowmem;
use crate::numeric::linalg::{Backend, LinAlg};

/// A Hermitian view of a coupled operator: `A = (1/2)[(A+B) + (A-B)]`.
struct TammDancoffView<'a> {
    inner: &'a dyn CoupledOperator,
}

impl DavidsonOperator for TammDancoffView<'_> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    /// The orbital-energy gaps, which are the diagonal of `A` up to the
    /// two-electron part, and are what the coupled solver preconditions with
    /// as well.
    fn diagonal(&self) -> Result<Array1<f64>> {
        Ok(self.inner.gaps().clone())
    }

    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        let block = Array2::from_shape_vec((x.len(), 1), x.to_vec())?;
        let applied = self.apply_block(&block)?;
        Ok(applied.column(0).to_owned())
    }

    fn apply_block(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let products = self.inner.apply_block(x)?;
        Ok(0.5 * (&products.plus + &products.minus))
    }
}

/// One Tamm-Dancoff root: its excitation energy and its amplitudes.
pub(crate) struct TammDancoffSolution {
    pub excitation_energies: Array1<f64>,
    /// Davidson iterations taken. Reported because the only way to tell a slow
    /// solver from a slowly-converging one is to count them.
    pub iterations: usize,
    /// Largest ||A X − omega X||₂ among the retained roots, in Eh.
    pub maximum_residual: f64,
    /// Columns are roots, orthonormal, so `<X|X> = 1` per column.
    pub amplitudes: Array2<f64>,
}

/// Solve for the lowest TDA roots using the requested gradient solver.
/// Only ordinary Davidson supports an initial subspace from a trajectory.
/// Direct and low-memory solves still record the resulting states for
/// tracking, independently of whether a starting guess is available.
pub(super) fn solve_tamm_dancoff_from(
    operator: &dyn CoupledOperator,
    roots: usize,
    controls: &ExactResponseOptions,
    guess: Option<&Array2<f64>>,
) -> Result<TammDancoffSolution> {
    controls.validate_gradient_solver()?;
    ensure!(
        controls.response_mode == ExactResponseMode::Tda,
        "TDA gradient solve needs TDA mode"
    );
    let tolerance = controls.gradient_response_tolerance;
    ensure!(roots > 0, "the Tamm-Dancoff solver needs at least one root");
    let dimension = operator.dimension();
    ensure!(
        roots <= dimension,
        "requested {roots} Tamm-Dancoff roots from a response space of dimension {dimension}"
    );
    if controls.solver == ExactResponseSolver::Dense {
        let products = dense_products(operator, controls)?;
        let a = 0.5 * (products.plus + products.minus);
        let symmetric = 0.5 * (&a + &a.t());
        let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh_divide_conquer(&symmetric)?;
        let excitation_energies = values.slice(ndarray::s![..roots]).to_owned();
        let amplitudes = vectors.slice(ndarray::s![.., ..roots]).to_owned();
        let residual = maximum_residual(
            &a.dot(&amplitudes),
            &amplitudes,
            &excitation_energies.to_vec(),
        )?;
        ensure!(
            residual <= tolerance,
            "dense TDA gradient residual {residual:.3e} exceeds {tolerance:.3e} Eh"
        );
        return Ok(TammDancoffSolution {
            excitation_energies,
            amplitudes,
            iterations: 0,
            maximum_residual: residual,
        });
    }
    let view = TammDancoffView { inner: operator };
    // The subspace sizes are set explicitly, and must be. The generic defaults
    // are `max(2 n, 8)` start vectors and a `max(8 n, start + n)` ceiling; for
    // the single root a gradient usually asks for, that is 8 and 9 -- the space
    // is full after one expansion and collapses every iteration, which turns
    // Davidson into repeated restarting. On isoprene-OH that cost 17 iterations
    // where ORCA, solving five roots, needed 6. Response problems are cheap in
    // vectors and expensive in operator applications, so a generous space is
    // the right trade; these are the values the spectrum path already uses.
    let options = DavidsonOptions {
        tolerance,
        max_iter: controls.davidson_max_iterations,
        initial_subspace: (4 * roots).max(8),
        max_subspace: (20 * roots).max(40),
        ..DavidsonOptions::default()
    };
    let low_memory = controls.solver == ExactResponseSolver::DavidsonLowMemory;
    let result = if low_memory {
        davidson_lowmem(&view, roots, options)
    } else {
        davidson_lowest_from(&view, roots, options, guess)
    }
    .context("the Tamm-Dancoff solve failed")?;
    // Generic Davidson can return a best effort after exhaustion. The
    // low-memory variant can also stop after deflation collapses a trial.
    // Neither condition authorizes a derivative of a nonstationary root.
    let mut residual = result.residual_norms.iter().copied().fold(0.0, f64::max);
    ensure!(result.converged && result.residual_norms.iter().all(|r| r.is_finite() && *r <= tolerance),
        "TDA gradient response did not converge (limit {}, residual {residual:.3e} Eh, tolerance {tolerance:.3e} Eh)",
        controls.davidson_max_iterations);
    if low_memory {
        // Check the final deflated vectors directly without allocating a
        // new expansion space. The recursion updates images by combination.
        for (root, x) in result.eigenvectors.columns().into_iter().enumerate() {
            let r = view.apply(&x.to_owned())? - &x * result.eigenvalues[root];
            let norm = r.dot(&r).sqrt();
            ensure!(
                norm <= tolerance,
                "low-memory TDA gradient residual {norm:.3e} exceeds {tolerance:.3e} Eh"
            );
            residual = residual.max(norm);
        }
    }
    Ok(TammDancoffSolution {
        excitation_energies: result.eigenvalues,
        iterations: result.iterations,
        amplitudes: result.eigenvectors,
        maximum_residual: residual,
    })
}
