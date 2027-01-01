//! The Z-vector equation.
//!
//! ```text
//! (A+B) Z = L
//! ```
//!
//! `Z` is the orbital-relaxation part of the relaxed difference density
//! `P = T + Z`. Furche notes that it "is often of the same order of magnitude
//! as the unrelaxed part `T` and cannot be neglected, in contrast to what has
//! occasionally been assumed" -- so this is not a correction that can be
//! skipped when it is inconvenient.
//!
//! # Why this is one solve and not `3N`
//!
//! The Lagrangian formulation exists precisely so that this equation is
//! solved **once**, independently of the perturbation. Differentiating the
//! excitation energy directly would instead need the perturbed MO
//! coefficients, and therefore one coupled-perturbed solve per nuclear
//! coordinate.
//!
//! # Reusing the response operator
//!
//! The matrix on the left is `(A+B)` -- exactly what
//! [`CoupledOperator::apply_block`](super::super::coupled_operator::CoupledOperator::apply_block)
//! already applies, for restricted and unrestricted references and for exact
//! and fitted integrals alike. Nothing new is needed to apply it, which is
//! also what makes the open-shell case nearly free: there is no
//! spin-resolved orbital Hessian anywhere in the codebase, and this avoids
//! needing one.
//!
//! The equation is solved by conjugate gradients. `(A+B)` is symmetric
//! positive definite whenever the reference is a stable minimum -- the same
//! condition the paired response solver relies on -- so CG applies, and the
//! orbital-energy gaps are a good diagonal preconditioner.

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use super::super::coupled_operator::CoupledOperator;
use super::spin_blocks::SpinBlocks;

/// Controls for the Z-vector solve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ZVectorOptions {
    pub tolerance: f64,
    pub maximum_iterations: usize,
}

impl Default for ZVectorOptions {
    fn default() -> Self {
        // 1e-6 rather than the former 1e-8. The Z-vector supplies orbital
        // relaxation, a correction to a correction; ORCA converges the same
        // CP-SCF equations to 1e-4. Two orders tighter than that is a margin,
        // four more were waste.
        Self { tolerance: 1.0e-6, maximum_iterations: 200 }
    }
}

/// Solves `(A+B) Z = rhs` for the orbital-relaxation multipliers.
///
/// `rhs` and the result are `(n_occupied, n_virtual)`.
pub(crate) fn solve_z_vector(
    operator: &dyn CoupledOperator,
    rhs: &Array2<f64>,
    options: &ZVectorOptions,
) -> Result<Array2<f64>> {
    solve_z_vector_spin(operator, &SpinBlocks::single(rhs.clone()), options)?.into_single()
}

/// `(A+B) Z = rhs` over every spin channel at once.
///
/// The conjugate-gradient solve itself is spin-agnostic: the channels are
/// stacked into one vector and `(A+B)` couples them, which is exactly the
/// coupling the equation is supposed to carry. Only the flattening and the
/// preconditioner know the layout.
pub(crate) fn solve_z_vector_spin(
    operator: &dyn CoupledOperator,
    rhs: &SpinBlocks,
    options: &ZVectorOptions,
) -> Result<SpinBlocks> {
    rhs.validate(operator, "the Z-vector right-hand side")?;
    let dimension = operator.dimension();
    ensure!(
        options.tolerance.is_finite() && options.tolerance > 0.0,
        "the Z-vector tolerance must be positive and finite"
    );
    let gaps = operator.gaps().clone();

    let apply = |vector: &Array2<f64>| -> Result<Array2<f64>> {
        Ok(operator.apply_block(vector)?.plus)
    };

    let b = rhs.flatten(dimension)?;
    let norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm == 0.0 {
        return Ok(SpinBlocks::zeros(operator));
    }

    // Preconditioned conjugate gradients, with the orbital-energy gaps as the
    // diagonal approximation to (A+B).
    // Starting from zero, not from `M^-1 b`. The preconditioned start was
    // measured and is not worth it: on isoprene-OH the Z-vector stayed at
    // ~5.0 s either way, so the extra operator application it costs buys back
    // exactly nothing. The gap-diagonal is evidently not a good enough model of
    // `(A+B)` for the first step to matter.
    let mut x = Array2::<f64>::zeros((dimension, 1));
    let mut r = b.clone();
    let precondition = |v: &Array2<f64>| -> Array2<f64> {
        let mut out = v.clone();
        for i in 0..dimension {
            let gap = gaps[i];
            out[(i, 0)] /= if gap.abs() > 1.0e-10 { gap } else { 1.0e-10 };
        }
        out
    };
    let mut z = precondition(&r);
    let mut p = z.clone();
    let mut rz = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum::<f64>();

    for iteration in 1..=options.maximum_iterations {
        let ap = apply(&p)?;
        let pap = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum::<f64>();
        if !pap.is_finite() || pap <= 0.0 {
            bail!(
                "the Z-vector equation lost positive definiteness at iteration {iteration} \
                 (p^T (A+B) p = {pap:.3e}); the reference is probably not a stable minimum"
            );
        }
        let alpha = rz / pap;
        x.scaled_add(alpha, &p);
        r.scaled_add(-alpha, &ap);
        let residual = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if residual / norm <= options.tolerance {
            return SpinBlocks::from_flat(operator, &x);
        }
        z = precondition(&r);
        let next = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum::<f64>();
        let beta = next / rz;
        rz = next;
        p = &z + &(&p * beta);
    }
    bail!(
        "the Z-vector equation did not converge in {} iterations",
        options.maximum_iterations
    )
}
