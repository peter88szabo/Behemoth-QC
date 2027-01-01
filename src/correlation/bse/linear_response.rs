//! The full (non-Tamm-Dancoff) linear-response eigenproblem.
//!
//! # The problem and why it is not solved directly
//!
//! Dropping the Tamm-Dancoff approximation couples the resonant and
//! antiresonant blocks:
//!
//! ```text
//! [  A   B ] [X]        [ 1  0 ] [X]
//! [ -B  -A ] [Y]  =  Om [ 0 -1 ] [Y]
//! ```
//!
//! which is not Hermitian, so a general eigensolver would return complex
//! eigenvalues that are only real by cancellation, in an order that is not
//! sorted, with no orthogonality to rely on.
//!
//! The standard route avoids all of that. When `A - B` is positive definite --
//! which is exactly the condition that the reference is a stable minimum --
//! the problem is equivalent to the **symmetric** one
//!
//! ```text
//! (A-B)^(1/2) (A+B) (A-B)^(1/2) Z = Om^2 Z
//! ```
//!
//! whose eigenvalues are real and positive and whose eigenvectors are
//! orthogonal. One symmetric diagonalisation of `A - B` supplies both its
//! square root and its inverse square root, and a second gives the spectrum.
//!
//! # Normalisation, which the oscillator strengths depend on
//!
//! ```text
//! X+Y = Z^T (A-B)^(1/2)  / sqrt(Om)
//! X-Y = Z^T (A-B)^(-1/2) * sqrt(Om)
//! ```
//!
//! This is the convention QuAcK's `phRLR` uses, and it is the one under which
//! the transition dipole is `sqrt(2) sum_jb d_jb (X+Y)_(m,jb)` with no further
//! factors. Getting the powers of `Om` wrong leaves the *energies* untouched
//! and scales every oscillator strength, which is why they are stated here
//! rather than inferred at the call site.
//!
//! In the Tamm-Dancoff limit `B = 0`, `X+Y` and `X-Y` both reduce to `X`, so
//! the same downstream code serves both.

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::numeric::linalg::{Backend, LinAlg};

/// A solved linear-response problem.
#[derive(Clone, Debug)]
pub struct LinearResponseSolution {
    /// Excitation energies in hartree, ascending.
    pub excitations: Vec<f64>,
    /// `X+Y`, one row per state. This is what transition dipoles contract.
    pub x_plus_y: Array2<f64>,
    /// `X-Y`, one row per state.
    pub x_minus_y: Array2<f64>,
}

/// Solves `[[A, B], [-B, -A]]` through its symmetric equivalent.
///
/// # Errors
///
/// Fails when `A - B` is not positive definite, or when the squared
/// excitation energies come out negative. Both mean the reference is not a
/// minimum: the first is a real instability of the ground state, the second an
/// imaginary excitation energy. Neither is a spectrum, so neither is returned
/// as one.
pub fn solve_linear_response(a: &Array2<f64>, b: &Array2<f64>) -> Result<LinearResponseSolution> {
    let dimension = a.nrows();
    ensure!(
        a.dim() == (dimension, dimension) && b.dim() == (dimension, dimension),
        "the A and B blocks must be square and the same size, got {:?} and {:?}",
        a.dim(),
        b.dim()
    );

    let linalg = LinAlg::new(Backend::Auto)?;
    let sum = a + b;
    let difference = a - b;

    let (values, vectors) = linalg.eigh_divide_conquer(&difference)?;
    if let Some(&lowest) = values
        .iter()
        .min_by(|left, right| left.total_cmp(right))
    {
        ensure!(
            lowest > 0.0,
            "A - B is not positive definite (its lowest eigenvalue is {lowest:.6e} Eh), so the \
             reference is unstable and the full linear-response problem has no real spectrum; \
             the Tamm-Dancoff approximation is well defined even here"
        );
    }

    // One eigendecomposition, both powers: `V diag(w^p) V^T`.
    let power = |exponent: f64| -> Array2<f64> {
        let mut scaled = vectors.clone();
        for column in 0..dimension {
            let factor = values[column].powf(exponent);
            for row in 0..dimension {
                scaled[(row, column)] *= factor;
            }
        }
        scaled.dot(&vectors.t())
    };
    let root = power(0.5);
    let inverse_root = power(-0.5);

    let hermitian = root.dot(&sum).dot(&root);
    let (squared, z) = linalg.eigh_divide_conquer(&hermitian)?;

    if let Some((index, &lowest)) = squared
        .iter()
        .enumerate()
        .min_by(|left, right| left.1.total_cmp(right.1))
    {
        ensure!(
            lowest >= 0.0,
            "root {index} has a negative squared excitation energy ({lowest:.6e} Eh^2), so its \
             excitation energy is imaginary and the reference is not a minimum"
        );
    }

    let excitations: Vec<f64> = squared.iter().map(|value| value.abs().sqrt()).collect();

    // `Z^T M`, then scale each state's row by its power of `Om`.
    let mut x_plus_y = z.t().dot(&root);
    let mut x_minus_y = z.t().dot(&inverse_root);
    for (state, &omega) in excitations.iter().enumerate() {
        ensure!(
            omega > 0.0,
            "root {state} has a vanishing excitation energy, so the normalisation \
             1/sqrt(Om) is undefined"
        );
        let scale = omega.sqrt();
        for pair in 0..dimension {
            x_plus_y[(state, pair)] /= scale;
            x_minus_y[(state, pair)] *= scale;
        }
    }

    Ok(LinearResponseSolution {
        excitations,
        x_plus_y,
        x_minus_y,
    })
}
