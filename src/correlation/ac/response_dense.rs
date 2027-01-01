//! Dense ERPA solve at one coupling strength and the density-fluctuation
//! covariance `G = sum_nu u_nu u_nu^T` (guide section 4.1).
//!
//! With the metric-normalised kernels `K_+- = M^-1/2 (A +- B) M^-1/2`, the ERPA
//! problem is an ordinary RPA problem in `A~ = (K_+ + K_-)/2`, `B~ = (K_+ - K_-)/2`:
//!
//! ```text
//! K_+ u = w v,   K_- v = w u,   u^T v = 1,    u = x + y,  v = x - y
//! G = sum_{nu, w > 0} u_nu u_nu^T  = K_-^1/2 [K_-^1/2 K_+ K_-^1/2]^-1/2 K_-^1/2
//! ```
//!
//! The solve itself is not new code: it is `gw::solve_response_with_instability`,
//! Behemoth's RPA solver (`(A-B)^1/2 (A+B) (A-B)^1/2`, DSYEVD, `X+Y` one row
//! per state, the standard `(X+Y)^T (X-Y) = 1` normalisation). It is called in
//! its strict mode: an indefinite `K_-` or a negative `w^2` is an unstable
//! response and is returned as an error the caller labels, never "fixed" with
//! an absolute value (guide section 4.4).
//!
//! The kernels of a converged CASSCF are symmetric only up to the remaining
//! orbital gradient (generalised Brillouin theorem); they are symmetrised here
//! because the solver assumes it, and the asymmetry is reported where the
//! kernels are built.

use anyhow::{Context, Result};
use ndarray::Array2;

use crate::correlation::gw::solve_response_with_instability;

/// `G` and the spectrum of one ERPA problem.
#[derive(Debug, Clone)]
pub struct Covariance {
    /// `G_IJ = sum_nu u_I,nu u_J,nu`, symmetric positive definite when stable.
    pub matrix: Array2<f64>,
    /// ERPA excitation energies `w_nu > 0`, ascending.
    pub excitations: Vec<f64>,
    /// Lowest eigenvalue of `K_-` (the stability margin of the solve).
    pub lowest_k_minus: Option<f64>,
}

/// Solves the ERPA problem defined by `K_+`, `K_-` and returns `G`.
///
/// # Errors
///
/// An unstable response (indefinite `K_-` or `K_+`), reported with the
/// solver's own diagnosis.
pub fn covariance(k_plus: &Array2<f64>, k_minus: &Array2<f64>) -> Result<Covariance> {
    let k_plus = symmetrised(k_plus);
    let k_minus = symmetrised(k_minus);
    let a = (&k_plus + &k_minus) * 0.5;
    let b = (&k_plus - &k_minus) * 0.5;
    let solution = solve_response_with_instability(&a, &b, false, false)
        .context("the ERPA problem is unstable at this coupling strength")?;
    // Rows of x_plus_y are states: G = (X+Y)^T (X+Y).
    let u = &solution.x_plus_y;
    let matrix = u.t().dot(u);
    Ok(Covariance {
        matrix,
        excitations: solution.excitations,
        lowest_k_minus: solution.lowest_a_minus_b,
    })
}

/// `(K + K^T) / 2`.
pub fn symmetrised(matrix: &Array2<f64>) -> Array2<f64> {
    (matrix + &matrix.t()) * 0.5
}
