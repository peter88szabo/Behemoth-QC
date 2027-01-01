//! The soft mode: where the coupling-scaled dRPA problem loses a frequency.
//!
//! ```text
//! C_l = D^2 + 2 l D^(1/2) V D^(1/2),   Omega_1(l)^2 = lowest eigenvalue of C_l
//! ```
//!
//! For the physical (positive) coupling `C_l` stays positive definite. For
//! the sign-reversed interaction the lowest eigenvalue vanishes linearly at
//! `l = -R`, where `D + 2 l V` first becomes singular; that square-root
//! branch point is the nearest singularity of `E(l)`. Finding the zero
//! independently of `rho` checks the radius.

use anyhow::{bail, Result};
use ndarray::Array2;
use ndarray_linalg::{EigValsh, UPLO};

use super::result::SoftMode;

/// `lowest(l)` for the kernel `K = 2 D^(1/2) V D^(1/2)`.
fn lowest(gaps: &[f64], kernel: &Array2<f64>, lambda: f64) -> Result<f64> {
    let mut matrix = kernel * lambda;
    for (p, d) in gaps.iter().enumerate() {
        matrix[(p, p)] += d * d;
    }
    Ok(matrix.eigvalsh(UPLO::Upper)?[0])
}

pub(super) fn soft_mode(gaps: &[f64], coulomb: &Array2<f64>, rho: f64) -> Result<SoftMode> {
    let root: Vec<f64> = gaps.iter().map(|d| d.sqrt()).collect();
    let kernel = Array2::from_shape_fn(coulomb.dim(), |(p, q)| 2.0 * root[p] * coulomb[(p, q)] * root[q]);
    let radius = 1.0 / rho;
    let mut scan = Vec::new();
    for lambda in [1.0, 0.0, -0.5 * radius, -0.8 * radius, -0.9 * radius, -0.95 * radius, -0.99 * radius, -1.01 * radius] {
        scan.push((lambda, lowest(gaps, &kernel, lambda)?));
    }
    // Illinois regula falsi on [-1.3 R, -0.5 R].
    let (mut a, mut b) = (-1.3 * radius, -0.5 * radius);
    let (mut fa, mut fb) = (lowest(gaps, &kernel, a)?, lowest(gaps, &kernel, b)?);
    if fa * fb > 0.0 {
        bail!("the lowest scaled dRPA frequency does not change sign between -1.3 R and -0.5 R");
    }
    for _ in 0..200 {
        let c = b - fb * (b - a) / (fb - fa);
        let fc = lowest(gaps, &kernel, c)?;
        if fc * fb < 0.0 {
            a = b;
            fa = fb;
        } else {
            fa *= 0.5;
        }
        b = c;
        fb = fc;
        if (b - a).abs() < 1.0e-13 * radius || fc == 0.0 {
            break;
        }
    }
    Ok(SoftMode { lambda_zero: b, scan })
}
