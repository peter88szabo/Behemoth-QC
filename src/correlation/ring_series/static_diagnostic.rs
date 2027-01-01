//! The static diagnostic `rho = ||Q(0)||_2` and the large-order amplitude.
//!
//! ```text
//! Q(i w)  = s sum_p B_p B_p^T D_p / (D_p^2 + w^2)      (Q(0): weights 1/D_p)
//! Q3      = s sum_p B_p B_p^T / D_p^3
//! rho     = largest eigenvalue of Q(0),   R = 1 / rho
//! c_k     = eigenvalues of X^T Q3 X / rho over the leading eigenvectors X
//! A       = sum_k 1 / (4 sqrt(pi c_k))
//! ```
//!
//! `Q(0)` and `K_0 = 2 D^(-1/2) V D^(-1/2)` share their nonzero spectrum.
//! The exact convergence radius of the ring series is `R = 1 / rho`.
//! Near `w = 0` the top eigenvalue of `Q(i w)` falls as `rho (1 - c w^2)`.
//! Laplace's method on the order-`m` frequency integral then gives
//! `E^(m) R^m ~ (-1)^(m+1) A m^(-3/2)`. The
//! multi-mode list repeats this for the next clusters, which matters when
//! several eigenvalues lie close to the top one (chains, dimers).

use anyhow::Result;
use ndarray::Array2;
use ndarray_linalg::{Eigh, EigValsh, UPLO};

use super::driver::RingSystem;
use super::result::StaticDiagnostic;
use crate::numeric::tensor_contractions::row_major_gemm;

/// `s sum_p B_p B_p^T w_p` for nonnegative transition weights `w_p`.
pub(super) fn weighted_gram(system: &RingSystem, weights: &[f64]) -> Array2<f64> {
    let (transitions, auxiliaries) = system.factors.dim();
    let mut scaled = system.factors.as_standard_layout().into_owned();
    for (p, mut row) in scaled.rows_mut().into_iter().enumerate() {
        row *= (system.spin_factor * weights[p]).sqrt();
    }
    let mut gram = Array2::<f64>::zeros((auxiliaries, auxiliaries));
    let flat = scaled.as_slice().expect("standard layout");
    row_major_gemm(
        true,
        false,
        auxiliaries,
        auxiliaries,
        transitions,
        1.0,
        flat,
        auxiliaries,
        flat,
        auxiliaries,
        0.0,
        gram.as_slice_mut().expect("standard layout"),
        auxiliaries,
    );
    gram
}

pub(super) fn static_diagnostic(system: &RingSystem, degeneracy_tolerance: f64, max_modes: usize) -> Result<StaticDiagnostic> {
    let q0 = weighted_gram(system, &system.gaps.iter().map(|d| 1.0 / d).collect::<Vec<_>>());
    let q3 = weighted_gram(system, &system.gaps.iter().map(|d| 1.0 / (d * d * d)).collect::<Vec<_>>());
    let (values, vectors) = q0.eigh(UPLO::Upper)?;
    let n = values.len();
    let rho = values[n - 1];

    // Eigenvalue clusters from the top, each with its curvatures c_k.
    let mut modes = Vec::new();
    let mut leading: Option<(usize, Vec<f64>)> = None;
    let mut high = n;
    while high > 0 && modes.len() < max_modes && values[high - 1] > 1.0e-8 * rho {
        let top = values[high - 1];
        let mut low = high - 1;
        while low > 0 && values[low - 1] > top * (1.0 - degeneracy_tolerance) {
            low -= 1;
        }
        let block = vectors.slice(ndarray::s![.., low..high]).to_owned();
        let projected = block.t().dot(&q3).dot(&block);
        let curvature: Vec<f64> = projected.eigvalsh(UPLO::Upper)?.iter().map(|x| x / top).collect();
        for c in &curvature {
            modes.push((top, 1.0 / (4.0 * (std::f64::consts::PI * c).sqrt())));
        }
        if leading.is_none() {
            leading = Some((high - low, curvature));
        }
        high = low;
    }
    let (degeneracy, curvature) = leading.unwrap_or((1, vec![f64::INFINITY]));
    let amplitude = curvature.iter().map(|c| 1.0 / (4.0 * (std::f64::consts::PI * c).sqrt())).sum();
    Ok(StaticDiagnostic {
        rho,
        degeneracy,
        next_eigenvalue: if n > degeneracy { values[n - degeneracy - 1] } else { 0.0 },
        curvature,
        amplitude,
        modes,
    })
}
