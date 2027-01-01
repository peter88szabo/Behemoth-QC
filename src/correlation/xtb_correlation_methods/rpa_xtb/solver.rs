use anyhow::{bail, Result};
use ndarray::Array2;

use crate::numeric::linalg::{Backend, LinAlg};

use super::types::{RpaXtbOptions, RpaXtbStability};

pub(crate) struct RpaSpectrum {
    pub(crate) tda: Vec<f64>,
    pub(crate) rpa: Vec<f64>,
    pub(crate) tda_eigenvectors: Array2<f64>,
    pub(crate) rpa_transition_vectors: Array2<f64>,
    pub(crate) stability: RpaXtbStability,
}

pub(crate) struct TdaSpectrum {
    pub(crate) tda: Vec<f64>,
    pub(crate) tda_eigenvectors: Array2<f64>,
    pub(crate) min_tda_eigenvalue: f64,
}

pub(crate) fn solve_tda_spectrum(a: &Array2<f64>, options: &RpaXtbOptions) -> Result<TdaSpectrum> {
    if a.nrows() != a.ncols() {
        bail!("TDA solver requires a square A matrix");
    }

    let la = LinAlg::new(Backend::Auto)?;
    let (tda_eval, tda_evec) = la.eigh(a)?;
    let min_tda = tda_eval.iter().copied().fold(f64::INFINITY, f64::min);
    if min_tda < -options.rpa_stability_threshold {
        bail!(
            "RPA-xTB reference is TDA-unstable: lowest A eigenvalue = {}",
            min_tda
        );
    }

    Ok(TdaSpectrum {
        tda: tda_eval.iter().map(|&x| x.max(0.0)).collect(),
        tda_eigenvectors: tda_evec,
        min_tda_eigenvalue: min_tda,
    })
}

/// Solve the TDA and Casida-form RPA eigenvalue problems.
///
/// The RPA problem is transformed into a symmetric eigenproblem using
/// the positive square root of A minus B. This route avoids solving the
/// non-Hermitian pseudo-eigenvalue problem directly and gives a clean
/// stability check: TDA, A minus B, and the Casida matrix should all have
/// non-negative eigenvalues for a stable reference.
pub(crate) fn solve_rpa_spectrum(
    a: &Array2<f64>,
    b: &Array2<f64>,
    options: &RpaXtbOptions,
) -> Result<RpaSpectrum> {
    if a.dim() != b.dim() || a.nrows() != a.ncols() {
        bail!("RPA solver requires square A and B matrices with equal dimensions");
    }

    let la = LinAlg::new(Backend::Auto)?;
    let (tda_eval, tda_evec) = la.eigh(a)?;
    let min_tda = tda_eval.iter().copied().fold(f64::INFINITY, f64::min);
    if min_tda < -options.rpa_stability_threshold {
        bail!(
            "RPA-xTB reference is TDA-unstable: lowest A eigenvalue = {}",
            min_tda
        );
    }

    let a_minus_b = a - b;
    let a_plus_b = a + b;
    let (amb_eval, amb_evec) = la.eigh(&a_minus_b)?;
    let min_amb = amb_eval.iter().copied().fold(f64::INFINITY, f64::min);
    if min_amb < -options.rpa_stability_threshold {
        bail!(
            "RPA-xTB reference is unstable: lowest A-B eigenvalue = {}",
            min_amb
        );
    }

    let n = a.nrows();
    let mut sqrt_d = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        sqrt_d[(i, i)] = amb_eval[i].max(0.0).sqrt();
    }
    let sqrt_amb = amb_evec.dot(&sqrt_d).dot(&amb_evec.t());
    let casida = sqrt_amb.dot(&a_plus_b.dot(&sqrt_amb));
    let (casida_eval, casida_evec) = la.eigh(&casida)?;
    let min_casida = casida_eval.iter().copied().fold(f64::INFINITY, f64::min);
    if min_casida < -options.rpa_stability_threshold {
        bail!(
            "RPA-xTB Casida matrix has a negative eigenvalue = {}",
            min_casida
        );
    }

    let tda = tda_eval.iter().map(|&x| x.max(0.0)).collect::<Vec<_>>();
    let rpa = casida_eval
        .iter()
        .map(|&x| x.max(0.0).sqrt())
        .collect::<Vec<_>>();
    let mut rpa_transition_vectors = sqrt_amb.dot(&casida_evec);
    for root in 0..rpa_transition_vectors.ncols() {
        let omega = rpa[root];
        if omega > options.rpa_stability_threshold {
            let scale = 1.0 / omega.sqrt();
            for cfg in 0..rpa_transition_vectors.nrows() {
                rpa_transition_vectors[(cfg, root)] *= scale;
            }
        }
    }

    Ok(RpaSpectrum {
        tda,
        rpa,
        tda_eigenvectors: tda_evec,
        rpa_transition_vectors,
        stability: RpaXtbStability {
            min_tda_eigenvalue: min_tda,
            min_a_minus_b_eigenvalue: min_amb,
            min_casida_eigenvalue: min_casida,
        },
    })
}
