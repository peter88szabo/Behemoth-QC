//! The general particle-hole response solve, for kernels whose `A - B` is not
//! diagonal.
//!
//! # Why this exists beside the direct-RPA solve
//!
//! Direct RPA has `A - B = diag(eps_a - eps_i)` exactly, because `A` and `B`
//! share their whole coupling and differ only on the diagonal. That is what
//! lets [`super::screening::solve_direct_rpa`] take an elementwise square root
//! and skip a dense factorisation entirely.
//!
//! The moment an exchange term enters -- TDHF, BSE -- that identity
//! breaks: `A` gains `-(ij|ab)` and `B` gains `-(ib|ja)`, which are different
//! matrices. `A - B` becomes dense and the shortcut is simply wrong rather
//! than merely slower. This file is the route that always works:
//!
//! ```text
//! (A-B)^(1/2) (A+B) (A-B)^(1/2) Z = Om^2 Z
//! X+Y = Z^T (A-B)^(1/2)  / sqrt(Om)
//! X-Y = Z^T (A-B)^(-1/2) * sqrt(Om)
//! ```
//!
//! A coupled minimum requires positive curvature in **both** A−B and A+B.
//! In particular the restricted singlet and triplet share A−B but have
//! different A+B.

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use crate::numeric::linalg::{Backend, LinAlg};

/// Signed full-coupling tests for one response manifold. A zero or
/// negative value cannot certify a positive-definite response. Preserve
/// even very small signed values so that soft modes can be investigated
/// without comparing Eh and Eh² to a single numerical cutoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResponseStability {
    /// TDA discards B. Its roots are the eigenvalues of A in hartree.
    TammDancoff { lowest_a: f64 },
    /// The factors of (A−B)(A+B) have units of Eh. Their product has
    /// units of Eh². If neither factor admits a real symmetric square
    /// root there need not be a real ordered spectrum of the product.
    Coupled {
        lowest_a_minus_b: f64,
        lowest_a_plus_b: f64,
        lowest_squared_frequency: Option<f64>,
    },
}

impl ResponseStability {
    /// Require positive finite curvature and a positive signed squared
    /// frequency. Squaring a negative TDA energy would lose its sign.
    pub fn is_stable(self) -> bool {
        match self {
            Self::TammDancoff { lowest_a } => positive(lowest_a),
            Self::Coupled {
                lowest_a_minus_b,
                lowest_a_plus_b,
                lowest_squared_frequency,
            } => {
                positive(lowest_a_minus_b)
                    && positive(lowest_a_plus_b)
                    && lowest_squared_frequency.is_some_and(positive)
            }
        }
    }

    /// The original A−B diagnostic in Eh, absent in TDA.
    pub fn lowest_a_minus_b(self) -> Option<f64> {
        match self {
            Self::Coupled {
                lowest_a_minus_b, ..
            } => Some(lowest_a_minus_b),
            Self::TammDancoff { .. } => None,
        }
    }
}

/// A resolved positive value in the units of the corresponding block.
/// A small negative result can be numerical noise near a zero mode, but
/// the reflected value is never evidence for stability.
pub(super) fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// Smallest eigenvalue before any continuation. Reject a bad solve
/// explicitly. A minimum reduction on its own can silently skip a NaN.
fn minimum(values: &Array1<f64>, block: &str) -> Result<f64> {
    ensure!(
        !values.is_empty() && values.iter().all(|v| v.is_finite()),
        "empty or non-finite response eigenvalues for {block}"
    );
    Ok(values.iter().copied().fold(f64::INFINITY, f64::min))
}

/// Check dimensions and prevent non-finite matrix entries from reaching
/// the dense eigensolver. TDA does not use any numerical entries of B.
fn validate_blocks(a: &Array2<f64>, b: &Array2<f64>, tda: bool) -> Result<()> {
    ensure!(
        a.nrows() == a.ncols() && a.nrows() > 0 && b.dim() == a.dim(),
        "the A and B blocks must be nonempty, square and the same size, got {:?} and {:?}",
        a.dim(),
        b.dim()
    );
    ensure!(
        a.iter().all(|v| v.is_finite()) && (tda || b.iter().all(|v| v.is_finite())),
        "non-finite response matrix entry"
    );
    Ok(())
}

/// Construct the symmetric product |M|^(1/2) N |M|^(1/2) in Eh² given
/// eigenpairs of M (columns of `vectors`). For M positive semidefinite
/// the product has the signed eigenvalues of MN, including zero modes.
/// With a negative eigenvalue of M this is only a continuation used to
/// reproduce the historical diagnostic trace. It cannot certify stability.
fn transformed_spectrum(
    linalg: &LinAlg,
    values: &Array1<f64>,
    vectors: &Array2<f64>,
    other: &Array2<f64>,
) -> Result<Array1<f64>> {
    let mut scaled = vectors.clone();
    for (mut column, value) in scaled.columns_mut().into_iter().zip(values) {
        column *= value.abs().sqrt();
    }
    let root = scaled.dot(&vectors.t());
    let product = root.dot(other).dot(&root);
    ensure!(
        product.iter().all(|v| v.is_finite()),
        "non-finite transformed response matrix"
    );
    linalg.symmetric_eigenvalues(&product)
}

/// A solved response problem.
#[derive(Clone, Debug)]
pub struct ResponseSolution {
    /// Excitation energies in Eh for a stable solution. A tolerated
    /// instability yields diagnostic magnitudes in the coupled solve.
    pub excitations: Vec<f64>,
    /// `X+Y`, one row per state. Transition dipoles contract this.
    pub x_plus_y: Array2<f64>,
    /// `X-Y`, one row per state.
    pub x_minus_y: Array2<f64>,
    /// The lowest eigenvalue of `A - B`, or `None` on the Tamm-Dancoff path
    /// where that matrix is never formed.
    pub lowest_a_minus_b: Option<f64>,
    /// Minimum signed Ω² in Eh² before taking a square root. Absent for
    /// TDA and for the diagnostic continuation through an indefinite
    /// A−B, where the transformed eigenvalues are no longer physical.
    pub lowest_squared_frequency: Option<f64>,
}

impl ResponseSolution {
    /// Test the sampled response without another cubic solve. If A−B is
    /// positive definite, congruence by its square root preserves the
    /// inertia of A+B. Thus a positive minimum Ω² certifies A+B as well.
    /// TDA has no squared-frequency problem and keeps the sign of A.
    pub fn is_stable(&self) -> bool {
        match self.lowest_a_minus_b {
            Some(m) => positive(m) && self.lowest_squared_frequency.is_some_and(positive),
            None => !self.excitations.is_empty() && self.excitations.iter().copied().all(positive),
        }
    }
}

/// Full-coupling energy solve for A and B in Eh. Return the roots used
/// in the diagnostic trace and the signed stability tests separately.
/// An unstable trace can be printed as a diagnostic only. The strict
/// spectrum path below never turns an imaginary mode into a real root.
///
/// With M=A−B and N=A+B, a positive M allows a symmetric solve for Ω².
/// If only N is positive, exchange the two factors to obtain the signed
/// spectrum of NM, identical to that of MN. If both have negative modes
/// there is no such guarantee. In that case leave Ω² unavailable.
pub(super) fn response_excitations_only(
    a: &Array2<f64>,
    b: &Array2<f64>,
    tamm_dancoff: bool,
) -> Result<(Vec<f64>, ResponseStability)> {
    validate_blocks(a, b, tamm_dancoff)?;
    let linalg = LinAlg::new(Backend::Auto)?;
    if tamm_dancoff {
        let values = linalg.symmetric_eigenvalues(a)?;
        let lowest_a = minimum(&values, "A")?;
        return Ok((values.to_vec(), ResponseStability::TammDancoff { lowest_a }));
    }

    let sum = a + b;
    let difference = a - b;
    ensure!(
        sum.iter().chain(&difference).all(|x| x.is_finite()),
        "non-finite A+B or A−B"
    );
    let (values, vectors) = linalg.eigh_divide_conquer(&difference)?;
    let lowest_a_minus_b = minimum(&values, "A−B")?;
    let squared = transformed_spectrum(&linalg, &values, &vectors, &sum)?;
    let signed = minimum(&squared, "transformed response")?;
    drop(vectors);
    let (lowest_a_plus_b, lowest_squared_frequency) = if lowest_a_minus_b >= 0.0 {
        // The extra eigenvalues-only solve identifies the size and sign
        // of the curvature in Eh, independently of the scale of A−B.
        (
            minimum(&linalg.symmetric_eigenvalues(&sum)?, "A+B")?,
            Some(signed),
        )
    } else {
        let (plus, basis) = linalg.eigh_divide_conquer(&sum)?;
        let lowest = minimum(&plus, "A+B")?;
        let physical = if lowest >= 0.0 {
            Some(minimum(
                &transformed_spectrum(&linalg, &plus, &basis, &difference)?,
                "reversed response",
            )?)
        } else {
            None
        };
        (lowest, physical)
    };
    let stability = ResponseStability::Coupled {
        lowest_a_minus_b,
        lowest_a_plus_b,
        lowest_squared_frequency,
    };
    Ok((
        squared.iter().map(|value| value.abs().sqrt()).collect(),
        stability,
    ))
}

/// Solves `[[A, B], [-B, -A]]` through its symmetric equivalent.
///
/// With `tamm_dancoff` the `B` block is discarded and `A` is diagonalised
/// directly; `X+Y` and `X-Y` then both reduce to `X`, so downstream code needs
/// no branch.
///
/// # Errors
///
/// Fails when `A - B` is not positive definite or when a squared excitation
/// energy comes out negative. Both mean the reference is not a minimum, and
/// neither produces a spectrum worth returning.
pub fn solve_response(
    a: &Array2<f64>,
    b: &Array2<f64>,
    tamm_dancoff: bool,
) -> Result<ResponseSolution> {
    solve_response_with_instability(a, b, tamm_dancoff, false)
}

/// Solve in Eh and optionally continue through negative eigenvalues for
/// diagnostic energy traces. A strict spectrum rejects a nonpositive A−B
/// or Ω². TDA diagonalises A directly, retaining negative roots so the
/// spectrum caller can report them. A zero denominator in the amplitude
/// normalisation is an error in either mode.
///
/// For diagnostic continuation the symmetric product uses |A−B| and the
/// normalisation uses sqrt(|Ω²|). The two transformations can conceal
/// different instabilities. Inspect `ResponseSolution::is_stable` before
/// interpreting a continued response. Only A−B positive definite makes
/// the signed product eigenvalues a test of A+B by congruence.
pub fn solve_response_with_instability(
    a: &Array2<f64>,
    b: &Array2<f64>,
    tamm_dancoff: bool,
    tolerate_instability: bool,
) -> Result<ResponseSolution> {
    let dimension = a.nrows();
    validate_blocks(a, b, tamm_dancoff)?;
    let linalg = LinAlg::new(Backend::Auto)?;

    if tamm_dancoff {
        let (values, vectors) = linalg.eigh_divide_conquer(a)?;
        minimum(&values, "A")?;
        let mut amplitudes = Array2::<f64>::zeros((dimension, dimension));
        for m in 0..dimension {
            for ia in 0..dimension {
                amplitudes[(m, ia)] = vectors[(ia, m)];
            }
        }
        return Ok(ResponseSolution {
            excitations: values.to_vec(),
            x_minus_y: amplitudes.clone(),
            x_plus_y: amplitudes,
            lowest_a_minus_b: None,
            lowest_squared_frequency: None,
        });
    }

    let sum = a + b;
    let difference = a - b;
    ensure!(
        sum.iter().chain(&difference).all(|x| x.is_finite()),
        "non-finite A+B or A−B"
    );

    let (values, vectors) = linalg.eigh_divide_conquer(&difference)?;
    let lowest = minimum(&values, "A−B")?;
    if lowest <= 0.0 {
        ensure!(
            tolerate_instability,
            "A - B is not positive definite (its lowest eigenvalue is {lowest:.6e} Eh). \
             The reference is unstable or singular for this response kernel. \
             Check the reference or use Tamm-Dancoff where appropriate."
        );
    }
    ensure!(
        values.iter().all(|&value| value != 0.0),
        "zero eigenvalue of A - B prevents inverse square root normalisation"
    );

    // One eigendecomposition, both powers: `V diag(w^p) V^T`.
    let power = |exponent: f64| -> Array2<f64> {
        let mut scaled = vectors.clone();
        for column in 0..dimension {
            // `abs` is what makes the tolerated-instability path work; for a
            // stable reference every eigenvalue is already positive.
            let factor = values[column].abs().powf(exponent);
            for row in 0..dimension {
                scaled[(row, column)] *= factor;
            }
        }
        scaled.dot(&vectors.t())
    };
    let root = power(0.5);
    let inverse_root = power(-0.5);

    let hermitian = root.dot(&sum).dot(&root);
    ensure!(
        hermitian.iter().all(|v| v.is_finite()),
        "non-finite transformed response matrix"
    );
    let (squared, z) = linalg.eigh_divide_conquer(&hermitian)?;
    let signed = minimum(&squared, "transformed response")?;
    if let Some((index, &lowest)) = squared
        .iter()
        .enumerate()
        .min_by(|left, right| left.1.total_cmp(right.1))
    {
        ensure!(
            lowest >= 0.0 || tolerate_instability,
            "root {index} has a negative squared excitation energy ({lowest:.6e} Eh^2), so its \
             excitation energy is imaginary and the reference is not a minimum"
        );
    }

    let excitations: Vec<f64> = squared.iter().map(|value| value.abs().sqrt()).collect();
    let mut x_plus_y = z.t().dot(&root);
    let mut x_minus_y = z.t().dot(&inverse_root);
    for (state, &omega) in excitations.iter().enumerate() {
        ensure!(
            omega > 0.0,
            "root {state} has a vanishing excitation energy, so the normalisation 1/sqrt(Om) \
             is undefined"
        );
        let scale = omega.sqrt();
        for pair in 0..dimension {
            x_plus_y[(state, pair)] /= scale;
            x_minus_y[(state, pair)] *= scale;
        }
    }

    Ok(ResponseSolution {
        excitations,
        x_plus_y,
        x_minus_y,
        lowest_a_minus_b: Some(lowest),
        lowest_squared_frequency: (lowest > 0.0).then_some(signed),
    })
}
