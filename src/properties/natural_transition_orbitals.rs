//! Natural transition orbitals: the compact description of an excitation.
//!
//! A transition amplitude matrix `T_ia` (occupied by virtual) usually spreads
//! an excitation over many orbital pairs, and reading it is unrewarding: a
//! state that is "94% HOMO -> LUMO" can have a dozen amplitudes above a few
//! per cent. The singular value decomposition of `T` fixes that. It finds the
//! unique pair of orbital rotations -- one among the occupieds, one among the
//! virtuals -- for which the excitation is diagonal, so that
//!
//! ```text
//! T = U diag(sqrt(lambda)) V^T
//! ```
//!
//! and the excitation is a sum of independent hole -> particle promotions with
//! weights `lambda_k`. Almost always one or two weights carry nearly all of it.
//!
//! # Without an SVD
//!
//! Only a symmetric eigensolver is needed. `T T^T` (occupied space) has
//! eigenvectors `U` and eigenvalues `lambda`; `T^T T` (virtual space) has the
//! same nonzero eigenvalues with eigenvectors `V`. The two are paired by
//! `v_k = T^T u_k / sqrt(lambda_k)`, which also fixes the relative phase that
//! two independent eigensolves would leave arbitrary. Only the second
//! eigensolve is skipped, not the pairing.
//!
//! # Normalisation
//!
//! The weights are normalised to sum to one. The response solver's amplitude
//! normalisation is not one -- it is `<X+Y|X-Y> = 1` over both spin blocks --
//! and reporting raw `lambda` would make the weights depend on that convention
//! rather than on the state. The sum before normalisation is kept, as
//! `total_weight`, for anyone who needs it.

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use crate::numeric::linalg::{Backend, LinAlg};

/// One hole -> particle pair of a natural transition orbital decomposition.
#[derive(Debug, Clone)]
pub struct NaturalTransitionPair {
    /// Fraction of the excitation carried by this pair; sums to one over all
    /// pairs of the spin block.
    pub weight: f64,
    /// The hole, in the AO basis.
    pub hole: Array1<f64>,
    /// The particle, in the AO basis.
    pub particle: Array1<f64>,
    /// The hole expressed in the canonical occupied orbitals: entry `i` is the
    /// coefficient of occupied orbital `i`. What "94% HOMO" is read from.
    pub hole_in_occupied: Array1<f64>,
    /// The particle in the canonical virtuals, entry `a` for virtual `a`.
    pub particle_in_virtual: Array1<f64>,
}

/// The natural transition orbitals of one spin block of one excitation.
#[derive(Debug, Clone)]
pub struct NaturalTransitionOrbitals {
    /// Pairs in descending weight.
    pub pairs: Vec<NaturalTransitionPair>,
    /// `sum_k lambda_k` before normalisation: the squared norm of the amplitude
    /// block in the solver's convention.
    pub total_weight: f64,
    /// `(sum lambda)^2 / sum lambda^2`: roughly how many pairs the excitation
    /// is spread over. One is a single clean promotion.
    pub participation_ratio: f64,
    /// Present only on the gradient path if the spin block is absent or
    /// diagonalization failed. No pairs are fabricated in either case.
    /// Use `total_weight` to distinguish an empty spin from a failed solve.
    pub unavailable_reason: Option<String>,
}

impl NaturalTransitionOrbitals {
    /// The dominant pair and its weight, which is the usual one-line summary.
    pub fn dominant(&self) -> Option<&NaturalTransitionPair> {
        self.pairs.first()
    }

    /// Which canonical occupied orbital dominates the leading hole, counted
    /// from the HOMO downwards: `0` is the HOMO, `1` is HOMO-1, and so on.
    /// Returns the index together with that orbital's squared coefficient.
    pub fn leading_hole_from_homo(&self) -> Option<(usize, f64)> {
        let pair = self.pairs.first()?;
        let occupied = pair.hole_in_occupied.len();
        let (index, coefficient) = pair
            .hole_in_occupied
            .iter()
            .enumerate()
            .map(|(i, c)| (i, c * c))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        Some((occupied - 1 - index, coefficient))
    }

    /// Which canonical virtual dominates the leading particle, counted from
    /// the LUMO upwards: `0` is the LUMO. Returns the index and its squared
    /// coefficient.
    pub fn leading_particle_from_lumo(&self) -> Option<(usize, f64)> {
        let pair = self.pairs.first()?;
        pair.particle_in_virtual
            .iter()
            .enumerate()
            .map(|(a, c)| (a, c * c))
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }
}

/// Decomposes one spin block of transition amplitudes into natural transition
/// orbitals.
///
/// `amplitudes` is `(n_occupied, n_virtual)`; `occupied` and `virtuals` are
/// the canonical orbital coefficients, `(n_ao, n_occupied)` and
/// `(n_ao, n_virtual)`. Pairs with negligible weight are dropped.
pub fn natural_transition_orbitals(
    amplitudes: &Array2<f64>,
    occupied: &Array2<f64>,
    virtuals: &Array2<f64>,
) -> Result<NaturalTransitionOrbitals> {
    let total_weight = block_weight(amplitudes, occupied, virtuals)?;
    ensure!(
        total_weight > 0.0,
        "the transition amplitudes are zero or below numerical range"
    );
    decompose(amplitudes, occupied, virtuals, total_weight, Backend::Auto)
}

/// Analyze one spin after the state gradient has been assembled. An absent
/// spin is allowed because only the *sum* of the spin response norms is
/// constrained. Preserve the dimensionless raw X weight even if the optional
/// eigensolve fails. Invalid orbital spaces and non-finite response data
/// remain errors in the electronic state itself.
pub(crate) fn transition_orbital_diagnostic(
    amplitudes: &Array2<f64>,
    occupied: &Array2<f64>,
    virtuals: &Array2<f64>,
) -> Result<NaturalTransitionOrbitals> {
    diagnostic_with_backend(amplitudes, occupied, virtuals, Backend::Auto)
}

/// Select the eigensolver explicitly for a reproducibility check. Both
/// the Jacobi and LAPACK paths must conserve the raw spin weight and
/// resolve the same dimensionless relative spectrum after rescaling.
pub(super) fn diagnostic_with_backend(
    amplitudes: &Array2<f64>,
    occupied: &Array2<f64>,
    virtuals: &Array2<f64>,
    backend: Backend,
) -> Result<NaturalTransitionOrbitals> {
    let total_weight = block_weight(amplitudes, occupied, virtuals)?;
    let unavailable = |reason| NaturalTransitionOrbitals {
        pairs: Vec::new(),
        total_weight,
        participation_ratio: 0.0,
        unavailable_reason: Some(reason),
    };
    if total_weight == 0.0 {
        return Ok(unavailable(
            "zero or numerically negligible X weight".to_owned(),
        ));
    }
    Ok(
        decompose(amplitudes, occupied, virtuals, total_weight, backend)
            .unwrap_or_else(|error| unavailable(format!("{error:#}"))),
    )
}

/// Check dimensions and evaluate ||X_spin||² before any normalization or
/// eigenvalue cutoff. A 1e-10 amplitude contributes 1e-20 even if it is the
/// only pair in its spin. A spin with no occupied orbitals contributes zero.
fn block_weight(
    amplitudes: &Array2<f64>,
    occupied: &Array2<f64>,
    virtuals: &Array2<f64>,
) -> Result<f64> {
    let (n_occupied, n_virtual) = amplitudes.dim();
    ensure!(
        occupied.ncols() == n_occupied && virtuals.ncols() == n_virtual,
        "the amplitude block is {n_occupied} x {n_virtual} but the orbitals are {} occupied and \
         {} virtual",
        occupied.ncols(),
        virtuals.ncols()
    );
    ensure!(
        occupied.nrows() == virtuals.nrows(),
        "occupied and virtual orbitals live in different AO bases"
    );
    ensure!(
        amplitudes.iter().all(|v| v.is_finite()),
        "the transition amplitudes contain a non-finite value"
    );

    ensure!(
        occupied
            .iter()
            .chain(virtuals.iter())
            .all(|v| v.is_finite()),
        "the orbital coefficients contain a non-finite value"
    );
    let total_weight: f64 = amplitudes.iter().map(|x| x * x).sum();
    ensure!(total_weight.is_finite(), "the X norm overflowed");
    Ok(total_weight)
}

/// Diagonalize X Xᵀ for a nonzero, validated spin block. The normalized
/// eigenvalues describe the spin's internal distribution only.
fn decompose(
    amplitudes: &Array2<f64>,
    occupied: &Array2<f64>,
    virtuals: &Array2<f64>,
    total_weight: f64,
    backend: Backend,
) -> Result<NaturalTransitionOrbitals> {
    let linalg = LinAlg::new(backend)?;
    // Solve at unit Frobenius norm. The Jacobi backend has an absolute
    // tolerance, which could otherwise treat a tiny spin's non-diagonal
    // hole metric as already diagonal. Keep the unscaled weight separately.
    let normalized = amplitudes / total_weight.sqrt();
    let hole_metric = linalg.matmul_transpose_right_views(normalized.view(), normalized.view());
    let (eigenvalues, eigenvectors) = linalg.eigh(&hole_metric)?;

    ensure!(
        eigenvalues
            .iter()
            .chain(eigenvectors.iter())
            .all(|v| v.is_finite()),
        "the NTO eigensolver returned non-finite data"
    );
    let cutoff = 1.0e-10;

    let mut pairs = Vec::new();
    for (k, &lambda) in eigenvalues.iter().enumerate() {
        if lambda <= cutoff {
            continue;
        }
        let u = eigenvectors.column(k).to_owned();
        // v_k = T^T u_k / sqrt(lambda_k): the paired particle, with its phase
        // fixed relative to the hole.
        let mut v = normalized.t().dot(&u);
        v.mapv_inplace(|x| x / lambda.sqrt());

        pairs.push(NaturalTransitionPair {
            weight: lambda,
            hole: occupied.dot(&u),
            particle: virtuals.dot(&v),
            hole_in_occupied: u,
            particle_in_virtual: v,
        });
    }
    ensure!(
        !pairs.is_empty(),
        "no resolvable natural transition orbital pair"
    );
    pairs.sort_by(|a, b| b.weight.total_cmp(&a.weight));

    let sum_square: f64 = pairs.iter().map(|p| p.weight * p.weight).sum();
    let participation_ratio = if sum_square > 0.0 {
        1.0 / sum_square
    } else {
        0.0
    };

    Ok(NaturalTransitionOrbitals {
        pairs,
        total_weight,
        participation_ratio,
        unavailable_reason: None,
    })
}
