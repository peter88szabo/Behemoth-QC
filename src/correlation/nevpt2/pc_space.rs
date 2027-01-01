//! The partially contracted perturber space of one class: the Dyall
//! Hamiltonian diagonalised among the class's active-index functions.
//!
//! For one set of inactive/virtual labels `l` the functions are
//! `Phi_mu = O_mu Psi`, every active-index string `O_mu` the class's part of
//! `H` contains. Their overlap `M` and Dyall matrix
//! `K = <Phi|H_D - E_0 - Delta eps_l|Phi>` do not depend on `l` (the labels
//! only add the orbital-energy shift `Delta eps_l`), so one generalised
//! eigenproblem serves every label set:
//!
//! ```text
//! M = U s U^T,  X = U_k s_k^{-1/2}  (retain s_k >= threshold above the numerical floor)
//! (X^T K X) v = e v,  C = X v       (C^T M C = 1)
//! V_l Psi = sum_nu t_nu Phi_nu      ->  <Psi_mu|H|Psi_0> = (C^T M t)_mu
//! E2(l) = - sum_mu (C^T M t)_mu^2 / (Delta eps_l + e_mu)
//! ```
//!
//! This is Angeli, Cimiraglia and Malrieu, JCP 117, 9138 (2002), section IV
//! (their `caux0p` canonical orthogonalisation, threshold `thr_lindep` 1e-6,
//! also ORCA's). Restricted to the single function `t` it is SC-NEVPT2:
//! `-N / (Delta eps + Q / N)` with `N = t^T M t`, `Q = t^T K t`.

use anyhow::{ensure, Context, Result};
use ndarray::{Array1, Array2};
use rayon::prelude::*;

use super::result::MetricRank;
use crate::numeric::linalg::{Backend, LinAlg};

pub struct ContractedSpace {
    /// `C^T M`, kept functions x class functions.
    projector: Array2<f64>,
    /// The symmetric `M` and `K`, for the SC energy of the same functions.
    metric: Array2<f64>,
    koopmans: Array2<f64>,
    /// `e_mu`, the perturber energies above `E_0` without the orbital energies.
    pub energies: Array1<f64>,
    /// Functions in the class and linear dependencies dropped.
    pub functions: usize,
    pub dropped: usize,
}

/// The user cutoff applies to the dimensionless overlap eigenvalues. Reject
/// zero before the square root can turn an exact linear dependency into
/// an infinite column, even for an otherwise empty class.
pub(super) fn validate_threshold(threshold: f64) -> Result<()> {
    ensure!(
        threshold.is_finite() && threshold > 0.0,
        "PC-NEVPT2 linear_dependency must be finite and positive, got {threshold}"
    );
    Ok(())
}

/// Canonical orthogonalization of a symmetric positive semidefinite Gram
/// matrix M. The retained columns X satisfy X^T M X = I. Roundoff in an
/// n-dimensional symmetric eigensolve scales with n * epsilon * ||M||.
/// A 64-fold margin also tolerates accumulation noise in near-null spaces.
/// A negative eigenvalue beyond this numerical floor indicates a broken
/// metric even if the user's (possibly much larger) cutoff would hide it.
/// A class with no independent functions is legitimate and has zero rank.
pub(super) fn orthogonalizer(metric: &Array2<f64>, threshold: f64, linalg: &LinAlg) -> Result<Array2<f64>> {
    validate_threshold(threshold)?;
    let n = metric.nrows();
    ensure!(metric.ncols() == n && n > 0, "PC-NEVPT2 requires a nonempty square metric");
    ensure!(metric.iter().all(|v| v.is_finite()), "non-finite PC-NEVPT2 metric");
    let (values, vectors) = linalg.eigh(metric)?;
    ensure!(
        values.iter().chain(vectors.iter()).all(|v| v.is_finite()),
        "non-finite PC-NEVPT2 metric eigensystem"
    );
    let scale = values.iter().fold(1.0_f64, |largest, v| largest.max(v.abs()));
    let floor = 64.0 * f64::EPSILON * n as f64 * scale;
    ensure!(
        values[0] >= -floor,
        "PC-NEVPT2 metric is indefinite (lowest eigenvalue {:.6e}, roundoff allowance {floor:.3e})", values[0]
    );
    let kept: Vec<_> = (0..n).filter(|&k| values[k] >= threshold && values[k] > floor).collect();
    let mut x = Array2::zeros((n, kept.len()));
    for (column, &k) in kept.iter().enumerate() {
        x.column_mut(column).assign(&(&vectors.column(k) / values[k].sqrt()));
    }
    Ok(x)
}

/// Energy denominators in Eh. The absolute guard covers a near-null gap at
/// ordinary molecular scales. The relative guard detects cancellation when
/// large orbital and active-space energies nearly balance. Preserve the sign
/// of resolved gaps and never shift a pole or silently drop a retained mode.
#[inline]
pub(super) fn checked_gap(delta: f64, active: f64) -> Result<f64> {
    let gap = delta + active;
    let floor = 1.0e-12_f64.max(64.0 * f64::EPSILON * delta.abs().max(active.abs()));
    ensure!(
        gap.is_finite() && gap.abs() > floor,
        "invalid PC-NEVPT2 denominator {gap:.6e} Eh (terms {delta:.10e} and {active:.10e} Eh, minimum magnitude {floor:.3e} Eh)"
    );
    Ok(gap)
}

/// Sum -w_mu/(delta + e_mu) in Hartree for one external index set.
/// The coefficients are squared projected couplings (Eh squared), including
/// the spin factors when applicable. Check the complete retained spectrum.
pub(super) fn mode_energy(
    energies: &Array1<f64>,
    strengths: impl ExactSizeIterator<Item = f64>,
    delta: f64,
) -> Result<f64> {
    ensure!(delta.is_finite(), "non-finite PC-NEVPT2 external orbital shift");
    ensure!(strengths.len() == energies.len(), "PC-NEVPT2 projection count differs from the retained rank");
    let mut energy = 0.0;
    for (mode, (weight, &e)) in strengths.zip(energies).enumerate() {
        let gap = checked_gap(delta, e).with_context(|| format!("PC-NEVPT2 mode {} of {}", mode + 1, energies.len()))?;
        energy -= weight / gap;
        ensure!(energy.is_finite(), "non-finite PC-NEVPT2 contribution at mode {}", mode + 1);
    }
    Ok(energy)
}

/// Strongly contracted cross-check in the same class. A zero-norm perturber
/// is absent, so its quotient Q/N must not be evaluated. The existing norm
/// cutoff is independent of the metric cutoff and is unchanged.
fn strong_energy(norm: f64, q: f64, delta: f64) -> Result<f64> {
    ensure!(
        norm.is_finite() && q.is_finite() && delta.is_finite() && norm >= -1.0e-14,
        "invalid strongly contracted PC-NEVPT2 check (norm {norm:.6e}, Q {q:.6e}, shift {delta:.6e})"
    );
    if norm <= 1.0e-14 {
        return Ok(0.0);
    }
    let energy = -norm / checked_gap(delta, q / norm)?;
    ensure!(energy.is_finite(), "non-finite strongly contracted PC-NEVPT2 check");
    Ok(energy)
}

impl ContractedSpace {
    /// Build the Dyall eigenproblem from the symmetric parts of the metric
    /// and Koopmans matrix (in Eh). A zero retained rank contributes zero.
    pub fn new(metric: &Array2<f64>, koopmans: &Array2<f64>, threshold: f64) -> Result<Self> {
        let d = metric.nrows();
        ensure!(metric.dim() == (d, d) && koopmans.dim() == (d, d), "PC-NEVPT2 metric and Koopmans matrix differ in size");
        let metric = (metric + &metric.t()) * 0.5;
        let koopmans = (koopmans + &koopmans.t()) * 0.5;
        ensure!(koopmans.iter().all(|v| v.is_finite()), "non-finite PC-NEVPT2 Koopmans matrix");
        let linalg = LinAlg::new(Backend::Auto)?;
        let x = orthogonalizer(&metric, threshold, &linalg)?;
        let rank = x.ncols();
        let (energies, projector) = if rank == 0 {
            (Array1::zeros(0), Array2::zeros((0, d)))
        } else {
            let transformed = x.t().dot(&koopmans).dot(&x);
            let transformed = (&transformed + &transformed.t()) * 0.5;
            ensure!(transformed.iter().all(|v| v.is_finite()), "non-finite orthogonalized PC-NEVPT2 Koopmans matrix");
            let (e, v) = linalg.eigh(&transformed)?;
            let c = x.dot(&v);
            (e, c.t().dot(&metric))
        };
        ensure!(
            energies.iter().chain(projector.iter()).all(|v| v.is_finite()),
            "non-finite PC-NEVPT2 perturber energies or projector"
        );
        Ok(Self { projector, metric, koopmans, energies, functions: d, dropped: d - rank })
    }

    /// Reject mismatched or nonfinite input before a BLAS contraction.
    fn validate_coefficients(&self, t: &[f64]) -> Result<()> {
        ensure!(t.len() == self.functions, "PC-NEVPT2 requires {} coefficients, got {}", self.functions, t.len());
        ensure!(t.iter().all(|v| v.is_finite()), "non-finite PC-NEVPT2 coefficient");
        Ok(())
    }

    /// `<Psi_mu|V|Psi_0>` in Hartree for the coefficient vector `t`.
    pub fn projections(&self, t: &[f64]) -> Result<Array1<f64>> {
        self.validate_coefficients(t)?;
        let p = self.projector.dot(&ndarray::ArrayView1::from(t));
        ensure!(p.iter().all(|v| v.is_finite()), "non-finite PC-NEVPT2 projection");
        Ok(p)
    }

    /// `-sum_mu p_mu^2 / (delta + e_mu)` in Eh for precomputed projections.
    pub fn energy_of(&self, projections: &Array1<f64>, delta: f64) -> Result<f64> {
        mode_energy(&self.energies, projections.iter().map(|p| p * p), delta)
    }

    /// Project and sum the retained modes for one orbital shift in Eh.
    pub fn energy(&self, t: &[f64], delta: f64) -> Result<f64> {
        self.energy_of(&self.projections(t)?, delta)
    }

    /// SC-NEVPT2 of the same coefficients: `-N / (delta + Q / N)`, `N = t^T M t`,
    /// `Q = t^T K t`. This checks that `M`, `K` and `t` match the SC class.
    pub fn sc_energy(&self, t: &[f64], delta: f64) -> Result<f64> {
        self.validate_coefficients(t)?;
        let t = ndarray::ArrayView1::from(t);
        let norm = t.dot(&self.metric.dot(&t));
        let q = t.dot(&self.koopmans.dot(&t));
        strong_energy(norm, q, delta)
    }

    /// [`Self::sc_energy`] for the two spin couplings of
    /// [`Self::spin_coupled_energy`].
    pub fn spin_coupled_sc_energy(&self, x: &[f64], y: &[f64], delta: f64) -> Result<f64> {
        self.validate_coefficients(x)?;
        self.validate_coefficients(y)?;
        let (x, y) = (ndarray::ArrayView1::from(x), ndarray::ArrayView1::from(y));
        let form = |m: &Array2<f64>| {
            let (mx, my) = (m.dot(&x), m.dot(&y));
            2.0 * (x.dot(&mx) + y.dot(&my)) - x.dot(&my) - y.dot(&mx)
        };
        strong_energy(form(&self.metric), form(&self.koopmans), delta)
    }

    /// The (+1) and (-1) classes have two spin couplings of the same active
    /// functions, overlap `[[2, -1], [-1, 2]] (x) M`. Its eigenvectors
    /// `(1, 1)/sqrt2` and `(1, -1)/sqrt2` (eigenvalues 1 and 3) decouple the
    /// problem into this space's, with projections `(p_x + p_y)/sqrt2` and
    /// `sqrt(3/2) (p_x - p_y)` (Angeli 2002 eq. 32).
    pub fn spin_coupled_energy(&self, x: &[f64], y: &[f64], delta: f64) -> Result<f64> {
        let (px, py) = (self.projections(x)?, self.projections(y)?);
        let weights = px.iter().zip(&py).map(|(a, b)| 0.5 * (a + b) * (a + b) + 1.5 * (a - b) * (a - b));
        mode_energy(&self.energies, weights, delta)
    }

    /// Combine disjoint external labels in parallel, propagating a failed
    /// denominator before any energy is published. Count the class metric
    /// once, even if the external list is empty.
    pub(super) fn sum_class(&self, parts: impl ParallelIterator<Item = Result<ClassPair>>) -> Result<ClassPair> {
        let mut pair = parts.sum::<Result<ClassPair>>()?;
        ensure!(pair.pc.is_finite() && pair.sc.is_finite(), "non-finite PC-NEVPT2 class energy");
        pair.rank = MetricRank { retained: self.energies.len(), functions: self.functions };
        Ok(pair)
    }
}

/// `A (x) B` for the spin-coupling pattern of the (+1) and (-1) classes,
/// rows and columns `[x-block, y-block]`.
pub fn kronecker(pattern: [[f64; 2]; 2], block: &Array2<f64>) -> Array2<f64> {
    let n = block.nrows();
    let mut out = Array2::<f64>::zeros((2 * n, 2 * n));
    for (p, row) in pattern.iter().enumerate() {
        for (q, &factor) in row.iter().enumerate() {
            out.slice_mut(ndarray::s![p * n..(p + 1) * n, q * n..(q + 1) * n]).assign(&(block * factor));
        }
    }
    out
}

/// A PC class energy and, from the same matrices, the SC one.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClassPair {
    pub pc: f64,
    pub sc: f64,
    /// Assigned after reduction over all external labels in the class.
    pub rank: MetricRank,
}

impl std::iter::Sum for ClassPair {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |a, b| Self { pc: a.pc + b.pc, sc: a.sc + b.sc, ..Self::default() })
    }
}

/// A flat row-major `n x n` (or `n^2 x n^2`) vector as a matrix.
pub fn square(flat: &[f64]) -> Array2<f64> {
    let d = (flat.len() as f64).sqrt().round() as usize;
    Array2::from_shape_vec((d, d), flat.to_vec()).expect("a square matrix")
}
