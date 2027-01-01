//! Did the CI solver miss a root? A check with no false positives and no
//! sigma builds.
//!
//! Let `Q` hold the converged roots (orthonormal columns, energies
//! `E = diag(E_0 .. E_max)`, `H Q = Q E`). Their orthogonal complement is
//! invariant under `H`, so the lowest eigenvalue of `H` restricted to it is a
//! true eigenvalue not among the found ones. If **any** vector `x` orthogonal
//! to `Q` has `<x|H|x> < E_max`, that eigenvalue lies below `E_max` and the
//! found set is not the lowest one (Courant-Fischer): a root was skipped.
//!
//! The candidates are `x = (1 - QQ^T) p` with `p` in an explicit P space
//! ([`super::ci_guess::PSpaceHamiltonian`], larger than the start's). Because
//! `H Q = Q E`,
//!
//! ```text
//! <x|H|x> = p^T (H_PP - C E C^T) p,     <x|x> = p^T (1 - C C^T) p,     C = Q[P, :]
//! ```
//!
//! needs only the rows of `Q` on the P functions: a generalised eigenproblem
//! of the P-space dimension, no operator application. Only its lowest
//! eigenpair is needed: the metric is the identity minus a rank-`n` term, so
//! it is made standard with a rank-`n` correction and solved by Lanczos from
//! noise on the dense P-space matrix (`O(p^2)` per step; the full `O(p^3)`
//! diagonalisation took 3-5 s at p = 1600; Davidson would reintroduce the
//! symmetry blind spot). Its lowest eigenvalue
//! below `E_max - MISSED_MARGIN` is the proof, its `x` the missing root's
//! start vector. Not finding one is not a proof (a root with no weight in the
//! P space is invisible), which is why the P space here is
//! [`super::ci_guess::PROBE_PSPACE_FACTOR`] times the start's.
//!
//! (Two earlier versions ran Davidson from preconditioned random vectors,
//! first on the deflated operator, then for `n + 1` roots of `H`. Both found
//! missed roots in CAS(4,4) and CAS(6,6), but from noise Davidson converges
//! near where it starts, high in the spectrum: on N2 CAS(10,10) and
//! CAS(12,12) the "lowest outside" estimates sat 3-7 Eh above the true next
//! roots after 60 iterations and 1-41 s.)

use std::time::Instant;

use anyhow::Result;
use ndarray::{Array1, Array2};

use super::ci_guess::PSpaceHamiltonian;
use crate::numeric::linalg::{Backend, LinAlg};

/// A root counts as missed when the probe finds an energy this far below the
/// highest found root (Eh).
pub const MISSED_MARGIN: f64 = 1.0e-5;

/// Directions with `1 - sigma^2` below this (`sigma` a singular value of
/// `C`) lie (nearly) inside the roots' span and are excluded.
const LINEAR_DEPENDENCE: f64 = 1.0e-8;

/// The probe's outcome.
#[derive(Debug, Clone)]
pub struct ProbeResult {
    /// Lowest energy found orthogonal to the roots in the P space (an upper
    /// bound to the lowest eigenvalue outside them); infinity when the roots
    /// fill the P space.
    pub lowest_outside: f64,
    /// Its vector in the full CI basis, orthogonal to the roots, normalised.
    pub vector: Array1<f64>,
    pub missed: bool,
    pub seconds: f64,
}

/// `W A W` with `W = (1 - C C^T)^-1/2` on the kept directions: the
/// generalised problem `A p = theta (1 - C C^T) p` made standard. With the
/// thin SVD `C = U S V^T`, `W = 1 + U (D - 1) U^T` (`D = (1 - S^2)^-1/2`), and
/// directions with `S ~ 1` projected out, so one product costs `O(p^2 + p n)`
/// rather than the `O(p^3)` of forming and diagonalising the reduced matrix.
struct Standardised<'a> {
    a: &'a Array2<f64>,
    /// Kept singular directions and their `D - 1`.
    u: Array2<f64>,
    scale: Array1<f64>,
    /// Directions inside the roots' span.
    dropped: Array2<f64>,
}

impl Standardised<'_> {
    fn w(&self, v: &Array1<f64>) -> Array1<f64> {
        let mut out = v - &self.dropped.dot(&self.dropped.t().dot(v));
        let along = self.u.t().dot(v) * &self.scale;
        out += &self.u.dot(&along);
        out
    }
}

impl Standardised<'_> {
    /// `W A W v` (orthogonal to the dropped directions, since `W` projects
    /// them out).
    fn apply(&self, v: &Array1<f64>) -> Array1<f64> {
        self.w(&self.a.dot(&self.w(v)))
    }
}

/// Lanczos steps at most (and the convergence test interval).
const LANCZOS_STEPS: usize = 400;
const LANCZOS_CHECK: usize = 10;

/// Lowest eigenpair of the symmetric `apply` by Lanczos with full
/// reorthogonalisation, started from `start`.
///
/// Not Davidson: Davidson starts from unit vectors on the lowest diagonal
/// elements and never leaves their symmetry sectors -- the very failure this
/// probe exists to catch. A noise start has a component in every symmetry,
/// and the Krylov space then converges to the lowest eigenvalue whatever its
/// symmetry. Each step is one `O(p^2)` product.
fn lowest_by_lanczos(dimension: usize, apply: impl Fn(&Array1<f64>) -> Array1<f64>, start: Array1<f64>) -> Result<(f64, Array1<f64>)> {
    let linalg = LinAlg::new(Backend::Auto)?;
    let max_steps = dimension.min(LANCZOS_STEPS).max(1);
    let norm = start.dot(&start).sqrt();
    let mut basis: Vec<Array1<f64>> = vec![start / norm];
    let mut alpha = Vec::new();
    let mut beta: Vec<f64> = Vec::new();
    loop {
        let k = basis.len() - 1;
        let mut w = apply(&basis[k]);
        let a = w.dot(&basis[k]);
        alpha.push(a);
        // full reorthogonalisation, twice
        for _ in 0..2 {
            for v in &basis {
                let overlap = w.dot(v);
                w.scaled_add(-overlap, v);
            }
        }
        let b = w.dot(&w).sqrt();
        let steps = k + 1;
        let breakdown = b < 1.0e-10;
        if steps % LANCZOS_CHECK == 0 || breakdown || steps == max_steps {
            let t = Array2::from_shape_fn((steps, steps), |(i, j)| {
                if i == j {
                    alpha[i]
                } else if i + 1 == j {
                    beta[i]
                } else if j + 1 == i {
                    beta[j]
                } else {
                    0.0
                }
            });
            let (values, vectors) = linalg.eigh(&t)?;
            let residual = b * vectors[(steps - 1, 0)].abs();
            if residual < 1.0e-8 || breakdown || steps == max_steps {
                let mut x = Array1::<f64>::zeros(dimension);
                for (j, v) in basis.iter().enumerate() {
                    x.scaled_add(vectors[(j, 0)], v);
                }
                return Ok((values[0], x));
            }
        }
        beta.push(b);
        basis.push(w / b);
    }
}

/// Looks, inside `pspace`, for a vector orthogonal to `roots` (full-basis
/// columns, orthonormal, eigenvectors of `H`) with energy below the highest
/// of `energies` (their eigenvalues).
pub fn probe_for_missed_root(pspace: &PSpaceHamiltonian, roots: &Array2<f64>, energies: &[f64]) -> Result<ProbeResult> {
    let start = Instant::now();
    let p = pspace.indices.len();
    let n = roots.ncols();
    let highest = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let c = Array2::from_shape_fn((p, n), |(k, r)| roots[(pspace.indices[k], r)]);
    let scaled = Array2::from_shape_fn((p, n), |(k, r)| c[(k, r)] * energies[r]);
    let a = &pspace.hamiltonian - &scaled.dot(&c.t());

    // thin SVD of C from C^T C (n x n)
    let (squares, v) = LinAlg::new(Backend::Auto)?.eigh(&c.t().dot(&c))?;
    let mut kept = Vec::new();
    let mut dropped = Vec::new();
    for k in 0..n {
        let sigma2 = squares[k].max(0.0);
        if sigma2 < 1.0e-14 {
            continue; // C has no component here: W is the identity
        }
        let u = c.dot(&v.column(k)) / sigma2.sqrt();
        if 1.0 - sigma2 < LINEAR_DEPENDENCE {
            dropped.push(u);
        } else {
            kept.push((u, 1.0 / (1.0 - sigma2).sqrt() - 1.0));
        }
    }
    if dropped.len() >= p {
        return Ok(ProbeResult { lowest_outside: f64::INFINITY, vector: Array1::zeros(pspace.full_dimension), missed: false, seconds: start.elapsed().as_secs_f64() });
    }
    let columns = |list: Vec<Array1<f64>>| -> Array2<f64> {
        let mut m = Array2::<f64>::zeros((p, list.len()));
        for (j, col) in list.into_iter().enumerate() {
            m.column_mut(j).assign(&col);
        }
        m
    };
    let scale = Array1::from(kept.iter().map(|(_, s)| *s).collect::<Vec<_>>());
    let operator = Standardised { a: &a, u: columns(kept.into_iter().map(|(u, _)| u).collect()), scale, dropped: columns(dropped) };
    // noise start, outside the roots' span
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let noise = Array1::from_shape_fn(p, |_| {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    });
    let start_vector = &noise - &operator.dropped.dot(&operator.dropped.t().dot(&noise));
    let (lowest_outside, y) = lowest_by_lanczos(p, |v| operator.apply(v), start_vector)?;
    let coefficients = operator.w(&y);

    // x = (1 - QQ^T) p in the full basis
    let mut vector = Array1::<f64>::zeros(pspace.full_dimension);
    for (k, &global) in pspace.indices.iter().enumerate() {
        vector[global] = coefficients[k];
    }
    let overlaps = c.t().dot(&coefficients);
    vector -= &roots.dot(&overlaps);
    let norm = vector.dot(&vector).sqrt();
    Ok(ProbeResult {
        lowest_outside,
        vector: vector / norm,
        missed: lowest_outside < highest - MISSED_MARGIN,
        seconds: start.elapsed().as_secs_f64(),
    })
}
