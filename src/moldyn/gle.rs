//! Generalized Langevin (colored-noise) thermostat after Ceriotti, Bussi and
//! Parrinello, PRL 102, 020601 (2009); PRL 103, 030603 (2009); JCTC 6, 1170
//! (2010), mirrored from Smite's `thermostats/gle.py` and the reference
//! `md-gle.f90`.
//!
//! Each Cartesian degree of freedom carries `ns` auxiliary momenta. One step
//! propagates the mass-scaled momentum vector `(p/sqrt(m), s_1..s_ns)` by the
//! Ornstein--Uhlenbeck map
//!
//! ```text
//! g' = T g + S xi,    T = exp(-dt A),    S S^T = C - T C T^T,    xi ~ N(0, 1)
//! ```
//!
//! `A` is read from a `GLE-A` file in the units of the fitted "optimal"
//! frequency and scaled by `wopt`; `C` from `GLE-C` when present, otherwise
//! `kT I` (classical canonical sampling). With `ns = 0` and `A = [2 gamma]`
//! this is exactly the white-noise Langevin update, which is how it is tested.
//!
//! The matrix file format is the reference one: an optional first line with
//! `ns`, then `ns + 1` rows of `ns + 1` numbers; `#` starts a comment.

use std::path::Path;

use anyhow::{bail, Context, Result};
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;

use super::randmomentum::gaussian;
use crate::numeric::linalg::{Backend, LinAlg};

pub(super) struct GleThermostat {
    order: usize,
    /// Deterministic propagator `T`, `(ns+1) x (ns+1)`.
    propagator: Array2<f64>,
    /// Noise factor `S`, `(ns+1) x (ns+1)`.
    noise: Array2<f64>,
    /// Auxiliary state per degree of freedom: `ndim x (ns+1)`; column 0 holds
    /// the mass-scaled physical momentum between steps.
    state: Array2<f64>,
}

/// Reads a square GLE matrix, with or without the leading `ns` line.
pub(super) fn read_gle_matrix(path: &Path, expected_ns: Option<usize>) -> Result<(usize, Array2<f64>)> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("GLE matrix file not found: {}", path.display()))?;
    let rows: Vec<Vec<f64>> = text
        .lines()
        .map(|l| l.split('#').next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|v| v.parse::<f64>().with_context(|| format!("bad number `{v}` in {}", path.display())))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    if rows.is_empty() {
        bail!("GLE matrix file is empty: {}", path.display());
    }
    let (ns, body): (usize, &[Vec<f64>]) = if rows[0].len() == 1 && rows.len() > 1 {
        (rows[0][0] as usize, &rows[1..])
    } else {
        (rows.len() - 1, &rows[..])
    };
    let n = ns + 1;
    if body.len() != n || body.iter().any(|r| r.len() != n) {
        bail!("{} must contain a {n} x {n} matrix (ns = {ns})", path.display());
    }
    if let Some(expected) = expected_ns {
        if ns != expected {
            bail!("GLE matrix size mismatch: {} has ns={ns}, expected ns={expected}", path.display());
        }
    }
    let mut matrix = Array2::<f64>::zeros((n, n));
    for (i, row) in body.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            matrix[(i, j)] = v;
        }
    }
    Ok((ns, matrix))
}

/// `exp(M)` by Taylor series with scaling and squaring, as in the reference
/// code (15 terms, 15 squarings). Called once, so speed is irrelevant.
pub(super) fn matrix_exp(m: &Array2<f64>) -> Array2<f64> {
    const TERMS: usize = 15;
    const SQUARINGS: i32 = 15;
    let n = m.nrows();
    let scaled = m / 2f64.powi(SQUARINGS);
    let mut coefficient = vec![1.0; TERMS + 1];
    for i in 1..=TERMS {
        coefficient[i] = coefficient[i - 1] / i as f64;
    }
    let mut result = Array2::<f64>::eye(n) * coefficient[TERMS];
    for power in (0..TERMS).rev() {
        result = scaled.dot(&result) + Array2::<f64>::eye(n) * coefficient[power];
    }
    for _ in 0..SQUARINGS {
        result = result.dot(&result);
    }
    result
}

/// A factor `S` with `S S^T = M` for a symmetric positive semidefinite `M`.
///
/// Plain Cholesky is too strict: a decoupled auxiliary variable makes the
/// noise covariance exactly singular. A symmetric eigendecomposition with
/// round-off-sized negatives clipped handles that; genuinely indefinite input
/// is an error, since it means the propagator would heat or cool the system.
pub(super) fn stabilized_sqrt(m: &Array2<f64>) -> Result<Array2<f64>> {
    let symmetric = (m + &m.t()) * 0.5;
    let linalg = LinAlg::new(Backend::Auto)?;
    let (values, vectors): (Array1<f64>, Array2<f64>) = linalg.eigh(&symmetric)?;
    let scale = values.iter().fold(1.0_f64, |a, v| a.max(v.abs()));
    let tolerance = 1.0e-12 * scale;
    if let Some(min) = values.iter().cloned().reduce(f64::min) {
        if min < -tolerance {
            bail!("GLE covariance matrix is not positive semidefinite: minimum eigenvalue = {min:e}");
        }
    }
    let mut factor = vectors;
    for (mut column, &lambda) in factor.columns_mut().into_iter().zip(values.iter()) {
        let root = lambda.max(0.0).sqrt();
        column.iter_mut().for_each(|v| *v *= root);
    }
    Ok(factor)
}

impl GleThermostat {
    /// `dt` and `wopt` in atomic units; `kt` in Hartree.
    pub(super) fn new(
        dt: f64,
        wopt: f64,
        kt: f64,
        ndim: usize,
        a_matrix: &Path,
        c_matrix: Option<&Path>,
        rng: &mut StdRng,
    ) -> Result<Self> {
        if dt <= 0.0 || wopt <= 0.0 || kt <= 0.0 {
            bail!("GLE timestep, wopt and temperature must be positive");
        }
        let (ns, a) = read_gle_matrix(a_matrix, None)?;
        let a = a * wopt;
        let c = match c_matrix.filter(|p| p.exists()) {
            Some(path) => read_gle_matrix(path, Some(ns))?.1,
            None => Array2::<f64>::eye(ns + 1) * kt,
        };
        let propagator = matrix_exp(&(&a * -dt));
        let noise_covariance = &c - &propagator.dot(&c).dot(&propagator.t());
        let noise = stabilized_sqrt(&noise_covariance)?;
        let c_root = stabilized_sqrt(&c)?;
        let mut state = Array2::<f64>::zeros((ndim, ns + 1));
        let mut draw = Array1::<f64>::zeros(ns + 1);
        for mut row in state.rows_mut() {
            draw.iter_mut().for_each(|v| *v = gaussian(rng));
            row.assign(&c_root.dot(&draw));
        }
        Ok(Self { order: ns, propagator, noise, state })
    }

    /// One Ornstein--Uhlenbeck step on velocities `v` with masses per atom.
    pub(super) fn step(&mut self, v: &mut [f64], masses: &[f64], rng: &mut StdRng) -> Result<()> {
        let ndim = v.len();
        if self.state.nrows() != ndim {
            bail!("GLE state was prepared for {} degrees of freedom, got {ndim}", self.state.nrows());
        }
        let n = self.order + 1;
        let mut draw = Array1::<f64>::zeros(n);
        for (i, vi) in v.iter_mut().enumerate() {
            let root_mass = masses[i / 3].sqrt();
            let mut g = self.state.row(i).to_owned();
            g[0] = *vi * root_mass;
            draw.iter_mut().for_each(|x| *x = gaussian(rng));
            let next = self.propagator.dot(&g) + self.noise.dot(&draw);
            *vi = next[0] / root_mass;
            self.state.row_mut(i).assign(&next);
        }
        Ok(())
    }
}
